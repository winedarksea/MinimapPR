"""Alert rules when an entity's calls overlap: queued absorbed calls, a grace window ended by
another task, failing dispatch, a full queue, and zones that differ between calls."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from minimappr.core.absorbed_call_rules import ABSORBED_CALL_ABANDONED_DROP_REASON, ABSORBED_CALL_QUEUE_FULL_DROP_REASON
from minimappr.core.track_perched_relocation import RelocationRevert
from minimappr.sim.sim_scenario_scoring import _fusion_pipeline_busy, drain_fusion_queues
from tests.bird_entity_helpers import seconds, track_state
from tests.entity_alert_scene import (
    CHOICE_RULES,
    COYOTE,
    DEN_M,
    GRACE_WAIT_SECONDS,
    LONG_GRACE_SECONDS,
    TEST_TIMEOUT_SECONDS,
    EntityAlertScene,
    entity_alert_scene,
    modality_rule,
)

OTHER_WILDLIFE_LABEL = "hawk"
SHUTDOWN_BUDGET_SECONDS = 0.5
ALERTS_FOR_A_LOCATED_ANIMAL = {"any": 1, "localized_only": 1, "not_localized_only": 0}


async def _alert_counts(scene: EntityAlertScene) -> dict[str, int]:
    return {rule["id"]: len(await scene.alerts(rule["id"])) for rule in CHOICE_RULES}


async def _scene(tmp_path: Path, **overrides) -> EntityAlertScene:
    overrides.setdefault("entity_notification_grace_seconds", LONG_GRACE_SECONDS)
    return await entity_alert_scene(tmp_path, **{"rules": CHOICE_RULES, **overrides})


async def test_a_queued_call_is_judged_by_where_its_animal_is_when_evaluated(tmp_path: Path) -> None:
    scene = await _scene(tmp_path)
    try:
        await scene.hear(0, confidence=0.3)
        await scene.queue_unlocalized_call(1, confidence=0.9)
        await scene.fusion._rules_queue.join()
        await scene.hear(2, confidence=0.3, position_m=DEN_M, settle=False)
        await scene.evaluate_queued_calls()
        assert await _alert_counts(scene) == ALERTS_FOR_A_LOCATED_ANIMAL
    finally:
        await scene.close()


@pytest.mark.parametrize(
    ("held_confidence", "queued_confidence", "fix_confidence"), [(0.9, 0.3, 0.3), (0.3, 0.9, 0.3), (0.3, 0.3, 0.9)]
)
async def test_a_queued_call_overlapping_the_fix_does_not_alert_as_not_localized(
    tmp_path: Path, held_confidence: float, queued_confidence: float, fix_confidence: float
) -> None:
    """The entity already has its position, but the localizing call has not reached the rules yet."""
    scene = await _scene(tmp_path)
    coordinator = scene.fusion.entity_reporting
    located, resume = asyncio.Event(), asyncio.Event()
    emit = coordinator._emit

    async def pause_when_located(change) -> None:
        await emit(change)
        if change.entity.is_spatial:
            located.set()
            await resume.wait()

    try:
        await scene.hear(0, confidence=held_confidence)
        await scene.queue_unlocalized_call(1, confidence=queued_confidence)
        coordinator._emit = pause_when_located
        fix = asyncio.create_task(scene.hear(2, confidence=fix_confidence, position_m=DEN_M, settle=False))
        await asyncio.wait_for(located.wait(), TEST_TIMEOUT_SECONDS)
        await scene.evaluate_queued_calls()
        resume.set()
        await asyncio.wait_for(fix, TEST_TIMEOUT_SECONDS)
        assert await _alert_counts(scene) == ALERTS_FOR_A_LOCATED_ANIMAL
    finally:
        resume.set()
        await scene.close()


async def test_a_bearing_only_fix_ends_the_grace_window(tmp_path: Path) -> None:
    scene = await _scene(tmp_path)
    try:
        await scene.hear(0, confidence=0.9)
        await scene.hear(1, confidence=0.3, position_m=DEN_M, range_projection_mode="range_asymptotic")
        (entity,) = scene.fusion.entity_reporting.registry.entities()
        assert entity.state == "direction_known"
        assert not scene.fusion.entity_reporting.grace_window.is_pending(entity.entity_id)
        assert await _alert_counts(scene) == ALERTS_FOR_A_LOCATED_ANIMAL
    finally:
        await scene.close()


async def test_a_failed_alert_does_not_drop_the_held_calls_or_other_rules(tmp_path: Path) -> None:
    faint_rules = [modality_rule(rule_id, [], min_confidence=0.1) for rule_id in ("faint", "faint_too")]
    scene = await _scene(tmp_path, rules=[*faint_rules, modality_rule("loud", [])])
    dispatch = scene.fusion._dispatch_rule_action

    async def fail_one_rule(*, rule_id: str, **kwargs) -> None:
        if rule_id == "faint":
            raise RuntimeError("database is locked")
        await dispatch(rule_id=rule_id, **kwargs)

    scene.fusion._dispatch_rule_action = fail_one_rule
    try:
        await scene.hear(0, confidence=0.3)
        await scene.hear(1, confidence=0.9)
        with pytest.raises(RuntimeError, match="database is locked"):  # still visible to the caller
            await scene.hear(2, confidence=0.3, position_m=DEN_M)
        assert len(await scene.alerts("faint_too")) == 1
        assert len(await scene.alerts("loud")) == 1
    finally:
        await scene.close()


@pytest.mark.parametrize("drop_on_backpressure", [True, False])
async def test_absorbed_calls_give_way_when_their_queue_is_full(tmp_path: Path, drop_on_backpressure: bool) -> None:
    scene = await _scene(tmp_path, fusion_rules_queue_size=1, drop_on_backpressure=drop_on_backpressure)
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        await scene.queue_unlocalized_call(1, confidence=0.9)
        await asyncio.wait_for(scene.hear(2, confidence=0.9, settle=False), TEST_TIMEOUT_SECONDS)
        assert scene.fusion._metrics.rules_drops_by_reason == {ABSORBED_CALL_QUEUE_FULL_DROP_REASON: 1}
        assert scene.fusion._rules_queue.empty()  # no slot taken from surfaced detections
        await scene.evaluate_queued_calls()
        assert len(await scene.alerts("any")) == 1  # the queued one survived
    finally:
        await scene.close()


async def test_a_slow_alert_for_an_absorbed_call_stalls_no_other_animal(tmp_path: Path) -> None:
    scene = await _scene(tmp_path, rules=[modality_rule("any", [])], entity_notification_grace_seconds=0.0)
    dispatch = scene.fusion._dispatch_rule_action
    slow_started, finish_slow = asyncio.Event(), asyncio.Event()

    async def slow_first_dispatch(**kwargs) -> None:
        if not slow_started.is_set():
            slow_started.set()
            await finish_slow.wait()
        await dispatch(**kwargs)

    scene.fusion._dispatch_rule_action = slow_first_dispatch
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        await scene.hear(1, confidence=0.9, settle=False)
        await asyncio.wait_for(slow_started.wait(), TEST_TIMEOUT_SECONDS)
        second_animal = scene.hear(2, confidence=0.9, position_m=(-40.0, -35.0, 1.0), settle=False)
        await asyncio.wait_for(second_animal, TEST_TIMEOUT_SECONDS)
        same_animal = scene.hear(3, confidence=0.9, position_m=DEN_M, settle=False)
        await asyncio.wait_for(same_animal, TEST_TIMEOUT_SECONDS)
        assert len(await scene.alerts("any")) == 1
        finish_slow.set()
        await scene.settle()
        assert len(await scene.alerts("any")) == 2
    finally:
        finish_slow.set()
        await scene.close()


async def test_a_held_call_placed_in_a_suppressing_zone_does_not_alert(tmp_path: Path) -> None:
    """The fix carries a label the zone allows; the held call's own label is suppressed there."""
    scene = await _scene(tmp_path)
    try:
        await scene.storage.upsert_zone(
            zone_id="den",
            name="Den",
            zone_type="alert_zone",
            polygon_geo=[[37.00005, -122.0001], [37.0003, -122.0001], [37.0003, -121.9998], [37.00005, -121.9998]],
            properties={"suppress_labels": [COYOTE]},
            created_ns=seconds(0),
        )
        await scene.hear(0, confidence=0.9)
        (entity,) = scene.fusion.entity_reporting.registry.entities()
        entity.species_belief[OTHER_WILDLIFE_LABEL] = 0.5
        await scene.hear(1, confidence=0.9, position_m=DEN_M, label=OTHER_WILDLIFE_LABEL)
        assert not scene.fusion.entity_reporting.grace_window.is_pending(entity.entity_id)  # the fix joined it
        assert await _alert_counts(scene) == {"any": 0, "localized_only": 0, "not_localized_only": 0}
    finally:
        await scene.close()


async def test_an_absorbed_unknown_label_without_confidence_never_meets_the_rules(tmp_path: Path) -> None:
    match_all = {"id": "any", "when": {}, "actions": [{"type": "alert", "destination": "cop"}]}
    scene = await _scene(
        tmp_path, rules=[match_all | {"enabled": False}], entity_reporting_label_categories="wildlife,unknown"
    )
    try:
        await scene.hear(0, position_m=DEN_M)
        (entity,) = scene.fusion.entity_reporting.registry.entities()
        entity.species_belief["unknown"] = 1.0
        scene.fusion.rules_engine._rules[0].enabled = True
        await scene.hear(1, label="unknown", confidence=0.0)
        assert scene.fusion.entity_reporting.policy.absorbed_unlocalized_count == 1
        assert await scene.alerts("any") == []
        await scene.hear(2, confidence=0.1)  # the rule itself does match an absorbed call
        assert len(await scene.alerts("any")) == 1
    finally:
        await scene.close()


async def test_an_absorbed_call_alerts_with_its_own_entitys_track_only(tmp_path: Path) -> None:
    """Another track may not be stored yet, and the alert row's foreign key would then fail."""
    scene = await _scene(tmp_path)
    coordinator = scene.fusion.entity_reporting

    async def bind_to_an_unstored_track(**_kwargs):
        return track_state("trk-elsewhere")

    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        coordinator.feed_absorbed_bout_to_tracker = bind_to_an_unstored_track
        await scene.hear(1, confidence=0.9)
        (alert,) = await scene.alerts("any")
        assert alert["track_id"] is None
    finally:
        await scene.close()


def _record_rule_positions(scene: EntityAlertScene) -> list[tuple[float, float, float]]:
    positions: list[tuple[float, float, float]] = []
    evaluate = scene.fusion.rules_engine.evaluate

    async def recording_evaluate(*, detection, **kwargs):
        positions.append(tuple(detection.position_m))
        return await evaluate(detection=detection, **kwargs)

    scene.fusion.rules_engine.evaluate = recording_evaluate
    return positions


async def test_an_alert_survives_the_deletion_of_the_row_it_would_link_to(tmp_path: Path) -> None:
    scene = await _scene(tmp_path)
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        await scene.queue_unlocalized_call(1, confidence=0.9)
        db = scene.storage._require_db()
        await db.execute("DELETE FROM detections")
        await db.commit()
        scene.live_payloads.clear()
        await scene.evaluate_queued_calls()
        (alert,) = await scene.alerts("any")
        assert alert["detection_id"] is None
        assert [p["rule_id"] for p in scene.live_payloads if p["type"] == "alert"] == ["any", "localized_only"]
    finally:
        await scene.close()


@pytest.mark.parametrize(("hop_at_s", "still_located"), [(2, False), (3, True)])
async def test_a_reverted_hop_takes_its_fix_from_the_animal(tmp_path: Path, hop_at_s: int, still_located: bool) -> None:
    scene = await _scene(tmp_path)
    coordinator = scene.fusion.entity_reporting
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        await scene.hear(2, confidence=0.3, position_m=DEN_M)
        (entity,) = coordinator.registry.entities()
        entity.track_id = "trk-den"
        coordinator._on_relocation_reverted(
            RelocationRevert(
                track_id="trk-den",
                split_track_id="trk-other-bird",
                hop_time_ns=seconds(hop_at_s),
                reverted_at_ns=seconds(4),
            )
        )
        entity.track_id = None  # the scene's tracker does not know this track
        await scene.hear(5, confidence=0.9)
        assert len(await scene.alerts("localized_only")) == int(still_located)
    finally:
        await scene.close()


async def test_a_bearing_the_entity_does_not_adopt_is_not_where_its_calls_are_placed(tmp_path: Path) -> None:
    scene = await _scene(tmp_path, entity_bearing_evidence_absorption_enabled=False)
    positions = _record_rule_positions(scene)
    along_the_bearing_m = (12.0, 24.0, 1.0)
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        await scene.hear(5, confidence=0.3, position_m=along_the_bearing_m, range_projection_mode="range_asymptotic")
        await scene.hear(10, confidence=0.9)
        (entity,) = scene.fusion.entity_reporting.registry.entities()
        assert entity.state == "pinpointed" and entity.detection_count == 2
        fix_m, bearing_m, call_m = positions
        assert bearing_m != fix_m and call_m == fix_m
    finally:
        await scene.close()


async def test_shutdown_flushes_the_grace_window_and_counts_abandoned_calls(tmp_path: Path) -> None:
    """The server cancels ``stop`` when it takes too long; here absorbed calls never finish."""
    scene = await _scene(tmp_path)
    coordinator = scene.fusion.entity_reporting

    async def never_finishes(**_kwargs) -> None:
        await asyncio.Event().wait()

    try:
        await scene.hear(0, label=OTHER_WILDLIFE_LABEL, position_m=DEN_M)
        await scene.hear(1, confidence=0.9)  # held
        coordinator.on_call_absorbed = never_finishes
        for at_s in (2, 3):
            await scene.hear(at_s, label=OTHER_WILDLIFE_LABEL, settle=False)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(scene.fusion.stop(), SHUTDOWN_BUDGET_SECONDS)
        assert len(await scene.alerts("not_localized_only")) == 1
        assert scene.fusion._metrics.rules_drops_by_reason == {ABSORBED_CALL_ABANDONED_DROP_REASON: 2}
    finally:
        await scene.close()


async def test_shutdown_cancelled_in_an_earlier_stage_still_flushes_the_grace_window(tmp_path: Path) -> None:
    scene = await _scene(tmp_path)

    async def never_joins() -> None:
        await asyncio.Event().wait()

    try:
        await scene.hear(0, confidence=0.9)  # held
        scene.fusion._localization_queue.join = never_joins
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(scene.fusion.stop(), SHUTDOWN_BUDGET_SECONDS)
        assert len(await scene.alerts("not_localized_only")) == 1
    finally:
        await scene.close()


async def test_replay_waits_for_absorbed_calls_instead_of_dropping_them(tmp_path: Path) -> None:
    scene = await _scene(tmp_path, fusion_rules_queue_size=1, fusion_offline_replay_mode=True)
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        await scene.queue_unlocalized_call(1, confidence=0.3)
        assert _fusion_pipeline_busy(scene.fusion)
        queue_status = (await scene.fusion.status())["queue"]
        assert (queue_status["absorbed_call_rules_depth"], queue_status["absorbed_call_rules_max"]) == (1, 1)
        waiting = asyncio.create_task(scene.hear(2, confidence=0.9, settle=False))
        await asyncio.sleep(GRACE_WAIT_SECONDS)
        assert not waiting.done()
        scene.fusion.absorbed_call_rules.start()
        await asyncio.wait_for(waiting, TEST_TIMEOUT_SECONDS)
        await drain_fusion_queues(scene.fusion, timeout_seconds=TEST_TIMEOUT_SECONDS)
        assert not _fusion_pipeline_busy(scene.fusion)
        assert len(await scene.alerts("any")) == 1
        assert scene.fusion._metrics.rules_drops_by_reason == {}
    finally:
        await scene.close()
