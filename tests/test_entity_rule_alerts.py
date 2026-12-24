"""Alerts per (animal, rule): late positions, rising confidence, repeats, second animals, and
the "any / localized / not localized" choice, from classified renders to stored alerts."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from minimappr.core.fusion_stage_carriers import DetectionProduct
from minimappr.models import DetectionEvent
from tests.bird_entity_helpers import seconds
from tests.entity_alert_scene import (
    CHOICE_RULES,
    COYOTE,
    DEN_M,
    FAR_DEN_M,
    GRACE_SECONDS,
    LONG_GRACE_SECONDS,
    TEST_TIMEOUT_SECONDS,
    NODE_POSITION_M,
    entity_alert_scene,
    modality_rule,
)

COOLDOWN_SECONDS = 0.6


async def test_coyote_localized_after_the_grace_window_still_alerts_once(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path)
    try:
        await scene.hear(0)
        await scene.end_grace()
        assert await scene.alerts() == []  # localized-only by default
        await scene.hear(10, position_m=DEN_M)
        assert len(await scene.alerts()) == 1
        scene.expire_cooldowns()
        await scene.hear(20, position_m=DEN_M)
        assert len(await scene.alerts()) == 1
    finally:
        await scene.close()


@pytest.mark.parametrize("position_m", [None, DEN_M])
async def test_confidence_rising_later_alerts_once(tmp_path: Path, position_m) -> None:
    scene = await entity_alert_scene(tmp_path, rules=[modality_rule("any", [])])
    try:
        await scene.hear(0, confidence=0.3, position_m=position_m)
        await scene.end_grace()
        assert await scene.alerts("any") == []
        for at_s in (10, 20):
            await scene.hear(at_s, confidence=0.9, position_m=position_m)
            await scene.end_grace()
        assert len(await scene.alerts("any")) == 1
    finally:
        await scene.close()


async def test_repeats_of_one_animal_do_not_silence_a_second_one(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path)
    try:
        await scene.hear(0, position_m=DEN_M)
        assert len(await scene.alerts()) == 1
        scene.expire_cooldowns()
        await scene.hear(10, position_m=DEN_M)  # must not restart the cooldown
        await scene.hear(20, position_m=FAR_DEN_M)
        assert len(await scene.alerts()) == 2
    finally:
        await scene.close()


async def test_a_second_animal_alerts_once_the_real_cooldown_has_passed(tmp_path: Path) -> None:
    rule = modality_rule("any", []) | {"cooldown_seconds": COOLDOWN_SECONDS}
    scene = await entity_alert_scene(tmp_path, rules=[rule])
    try:
        await scene.hear(0, position_m=DEN_M)
        for at_s in (5, 10, 15):  # one animal keeps calling across the whole cooldown
            await asyncio.sleep(COOLDOWN_SECONDS / 3)
            await scene.hear(at_s, position_m=DEN_M)
        await scene.hear(20, position_m=FAR_DEN_M)
        assert len(await scene.alerts("any")) == 2
    finally:
        await scene.close()


async def test_a_rule_held_back_by_its_cooldown_is_used_up_for_that_animal(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path)
    try:
        await scene.hear(0, position_m=DEN_M)
        await scene.hear(5, position_m=FAR_DEN_M)
        assert len(scene.fusion.entity_reporting.registry.entities()) == 2
        scene.expire_cooldowns()
        await scene.hear(10, position_m=FAR_DEN_M)
        assert len(await scene.alerts()) == 1
    finally:
        await scene.close()


@pytest.mark.parametrize(
    ("localized_at_s", "grace_ends_first", "expected"),
    [
        (None, True, {"any": 1, "localized_only": 0, "not_localized_only": 1}),
        (1, False, {"any": 1, "localized_only": 1, "not_localized_only": 0}),
        (10, True, {"any": 1, "localized_only": 1, "not_localized_only": 1}),
    ],
    ids=["never_localized", "localized_within_grace", "localized_after_grace"],
)
async def test_each_localization_choice(tmp_path: Path, localized_at_s, grace_ends_first, expected) -> None:
    grace_seconds = GRACE_SECONDS if grace_ends_first else LONG_GRACE_SECONDS
    scene = await entity_alert_scene(tmp_path, rules=CHOICE_RULES, entity_notification_grace_seconds=grace_seconds)
    try:
        await scene.hear(0)
        if grace_ends_first:
            await scene.end_grace()
        if localized_at_s is not None:
            await scene.hear(localized_at_s, position_m=DEN_M)
        assert {rule_id: len(await scene.alerts(rule_id)) for rule_id in expected} == expected
    finally:
        await scene.close()


async def test_an_unlocalized_call_of_a_located_animal_is_judged_as_localized(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=CHOICE_RULES)
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        await scene.hear(10, confidence=0.9)
        assert [len(await scene.alerts(rule["id"])) for rule in CHOICE_RULES] == [1, 1, 0]
    finally:
        await scene.close()


async def test_a_separately_stored_unlocalized_call_of_a_located_animal_is_judged_as_localized(tmp_path: Path) -> None:
    """Classified while the animal's report was still queued, so it got a row of its own."""
    scene = await entity_alert_scene(tmp_path, rules=CHOICE_RULES)
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        (report,) = await scene.storage.list_detections(limit=10)
        call = DetectionEvent.model_validate(report).model_copy(
            update={
                "id": "det-own-row",
                "timestamp_ns": seconds(0.1),
                "reporting_modality": "omni",
                "spatial_display_mode": "node_only",
                "position_m": NODE_POSITION_M,
                "label_confidence": 0.9,
            }
        )
        await scene.fusion._process_rules_and_delivery(
            DetectionProduct(
                detection=call, track=None, suppressed_by_zone=False, suppression_reasons=[],
                pipeline_item_id=call.id, event_time_ns=call.timestamp_ns,
            )
        )
        assert len(scene.fusion.entity_reporting.registry.entities()) == 1
        assert [len(await scene.alerts(rule["id"])) for rule in CHOICE_RULES] == [1, 1, 0]
        assert (await scene.alerts("any"))[0]["detection_id"] == report["id"]
    finally:
        await scene.close()


async def test_a_loud_call_held_in_the_grace_window_alerts_at_the_later_faint_fix(tmp_path: Path) -> None:
    scene = await entity_alert_scene(
        tmp_path, rules=CHOICE_RULES, entity_notification_grace_seconds=LONG_GRACE_SECONDS
    )
    try:
        await scene.hear(0, confidence=0.3)
        await scene.hear(1, confidence=0.9)  # absorbed while held
        await scene.hear(2, confidence=0.3, position_m=DEN_M)
        assert [len(await scene.alerts(rule["id"])) for rule in CHOICE_RULES] == [1, 1, 0]
    finally:
        await scene.close()


async def test_an_absorbed_call_reaches_rules_and_nothing_else(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=[modality_rule("any", [])])
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        rows_before = await scene.storage.list_detections(limit=10)
        pings_before = await scene.storage.list_pings(limit=10)
        scene.live_payloads.clear()
        await scene.hear(10, confidence=0.9)
        (alert,) = await scene.alerts("any")
        rows_after = await scene.storage.list_detections(limit=10)
        assert alert["detection_id"] == rows_after[0]["id"]  # links to the row that absorbed it
        # The entity's own pulse and the alert, but no second detection.
        assert [payload["type"] for payload in scene.live_payloads] == ["entity", "alert"]
        assert len(rows_after) == len(rows_before) == 1
        assert rows_after[0]["label_confidence"] == rows_before[0]["label_confidence"]
        assert await scene.storage.list_pings(limit=10) == pings_before
    finally:
        await scene.close()


async def test_an_absorbed_call_in_a_suppressing_zone_does_not_alert(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=[modality_rule("any", [])])
    try:
        await scene.hear(0, confidence=0.3)
        await scene.end_grace()
        await scene.storage.upsert_zone(
            zone_id="kennel",
            name="Kennel",
            zone_type="alert_zone",
            polygon_geo=[[36.99, -122.01], [37.01, -122.01], [37.01, -121.99], [36.99, -121.99]],
            properties={"suppress_labels": [COYOTE]},
            created_ns=seconds(1),
        )
        await scene.hear(10, confidence=0.9)
        assert scene.fusion.entity_reporting.policy.absorbed_unlocalized_count == 1
        assert await scene.alerts("any") == []
    finally:
        await scene.close()


async def test_a_slow_or_failing_dispatch_does_not_alert_twice(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=[modality_rule("any", [])])
    dispatched: list[str] = []
    release_dispatch = asyncio.Event()

    async def slow_failing_dispatch(*, rule_id: str, **_kwargs) -> None:
        dispatched.append(rule_id)
        await release_dispatch.wait()
        raise RuntimeError("alert store unavailable")

    scene.fusion._dispatch_rule_action = slow_failing_dispatch
    try:
        used_up_rule_ids: set[str] = set()
        call = DetectionEvent(
            id="det-1", timestamp_ns=seconds(0), position_m=DEN_M, confidence=0.8, gdop=1.0,
            label=COYOTE, label_category="wildlife", label_confidence=0.9, reference_sensor="den-node:ch0",
        )
        first = asyncio.create_task(scene.fusion._evaluate_and_dispatch_rules(call, None, used_up_rule_ids))
        await asyncio.sleep(0)
        await asyncio.wait_for(  # while the first is slow; a second dispatch would wait forever
            scene.fusion._evaluate_and_dispatch_rules(call, None, used_up_rule_ids), TEST_TIMEOUT_SECONDS
        )
        release_dispatch.set()
        with pytest.raises(RuntimeError):
            await first
        await scene.fusion._evaluate_and_dispatch_rules(call, None, used_up_rule_ids)  # after it failed
        assert dispatched == ["any"]
    finally:
        await scene.close()


async def test_alert_memory_ends_with_the_entity(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, entity_max_tracked_entities=1)
    try:
        coordinator = scene.fusion.entity_reporting
        await scene.hear(0, position_m=DEN_M)
        await scene.hear(5, position_m=FAR_DEN_M)  # evicts the first entity
        await coordinator.maintain_once(now_ns=seconds(6))
        live_ids = {entity.entity_id for entity in coordinator.registry.entities()}
        assert len(live_ids) == 1 and coordinator.grace_window.remembered_entity_ids() == live_ids
        await coordinator.maintain_once(now_ns=seconds(5 + 301))  # past entity_expiry_seconds
        assert coordinator.grace_window.remembered_entity_ids() == set()
        scene.expire_cooldowns()
        await scene.hear(400, position_m=FAR_DEN_M)  # a new visit is a new animal
        assert len(await scene.alerts()) == 2
    finally:
        await scene.close()


@pytest.mark.parametrize(
    ("label", "rule_id"),
    [("gunshot", "gunshot_alert"), ("alarm_t3", "temporal_alarm_alert"), ("speech", "human_perimeter")],
)
async def test_default_rules_outside_entity_categories_still_fire_per_detection(tmp_path: Path, label, rule_id) -> None:
    scene = await entity_alert_scene(tmp_path)
    try:
        for at_s in (0, 100):  # separate reporting windows
            await scene.hear(at_s, label=label)
            scene.expire_cooldowns()
        assert scene.fusion.entity_reporting.registry.entities() == []
        assert len(await scene.alerts(rule_id)) == 2
    finally:
        await scene.close()
