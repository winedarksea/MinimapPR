"""An alert keeps the audio and snapshot of the one call that raised it.

Each simulated call is a tone of its own pitch, so a stored clip tells which call it is.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.core.speech_contracts import SpeechUtterance
from minimappr.models import ClassificationResult
from minimappr.storage.evidence_clip_queries import AUDIO_SOURCE_EVIDENCE, AUDIO_SOURCE_NONE
from minimappr.utils.audio import read_wav_mono
from tests.bird_entity_helpers import seconds
from tests.entity_alert_scene import (
    COYOTE,
    DEN_M,
    LONG_GRACE_SECONDS,
    NODE_POSITION_M,
    SAMPLE_RATE_HZ,
    EntityAlertScene,
    entity_alert_scene,
    modality_rule,
)

ANY_RULE = [modality_rule("any", [])]
AUDIO_KEPT = {"snippet_retention_seconds": 86_400}
QUIET_CALL_HZ, ALERTING_CALL_HZ, LATER_CALL_HZ = 500.0, 1_500.0, 3_000.0


def tone(frequency_hz: float) -> np.ndarray:
    seconds_axis = np.arange(SAMPLE_RATE_HZ) / SAMPLE_RATE_HZ
    return (0.3 * np.sin(2.0 * np.pi * frequency_hz * seconds_axis)).astype(np.float32)


def heard_frequency_hz(path: Path) -> float:
    samples, sample_rate_hz = read_wav_mono(path)
    return float(np.argmax(np.abs(np.fft.rfft(samples)))) * sample_rate_hz / samples.size


def clip_files(scene: EntityAlertScene) -> list[Path]:
    return sorted(scene.fusion.settings.evidence_clip_dir.glob("*"))


async def evidence_frequency_hz(scene: EntityAlertScene, alert: dict) -> float:
    row = await scene.storage.get_alert(alert["id"])
    return heard_frequency_hz(scene.fusion.settings.evidence_clip_dir / row["evidence_file_name"])


@pytest.mark.parametrize("position_m", [None, DEN_M])
async def test_alert_keeps_the_call_that_raised_it_after_later_calls_merge(tmp_path: Path, position_m) -> None:
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, **AUDIO_KEPT)
    try:
        await scene.hear(0, confidence=0.3, position_m=position_m, audio=tone(QUIET_CALL_HZ))
        await scene.end_grace()
        assert await scene.alerts("any") == []
        await scene.hear(10, confidence=0.8, position_m=position_m, audio=tone(ALERTING_CALL_HZ))
        await scene.hear(20, confidence=0.95, position_m=position_m, audio=tone(LATER_CALL_HZ))
        (alert,) = await scene.alerts("any")

        assert alert["audio_source"] == AUDIO_SOURCE_EVIDENCE
        assert await evidence_frequency_hz(scene, alert) == pytest.approx(ALERTING_CALL_HZ, abs=2.0)
        assert len(clip_files(scene)) == 1  # calls no rule fired on leave nothing
        evidence = alert["payload"]["evidence"]
        assert evidence["label"] == COYOTE
        assert evidence["label_confidence"] == pytest.approx(0.8)
        assert evidence["scores"] == {COYOTE: pytest.approx(0.8)}
        assert evidence["event_time_ns"] == seconds(10)
        if position_m is None:
            assert evidence["direction"] is None
        else:
            assert evidence["direction"]["bearing_deg"] == pytest.approx(26.6, abs=0.1)
    finally:
        await scene.close()


async def test_a_held_call_that_alerts_later_brings_its_own_audio(tmp_path: Path) -> None:
    """The localizing call releases the held ones; it is too quiet, a held one is not."""
    scene = await entity_alert_scene(
        tmp_path, rules=ANY_RULE, entity_notification_grace_seconds=LONG_GRACE_SECONDS, **AUDIO_KEPT
    )
    try:
        await scene.hear(0, confidence=0.3, audio=tone(QUIET_CALL_HZ))
        await scene.hear(3, confidence=0.8, audio=tone(ALERTING_CALL_HZ))
        await scene.hear(6, confidence=0.3, position_m=DEN_M, audio=tone(LATER_CALL_HZ))
        (alert,) = await scene.alerts("any")
        assert await evidence_frequency_hz(scene, alert) == pytest.approx(ALERTING_CALL_HZ, abs=2.0)
        assert alert["payload"]["evidence"]["reporting_modality"] == "omni"  # as heard, not as re-placed
    finally:
        await scene.close()


async def test_no_audio_is_written_for_calls_that_raise_no_alert_and_memory_is_given_back(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, **AUDIO_KEPT)
    try:
        for at_s in (0, 10, 20):
            await scene.hear(at_s, confidence=0.3, position_m=DEN_M)
        assert clip_files(scene) == []
        assert scene.fusion.alert_evidence.audio_budget.held_bytes == 0
    finally:
        await scene.close()


async def test_audio_past_the_memory_limit_is_not_held_and_the_alert_says_so(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, evidence_clip_max_held_megabytes=0.0, **AUDIO_KEPT)
    try:
        await scene.hear(0, position_m=DEN_M)
        (alert,) = await scene.alerts("any")
        assert (alert["audio_source"], alert["audio_unavailable_reason"]) == (AUDIO_SOURCE_NONE, "memory_limit")
        assert clip_files(scene) == []
    finally:
        await scene.close()


async def test_every_alert_of_one_call_shares_its_clip(tmp_path: Path) -> None:
    rules = [modality_rule("first", []), modality_rule("second", [])]
    scene = await entity_alert_scene(tmp_path, rules=rules, **AUDIO_KEPT)
    try:
        await scene.hear(0, position_m=DEN_M)
        clip_ids = {(await scene.alerts(rule_id))[0]["evidence_clip_id"] for rule_id in ("first", "second")}
        assert len(clip_ids) == len(clip_files(scene)) == 1
    finally:
        await scene.close()


# --- rules that keep audio off the disk ---------------------------------------------------------


async def refused(scene: EntityAlertScene, rule_id: str = "any") -> str:
    (alert,) = await scene.alerts(rule_id)
    assert alert["audio_source"] == AUDIO_SOURCE_NONE
    assert alert["payload"]["evidence"]["label"]  # the snapshot is kept in any case
    assert clip_files(scene) == []
    assert (await scene.storage.get_alert(alert["id"]))["evidence_file_name"] is None
    return alert["audio_unavailable_reason"]


async def test_the_global_audio_opt_out_covers_evidence(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, snippet_retention_seconds=0)
    try:
        await scene.hear(0, position_m=DEN_M)
        assert await refused(scene) == "audio_not_kept_for_this_label"
    finally:
        await scene.close()


@pytest.mark.parametrize(
    ("features", "reason"), [({}, None), ({"below_display_threshold": True}, "below_display_threshold")]
)
async def test_a_result_below_the_display_threshold_never_keeps_audio(tmp_path: Path, features, reason) -> None:
    """Asked directly: a visible track may surface such a call, but its row keeps no audio either."""
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, **AUDIO_KEPT)
    try:
        classified = SimpleNamespace(
            classification=ClassificationResult(label=COYOTE, confidence=0.9, scores={}, features=features),
            label_category="wildlife",
        )
        assert reason == scene.fusion.alert_evidence._withheld_at_capture(
            classified, retention_tier="short", suppressed_by_zone=False, contains_speech=False
        )
    finally:
        await scene.close()


async def test_a_retention_rule_that_keeps_no_audio_of_a_label_covers_evidence_without_a_restart(tmp_path: Path) -> None:
    policy_path = tmp_path / "retention.json"
    no_coyote_audio = {
        "id": "no-coyote-audio",
        "priority": 5_000,
        "match": {"label": COYOTE},
        "actions": {"snippet_max_age_seconds": 0},
    }
    rules = [modality_rule("first", []), modality_rule("second", [], min_confidence=0.95)]
    scene = await entity_alert_scene(tmp_path, rules=rules, retention_policy_path=policy_path, **AUDIO_KEPT)
    try:
        policy_path.write_text(json.dumps({"rules": [no_coyote_audio]}), encoding="utf-8")
        await scene.hear(0, position_m=DEN_M)
        assert await refused(scene, "first") == "audio_not_kept_for_this_label"
        policy_path.write_text(json.dumps({"rules": []}), encoding="utf-8")
        await scene.hear(10, confidence=0.97, position_m=DEN_M)
        assert (await scene.alerts("second"))[0]["audio_source"] == AUDIO_SOURCE_EVIDENCE
        policy_path.write_text("{", encoding="utf-8")
        assert await scene.fusion.alert_evidence._withheld_by_retention_policy({}) == "retention_policy_unreadable"
    finally:
        await scene.close()


async def test_a_zone_drawn_after_the_call_was_heard_still_bars_its_audio(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, **AUDIO_KEPT)
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        await add_square_zone(scene, "private", DEN_M, 2.0, zone_type="exclusion_zone")
        await scene.hear(1, position_m=DEN_M)  # the pipeline still has the zones it read at 0 s
        assert await refused(scene) == "suppressed_by_zone"
    finally:
        await scene.close()


SPEECH = "speech"
SPEECH_RULE = [
    {
        "id": "any",
        "when": {"labels": [SPEECH], "min_confidence": 0.5},
        "actions": [{"type": "alert", "destination": "cop"}],
    }
]
SPEECH_AUDIO_KEPT = {
    **AUDIO_KEPT,
    "speech_audio_retention_enabled": True,
    "speech_capture_direction_settle_seconds": 0.0,
}


async def speech_scene(tmp_path: Path, **overrides) -> EntityAlertScene:
    scene = await entity_alert_scene(tmp_path, rules=SPEECH_RULE, **{**SPEECH_AUDIO_KEPT, **overrides})
    # Turned on after start: the capture pipeline itself (model, scanner) is not under test.
    scene.fusion.settings.stt_enabled = overrides.get("stt_enabled", True)
    return scene


async def add_square_zone(scene: EntityAlertScene, zone_id: str, center_m, half_width_m: float, zone_type="custom") -> None:
    frame = scene.fusion.coordinate_frame
    x, y, _ = center_m
    corners = [(x - half_width_m, y - half_width_m), (x + half_width_m, y - half_width_m),
               (x + half_width_m, y + half_width_m), (x - half_width_m, y + half_width_m)]
    points = [frame.local_to_geo((east, north, 0.0)) for east, north in corners]
    await scene.storage.upsert_zone(
        zone_id=zone_id,
        name=zone_id,
        zone_type=zone_type,
        polygon_geo=[[point.lat, point.lon] for point in points],
        properties={},
        created_ns=time.time_ns(),
    )


async def test_speech_audio_is_kept_only_when_the_operator_keeps_speech_audio(tmp_path: Path) -> None:
    scene = await speech_scene(tmp_path, speech_audio_retention_enabled=False)
    try:
        await scene.hear(0, label=SPEECH, position_m=DEN_M)
        assert await refused(scene) == "speech_audio_not_kept"
    finally:
        await scene.close()


async def test_permitted_speech_is_kept(tmp_path: Path) -> None:
    scene = await speech_scene(tmp_path)
    try:
        await scene.hear(0, label=SPEECH, position_m=DEN_M)
        (alert,) = await scene.alerts("any")
        assert alert["audio_source"] == AUDIO_SOURCE_EVIDENCE
    finally:
        await scene.close()


async def test_speech_from_a_no_recording_zone_is_not_kept(tmp_path: Path) -> None:
    scene = await speech_scene(tmp_path, speech_capture_deny_zone_ids="den")
    try:
        await add_square_zone(scene, "den", DEN_M, 2.0)
        await scene.hear(0, label=SPEECH, position_m=DEN_M)
        assert await refused(scene) == "skip_deny_zone"
    finally:
        await scene.close()


async def test_speech_of_unknown_direction_near_a_no_recording_zone_is_not_kept(tmp_path: Path) -> None:
    """Commit 824c451e: the talker may be anywhere around the node, also in the zone."""
    scene = await speech_scene(tmp_path, speech_capture_deny_zone_ids="porch", speech_capture_bearing_range_m=10.0)
    try:
        await add_square_zone(scene, "porch", (8.0, 0.0, 0.0), 2.0)  # the node itself is outside it
        await scene.hear(0, label=SPEECH)
        assert await refused(scene) == "skip_unknown_direction_near_deny_zone"
    finally:
        await scene.close()


async def test_speech_of_unknown_direction_far_from_any_such_zone_is_kept(tmp_path: Path) -> None:
    scene = await speech_scene(tmp_path, speech_capture_deny_zone_ids="porch", speech_capture_bearing_range_m=10.0)
    try:
        await add_square_zone(scene, "porch", (80.0, 0.0, 0.0), 2.0)
        await scene.hear(0, label=SPEECH)
        (alert,) = await scene.alerts("any")
        assert alert["audio_source"] == AUDIO_SOURCE_EVIDENCE
    finally:
        await scene.close()


async def test_speech_heard_under_another_label_is_speech(tmp_path: Path) -> None:
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, **AUDIO_KEPT)
    try:
        await scene.hear(0, position_m=DEN_M, extra_scores={"Speech": 0.7})
        assert await refused(scene) == "speech_audio_not_kept"
    finally:
        await scene.close()


@pytest.mark.parametrize("label", ["Conversation", "Whispering", "Narration, monologue", "Babbling", "Singing", "Child singing"])
async def test_voices_that_detections_file_as_unknown_are_speech_for_evidence(tmp_path: Path, label: str) -> None:
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, **AUDIO_KEPT)
    try:
        assert scene.fusion.taxonomy_provider.category_for_label(label) == "unknown"
        await scene.hear(0, position_m=DEN_M, extra_scores={label: 0.7})
        assert await refused(scene) == "speech_audio_not_kept"
    finally:
        await scene.close()


def barred_utterance(at_s: float, *, node_id: str = "den-node") -> SpeechUtterance:
    start_ns, end_ns = seconds(at_s), seconds(at_s + 0.5)
    return SpeechUtterance("utt", node_id, ("den-node:0",), start_ns, end_ns, start_ns, end_ns, 0.9)


async def test_a_clip_goes_when_the_speech_pipeline_later_bars_its_speech(tmp_path: Path) -> None:
    scene = await speech_scene(tmp_path)
    try:
        await scene.hear(0, label=SPEECH, position_m=DEN_M)
        for elsewhere in (barred_utterance(30), barred_utterance(0, node_id="other-node")):
            await scene.fusion.alert_evidence.on_speech_barred(elsewhere)
        assert len(clip_files(scene)) == 1
        await scene.fusion.alert_evidence.on_speech_barred(barred_utterance(0.8))
        assert await refused(scene) == "skip_barred_by_speech_pipeline"
    finally:
        await scene.close()


@pytest.mark.parametrize("barred_during_the_write", [False, True])
async def test_speech_barred_before_its_clip_is_stored_is_not_kept(
    tmp_path: Path, monkeypatch, barred_during_the_write: bool
) -> None:
    """Whatever the classifier called the call: the pipeline heard speech in it."""
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, **AUDIO_KEPT)
    evidence = scene.fusion.alert_evidence
    insert = scene.storage.insert_evidence_clip

    async def barred_first(*args, **kwargs):
        await evidence.on_speech_barred(barred_utterance(0))
        return await insert(*args, **kwargs)

    try:
        if barred_during_the_write:
            monkeypatch.setattr(scene.storage, "insert_evidence_clip", barred_first)
        else:
            await evidence.on_speech_barred(barred_utterance(0))
        await scene.hear(0, position_m=DEN_M)
        assert await refused(scene) == "skip_barred_by_speech_pipeline"
    finally:
        await scene.close()


async def test_absorbed_call_heard_in_an_exclusion_zone_is_not_kept(tmp_path: Path) -> None:
    """Its animal is elsewhere, so the rules may alert; the audio is still from the zone."""
    scene = await entity_alert_scene(tmp_path, rules=ANY_RULE, **AUDIO_KEPT)
    try:
        await scene.hear(0, confidence=0.3, position_m=DEN_M)
        await add_square_zone(scene, "private", NODE_POSITION_M, 2.0, zone_type="exclusion_zone")
        await scene.hear(20, confidence=0.9)  # late enough for the zones to be read again
        assert await refused(scene) == "suppressed_by_zone"
    finally:
        await scene.close()
