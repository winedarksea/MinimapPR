"""Rejected triggers are not a stop of detection; triggers that are not examined are."""

from __future__ import annotations

import asyncio
import itertools
import math
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import minimappr.core.fusion_node as fusion_module
from minimappr.config import Settings
from minimappr.core.detection_progress import DetectionProgressLimits, DetectionProgressTracker
from minimappr.core.detection_progress_settings import (
    DETECTION_PROGRESS_SETTING_SPECS,
    detection_progress_limits_from_settings,
    detection_progress_patch_errors,
)
from minimappr.core.fusion_node import EventCandidate, LocalizedCandidate
from minimappr.models import TimeQuality
from tests.test_fusion_node import _make_minimal_fusion

SECOND_NS = 1_000_000_000
STAGES = ("localization", "classification", "rules")
ONE_WORKER_EACH = dict.fromkeys(STAGES, 1)
START_NS = 1_800_000_000 * SECOND_NS


def _at(seconds: float) -> int:
    return START_NS + int(seconds * SECOND_NS)


def _health(progress: DetectionProgressTracker, *, now_s: float, workers: dict[str, int] = ONE_WORKER_EACH) -> dict:
    return progress.health(now_ns=_at(now_s), running_worker_count_by_stage=workers)


def _stop_reason(progress: DetectionProgressTracker, now_s: float, **about) -> str | None:
    health = _health(progress, now_s=now_s, **about)
    assert health["active_drought"] is (health["detection_stop_reason"] is not None)
    return health["detection_stop_reason"]


def _work(progress: DetectionProgressTracker, second: float, *, stage: str = "classification",
          drop: str | None = None, takes_s: float = 0.0) -> None:
    item_id = f"evt-{stage}-{second}"
    progress.item_started(stage_name=stage, item_id=item_id, now_ns=_at(second - takes_s))
    if drop is not None:
        progress.note_drop(stage_name=stage, reason=drop, item_id=item_id)
    progress.item_finished(stage_name=stage, item_id=item_id, now_ns=_at(second))


def test_a_night_of_rejected_triggers_is_not_a_stop() -> None:
    progress = DetectionProgressTracker(STAGES)
    for second in range(0, 3600, 20):
        _work(progress, second, stage="localization")
        _work(progress, second, drop="empty_classification")
    health = _health(progress, now_s=3600)
    assert health["detection_stop_reason"] is None
    assert health["sounds_heard_none_recognised"] is True


@pytest.mark.parametrize(
    ("stage", "drop"),
    [("localization", "buffer_lag_timeout"), ("localization", "no_window"), ("classification", "backend_failure")],
)
def test_triggers_that_are_never_examined_are_a_stop_until_the_work_goes_well(stage: str, drop: str) -> None:
    progress = DetectionProgressTracker(STAGES)
    for second in range(0, 60, 3):
        _work(progress, second, stage=stage, drop=drop)
    assert _stop_reason(progress, 59) is None, "a hiccup"
    _work(progress, 61, stage=stage, drop=drop)
    assert _stop_reason(progress, 62) == "processing_fails"
    assert _health(progress, now_s=62)["sounds_heard_none_recognised"] is False
    _work(progress, 63, stage=stage)
    assert _stop_reason(progress, 64) == "processing_mostly_fails", "one success proves no repair"
    for second in range(66, 102, 3):
        _work(progress, second, stage=stage)
    assert _stop_reason(progress, 102) is None


def test_a_failing_classifier_is_not_hidden_by_working_localization_or_skipped_chunks() -> None:
    progress = DetectionProgressTracker(STAGES)
    for second in range(0, 200, 10):
        _work(progress, second, stage="localization")
        _work(progress, second, drop="backend_failure")
        _work(progress, second + 1, drop="chunk_suppressed")
    assert _stop_reason(progress, 200) == "processing_fails"


def test_a_mostly_failing_stage_is_reported_and_a_mostly_working_one_is_not() -> None:
    mostly_failing, mostly_working = DetectionProgressTracker(STAGES), DetectionProgressTracker(STAGES)
    for number in range(60):
        fails = number % 5 != 4
        _work(mostly_failing, number * 5, drop="backend_failure" if fails else None)
        _work(mostly_working, number * 5, drop=None if fails else "backend_failure")
        mostly_failing.detection_emitted(now_ns=_at(number * 5))
        if number >= 45:
            assert _stop_reason(mostly_failing, number * 5 + 1) == "processing_mostly_fails", number
        assert _stop_reason(mostly_working, number * 5 + 1) is None, number


def test_a_fault_stays_in_silence_with_its_age() -> None:
    progress = DetectionProgressTracker(STAGES)
    _work(progress, 0)
    for second in range(30, 630, 30):
        _work(progress, second, drop="backend_failure")
    health = _health(progress, now_s=100_030)
    assert health["detection_stop_reason"] == "processing_fails"
    assert health["seconds_since_stop_began"] == 100_000


def test_it_tells_how_many_sounds_failed_since_one_got_through() -> None:
    progress = DetectionProgressTracker(STAGES)
    for hour in range(4):
        _work(progress, hour * 3600, stage="localization", drop="no_window" if hour % 2 else None)
        if hour % 2 == 0:
            _work(progress, hour * 3600 + 1, drop="backend_failure")
            _work(progress, hour * 3600 + 2, drop="chunk_suppressed")
    health = _health(progress, now_s=4 * 3600)
    assert (health["failed_sounds_since_one_got_through"], health["detection_stop_reason"]) == (4, None)
    assert health["seconds_since_a_sound_got_through"] is None
    _work(progress, 5 * 3600, drop="empty_classification")
    health = _health(progress, now_s=6 * 3600)
    assert health["failed_sounds_since_one_got_through"] == 0


def test_sounds_that_are_rejected_before_the_failing_stage_say_nothing_about_it() -> None:
    progress = DetectionProgressTracker(STAGES)
    _work(progress, 0, drop="empty_classification")
    for half_hour in range(1, 11):
        if half_hour % 2:
            _work(progress, half_hour * 1800, stage="localization")
            _work(progress, half_hour * 1800 + 1, drop="backend_failure")
        else:
            _work(progress, half_hour * 1800, stage="localization", drop="low_energy")
        health = _health(progress, now_s=half_hour * 1800 + 2)
        assert health["failed_sounds_since_one_got_through"] == (half_hour + 1) // 2
        assert health["seconds_since_a_sound_got_through"] == half_hour * 1800 + 2
    _work(progress, 20_000, stage="rules")
    assert _health(progress, now_s=20_001)["failed_sounds_since_one_got_through"] == 0


def test_it_tells_when_a_sound_last_failed() -> None:
    progress = DetectionProgressTracker(STAGES)
    assert _health(progress, now_s=0)["seconds_since_last_failed_sound"] is None
    _work(progress, 10, stage="rules", drop=None)
    progress.item_started(stage_name="rules", item_id="broken", now_ns=_at(20))
    progress.note_failure(stage_name="rules", item_id="broken")
    progress.item_finished(stage_name="rules", item_id="broken", now_ns=_at(20))
    for hour in range(1, 25):
        _work(progress, hour * 3600, drop="empty_classification")
    health = _health(progress, now_s=86_420)
    assert (health["failed_sounds_since_one_got_through"], health["seconds_since_last_failed_sound"]) == (1, 86_400)


def test_the_age_is_that_of_a_failure_that_is_counted() -> None:
    progress = DetectionProgressTracker(STAGES)
    progress.item_started(stage_name="rules", item_id="broken", now_ns=_at(0))
    progress.note_failure(stage_name="rules", item_id="broken")
    progress.item_finished(stage_name="rules", item_id="broken", now_ns=_at(0))
    _work(progress, 86_280, drop="backend_failure")
    health = _health(progress, now_s=86_400)
    assert (health["failed_sounds_since_one_got_through"], health["seconds_since_last_failed_sound"]) == (2, 120)
    _work(progress, 86_400, drop="empty_classification")
    health = _health(progress, now_s=90_000)
    assert (health["failed_sounds_since_one_got_through"], health["seconds_since_last_failed_sound"]) == (1, 90_000)
    _work(progress, 90_000, stage="rules")
    assert _health(progress, now_s=90_001)["seconds_since_last_failed_sound"] is None


def test_a_rejection_after_the_failing_stage_proves_that_it_works_again() -> None:
    progress = DetectionProgressTracker(STAGES)
    _work(progress, 0, stage="localization", drop="no_window")
    _work(progress, 10, drop="empty_classification")
    assert _health(progress, now_s=11)["failed_sounds_since_one_got_through"] == 0


def test_a_burst_of_failures_and_then_silence_is_not_a_stop() -> None:
    progress = DetectionProgressTracker(STAGES)
    for second in range(8):
        _work(progress, second, drop="backend_failure")
    assert _stop_reason(progress, 300) is None


def test_work_that_always_runs_into_the_timeout_is_reported_when_the_setting_says_so() -> None:
    progress = DetectionProgressTracker(STAGES)
    reported_at = None
    for second in range(30, 630, 30):
        _work(progress, second, drop="backend_failure", takes_s=30)
        if reported_at is None and _stop_reason(progress, second) == "processing_fails":
            reported_at = second
    assert reported_at is not None and 60 < reported_at <= 510


def test_it_tells_when_a_sound_was_last_examined_to_the_end() -> None:
    progress = DetectionProgressTracker(STAGES)
    _work(progress, 0, stage="localization")
    _work(progress, 0, drop="backend_failure")
    progress.detection_emitted(now_ns=_at(1))
    assert _health(progress, now_s=5)["seconds_since_last_examined_sound"] is None, "a scan is not this pipeline"
    _work(progress, 10, drop="empty_classification")
    assert _health(progress, now_s=15)["seconds_since_last_examined_sound"] == 5
    _work(progress, 20, stage="rules")
    assert _health(progress, now_s=21)["seconds_since_last_examined_sound"] == 1


@pytest.mark.parametrize("stuck_stage", STAGES)
def test_a_stuck_stage_is_a_stop_although_the_others_go_on(stuck_stage: str) -> None:
    progress = DetectionProgressTracker(STAGES)
    progress.item_started(stage_name=stuck_stage, item_id="stuck", now_ns=_at(0))
    for second in range(1, 70, 2):
        for stage in STAGES:
            if stage != stuck_stage:
                _work(progress, second, stage=stage)
    assert _stop_reason(progress, 59) is None
    progress.detection_emitted(now_ns=_at(60))
    health = _health(progress, now_s=61)
    assert (health["detection_stop_reason"], health["seconds_since_stop_began"]) == ("triggers_not_processed", 61)
    progress.item_finished(stage_name=stuck_stage, item_id="stuck", now_ns=_at(62))
    assert _stop_reason(progress, 63) is None


def test_one_stuck_worker_of_two_is_not_a_stop() -> None:
    progress = DetectionProgressTracker(STAGES)
    two_workers = dict.fromkeys(STAGES, 2)
    progress.item_started(stage_name="rules", item_id="stuck", now_ns=_at(0))
    progress.item_started(stage_name="rules", item_id="new", now_ns=_at(3600))
    assert _stop_reason(progress, 3601, workers=two_workers) is None
    assert _stop_reason(progress, 3661, workers=two_workers) == "triggers_not_processed"


def test_a_stage_without_workers_is_a_stop_even_in_silence() -> None:
    progress = DetectionProgressTracker(STAGES)
    assert _stop_reason(progress, 0, workers={**ONE_WORKER_EACH, "rules": 0}) == "workers_not_running"
    assert _stop_reason(progress, 0, workers={}) is None, "not started"


def test_drops_by_others_than_the_workers_leave_nothing_behind() -> None:
    progress = DetectionProgressTracker(STAGES)
    progress.note_drop(stage_name="classification", reason="backend_failure", item_id="elsewhere")
    assert progress._stages["classification"].noted_outcome_by_item_id == {}


def test_the_limits_come_from_the_settings_and_are_validated() -> None:
    assert detection_progress_limits_from_settings(Settings()) == DetectionProgressLimits()
    for spec in DETECTION_PROGRESS_SETTING_SPECS:
        assert getattr(Settings(), spec.key) == spec.default
        if spec.key == "detection_health_stall_seconds":
            continue  # 0 is its default: follow the stage timeout
        with pytest.raises(ValueError, match="detection_health_"):
            Settings(**{spec.key: spec.value_type(0)})
    for wrong in (
        {"detection_health_failure_run_items": 4},
        {"detection_health_failure_run_items": 31},
        {"detection_health_stall_seconds": -1.0},
        {"detection_health_stall_seconds": math.nan},
    ):
        with pytest.raises(ValueError, match="detection_health_"):
            Settings(**wrong)
        assert detection_progress_patch_errors(wrong, Settings()), wrong
    assert detection_progress_patch_errors({"trigger_rms": 0.1}, Settings()) == []


@pytest.mark.parametrize(
    ("stage_timeout_s", "stall_s", "effective_s", "warns"),
    [
        (30.0, None, 60.0, False),
        (0.1, None, 60.0, False),
        (90.0, None, 180.0, False),
        (90.0, 90.0, 90.0, False),
        (30.0, 45.0, 45.0, False),
        (90.0, 60.0, 90.0, True),
    ],
)
def test_no_stage_timeout_stops_the_server_from_starting(caplog, stage_timeout_s, stall_s, effective_s, warns) -> None:
    given = {} if stall_s is None else {"detection_health_stall_seconds": stall_s}
    settings = Settings(classifier_stage_timeout_seconds=stage_timeout_s, **given)
    with caplog.at_level("WARNING"):
        assert detection_progress_limits_from_settings(settings).stall_seconds == effective_s
    assert ("detection_health_stall_seconds" in caplog.text) is warns


def test_only_a_change_that_makes_a_contradiction_is_refused() -> None:
    assert detection_progress_patch_errors({"detection_health_stall_seconds": 29.0}, Settings())
    assert detection_progress_patch_errors({"classifier_stage_timeout_seconds": 90.0}, Settings()) == []
    chosen = Settings(detection_health_stall_seconds=60.0)
    assert detection_progress_patch_errors({"classifier_stage_timeout_seconds": 61.0}, chosen)
    together = {"classifier_stage_timeout_seconds": 90.0, "detection_health_stall_seconds": 0.0}
    assert detection_progress_patch_errors(together, chosen) == []
    already_wrong = Settings(classifier_stage_timeout_seconds=90.0, detection_health_stall_seconds=60.0)
    assert detection_progress_patch_errors({"detection_health_quiet_seconds": 30.0}, already_wrong) == []


# --- The workers -------------------------------------------------------------

_NUMBERS = itertools.count()
STALL_SECONDS = 0.4


def _candidate(audio_age_seconds: float = 0.0) -> EventCandidate:
    return EventCandidate(
        id=f"evt-{next(_NUMBERS)}", source_node_id="ghost", sample_rate_hz=16_000,
        event_time_ns=time.time_ns() - int(audio_age_seconds * SECOND_NS), enqueued_ns=time.time_ns(),
        source_type="raw_sensor", time_quality=TimeQuality.GPS_LOCKED, source_observation_ids=[],
    )


def _localized(candidate: EventCandidate) -> LocalizedCandidate:
    return LocalizedCandidate(
        candidate=candidate, localization_branch=None, selected_sensor_ids=[], selected_windows={},
        selected_positions={}, classification_selected_windows={}, omni_reference_sensor="s",
        omni_reference_signal=np.zeros(1), omni_position_m=(0.0, 0.0, 0.0),
        omni_classification_reference_signal=np.zeros(1), localization_audio_quality={},
        classification_audio_quality={}, classification_audio_quality_source="x", environment={},
    )


@pytest.fixture
async def fusion(tmp_path: Path, monkeypatch):
    """Every sound is located and then classified as nothing, unless a test replaces a step."""
    node, storage = _make_minimal_fusion(tmp_path)
    await storage.initialize()

    async def nothing(*_args, **_kwargs):
        return None

    async def localize(candidate):
        return _localized(candidate)

    async def classify(_product):
        return []

    monkeypatch.setattr(fusion_module, "register_python_ingest_call", nothing)
    monkeypatch.setattr(node._localization_seam_collaborators.position_observation_sink, "observe_localized_solve", nothing)
    monkeypatch.setattr(node, "_position_observations", lambda: None)
    monkeypatch.setattr(node, "_classification_priority_enabled", False)
    monkeypatch.setattr(node, "_record_chunk_dispatch_outcome", lambda **_about: None)
    monkeypatch.setattr(node, "_localize_candidate", localize)
    monkeypatch.setattr(node, "_classify_and_assemble", classify)
    node._detection_progress = DetectionProgressTracker(
        STAGES, DetectionProgressLimits(quiet_seconds=STALL_SECONDS, stall_seconds=STALL_SECONDS)
    )
    await node.start()
    yield node
    for worker in (*node._localization_workers, *node._classification_workers, *node._rules_workers):
        worker.cancel()
    await node.stop()
    await storage.close()


async def _hang(*_args, **_kwargs) -> None:
    await asyncio.Event().wait()


async def _trigger(node, audio_age_seconds: float = 0.0) -> None:
    assert await node._enqueue_stage(node._localization_queue, _candidate(audio_age_seconds))
    node._metrics.last_trigger_enqueue_ns = time.time_ns()


async def _health_after_triggers(node, count: int = 12) -> dict:
    for _ in range(count):
        await _trigger(node)
        await asyncio.sleep(STALL_SECONDS / 6)
    return (await node.status())["health"]


@pytest.mark.asyncio
async def test_workers_that_reject_everything_are_healthy(fusion) -> None:
    health = await _health_after_triggers(fusion)
    assert (health["detection_stop_reason"], health["sounds_heard_none_recognised"]) == (None, True)


@pytest.mark.asyncio
async def test_rules_that_hang_are_a_stop_while_triggers_go_on(fusion, monkeypatch) -> None:
    monkeypatch.setattr(fusion, "_process_rules_and_delivery", _hang)
    fusion._record_stage_enqueue(stage_name="rules", item_id="det-1", event_time_ns=time.time_ns())
    fusion._rules_queue.put_nowait(SimpleNamespace(pipeline_item_id="det-1"))
    health = await _health_after_triggers(fusion)
    assert (health["detection_stop_reason"], health["sounds_heard_none_recognised"]) == ("triggers_not_processed", False)


@pytest.mark.asyncio
async def test_classification_that_hangs_after_its_timed_call_is_a_stop(fusion, monkeypatch) -> None:
    monkeypatch.setattr(fusion_module, "resolve_classification_without_detections", _hang)
    health = await _health_after_triggers(fusion)
    assert (health["detection_stop_reason"], health["sounds_heard_none_recognised"]) == ("triggers_not_processed", False)


@pytest.mark.asyncio
async def test_classification_that_fails_four_times_of_five_is_reported(fusion, monkeypatch) -> None:
    calls = itertools.count()

    async def mostly_fail(_product):
        if next(calls) % 5 != 4:
            raise RuntimeError("model gone")
        return []

    monkeypatch.setattr(fusion, "_classify_and_assemble", mostly_fail)
    assert (await _health_after_triggers(fusion, count=50))["detection_stop_reason"] == "processing_mostly_fails"


@pytest.mark.asyncio
async def test_a_set_wall_clock_is_no_stall(fusion, monkeypatch) -> None:
    async def slow(_product):
        await asyncio.sleep(STALL_SECONDS / 2)
        return []

    monkeypatch.setattr(fusion, "_classify_and_assemble", slow)
    await _trigger(fusion)
    await asyncio.sleep(STALL_SECONDS / 8)
    real_time_ns = time.time_ns
    monkeypatch.setattr(time, "time_ns", lambda: real_time_ns() + 3600 * SECOND_NS)
    assert (await fusion.status())["health"]["active_drought"] is False


@pytest.mark.asyncio
async def test_no_sound_yet_is_not_claimed_where_the_sidecar_examines_them(fusion) -> None:
    async def has_examined():
        return (await fusion.status())["health"]["has_examined_a_sound"]

    assert await has_examined() is False
    fusion.settings.ingest_backend = "rust"
    assert await has_examined() is None
    fusion.settings.ingest_backend = "python"
    assert (await _health_after_triggers(fusion, count=2))["has_examined_a_sound"] is True


@pytest.mark.asyncio
async def test_one_trigger_with_old_audio_is_not_a_stop_while_it_is_worked_on(fusion, monkeypatch) -> None:
    async def slow(_candidate):
        await asyncio.sleep(STALL_SECONDS / 2)

    monkeypatch.setattr(fusion, "_localize_candidate", slow)
    await asyncio.sleep(STALL_SECONDS)
    await _trigger(fusion, audio_age_seconds=10 * STALL_SECONDS)
    await asyncio.sleep(STALL_SECONDS / 4)
    assert (await fusion.status())["health"]["active_drought"] is False


@pytest.mark.asyncio
async def test_a_stage_whose_workers_died_is_a_stop(fusion) -> None:
    for worker in fusion._classification_workers:
        worker.cancel()
    await asyncio.sleep(0.01)
    assert (await fusion.status())["health"]["detection_stop_reason"] == "workers_not_running"
