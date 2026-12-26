"""Rejected triggers are not a stop of detection; triggers that are not examined are."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from minimappr.core.detection_progress import DetectionProgressLimits, DetectionProgressTracker
from minimappr.core.fusion_node import EventCandidate
from minimappr.core.pipeline_realtime import PipelineRealtimeTracker
from minimappr.models import TimeQuality
from tests.test_fusion_node import _make_minimal_fusion

SECOND_NS = 1_000_000_000
STAGES = ("localization", "classification", "rules")
START_NS = 1_800_000_000 * SECOND_NS


def _health(progress: DetectionProgressTracker, *, now_s: float, trigger_s: float, detection_s: float | None = None,
            waiting_since_s: float | None = None, has_stage_without_workers: bool = False) -> dict:
    realtime = PipelineRealtimeTracker(STAGES)
    if waiting_since_s is not None:
        realtime.mark_enqueued(stage_name="classification", item_id="w", event_time_ns=_at(waiting_since_s))
    return progress.health(
        now_ns=_at(now_s),
        last_trigger_ns=_at(trigger_s),
        last_detection_ns=0 if detection_s is None else _at(detection_s),
        realtime_stages=realtime.snapshot(now_ns=_at(now_s))["stages"],
        has_stage_without_workers=has_stage_without_workers,
    )


def _at(seconds: float) -> int:
    return START_NS + int(seconds * SECOND_NS)


def _finish(progress: DetectionProgressTracker, second: float, *, stage: str = "classification",
            drop: str | None = None) -> None:
    item_id = f"evt-{second}"
    if drop is not None:
        progress.note_drop(stage_name=stage, reason=drop, item_id=item_id)
    progress.item_finished(stage_name=stage, item_id=item_id, now_ns=_at(second))


def test_a_night_of_rejected_triggers_is_not_a_stop() -> None:
    progress = DetectionProgressTracker(STAGES)
    for second in range(0, 3600, 20):
        _finish(progress, second, drop="empty_classification")
        _finish(progress, second, stage="localization", drop="low_energy")
    health = _health(progress, now_s=3600, trigger_s=3599)
    assert health["active_drought"] is False
    assert health["detection_stop_reason"] is None
    assert health["sounds_heard_none_recognised"] is True


@pytest.mark.parametrize(
    ("stage", "drop"),
    [("localization", "buffer_lag_timeout"), ("localization", "no_window"), ("classification", "backend_failure")],
)
def test_triggers_that_are_never_examined_are_a_stop_until_one_is(stage: str, drop: str) -> None:
    progress = DetectionProgressTracker(STAGES)
    for second in (0, 30, 50):
        _finish(progress, second, stage=stage, drop=drop)
    assert _health(progress, now_s=51, trigger_s=50)["active_drought"] is False, "a hiccup"
    _finish(progress, 61, stage=stage, drop=drop)
    stopped = _health(progress, now_s=62, trigger_s=61)
    assert (stopped["active_drought"], stopped["detection_stop_reason"]) == (True, "processing_fails")
    assert stopped["sounds_heard_none_recognised"] is False
    _finish(progress, 63, stage=stage)
    assert _health(progress, now_s=64, trigger_s=63)["active_drought"] is False


def test_a_failing_classifier_is_not_hidden_by_working_localization_or_skipped_chunks() -> None:
    progress = DetectionProgressTracker(STAGES)
    for second in range(0, 100, 10):
        _finish(progress, second, stage="localization")
        _finish(progress, second, drop="backend_failure")
        _finish(progress, second + 1, drop="chunk_suppressed")
    assert _health(progress, now_s=100, trigger_s=99)["detection_stop_reason"] == "processing_fails"


def test_two_failures_far_apart_and_a_recent_detection_are_not_a_stop() -> None:
    progress = DetectionProgressTracker(STAGES)
    for second in (0, 600):
        _finish(progress, second, drop="backend_failure")
    assert _health(progress, now_s=601, trigger_s=600)["active_drought"] is False
    _finish(progress, 620, drop="backend_failure")
    assert _health(progress, now_s=621, trigger_s=620, detection_s=600)["active_drought"] is False
    assert _health(progress, now_s=621, trigger_s=620, detection_s=500)["active_drought"] is True


def test_waiting_work_is_a_stop_only_when_nothing_is_finished() -> None:
    progress = DetectionProgressTracker(STAGES)
    _finish(progress, 100)
    assert _health(progress, now_s=130, trigger_s=129, waiting_since_s=20)["active_drought"] is False, "only lag"
    stopped = _health(progress, now_s=170, trigger_s=129, waiting_since_s=20)
    assert stopped["detection_stop_reason"] == "triggers_not_processed"


def test_a_new_trigger_after_a_quiet_hour_is_no_stop_while_it_is_worked_on() -> None:
    progress = DetectionProgressTracker(STAGES)
    _finish(progress, 0)
    health = _health(progress, now_s=3601, trigger_s=3600, detection_s=0, waiting_since_s=3600)
    assert health["active_drought"] is False


def test_a_stage_without_workers_is_a_stop_even_in_silence() -> None:
    health = _health(DetectionProgressTracker(STAGES), now_s=0, trigger_s=0, detection_s=0, has_stage_without_workers=True)
    assert health["detection_stop_reason"] == "workers_not_running"


def _candidate(number: int) -> EventCandidate:
    return EventCandidate(
        id=f"evt-{number}", source_node_id="ghost", event_time_ns=time.time_ns(), sample_rate_hz=16_000,
        source_type="raw_sensor", time_quality=TimeQuality.GPS_LOCKED, source_observation_ids=[],
    )


async def _work_off(fusion, count: int) -> None:
    for number in range(count):
        assert await fusion._enqueue_stage(fusion._localization_queue, _candidate(number))
        fusion._metrics.last_trigger_enqueue_ns = time.time_ns()
        await fusion._localization_queue.join()


@pytest.mark.asyncio
async def test_the_workers_tell_rejected_from_failed(tmp_path: Path, monkeypatch) -> None:
    fusion, storage = _make_minimal_fusion(tmp_path)
    await storage.initialize()
    await fusion.start()
    try:
        async def reject(candidate):
            fusion._record_silent_drop(stage="localization", reason="low_energy", candidate_id=candidate.id)

        monkeypatch.setattr(fusion, "_localize_candidate", reject)
        await _work_off(fusion, 3)
        health = (await fusion.status())["health"]
        assert health["active_drought"] is False
        assert health["sounds_heard_none_recognised"] is True

        async def fail(candidate):
            raise RuntimeError("solver gone")

        monkeypatch.setattr(fusion, "_localize_candidate", fail)
        fusion._detection_progress.limits = DetectionProgressLimits(stall_seconds=0.0)
        await _work_off(fusion, 3)
        assert (await fusion.status())["health"]["detection_stop_reason"] == "processing_fails"

        fusion._classification_workers[0].cancel()
        await asyncio.sleep(0)
        assert (await fusion.status())["health"]["detection_stop_reason"] == "workers_not_running"
    finally:
        await fusion.stop()
        await storage.close()
