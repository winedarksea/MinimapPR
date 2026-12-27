"""Whether what triggers is worked through: "nothing recognised" is not "stopped".

A quiet site raises triggers from wind and insects that the pipeline examines and
rejects, for hours without one detection. That is healthy. Detection has stopped
only when the triggers are not examined: no workers, workers stuck, or failures.

Each stage is judged alone: a stage that still works must not hide one behind it
that does not (core/stage_failure_watch.py). Written by the stage workers and read by ``FusionNode.status()``;
the audio ingest path does not touch it. Limits: core/detection_progress_settings.py.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from minimappr.core.stage_failure_watch import StageFailureLimits, StageFailureWatch

_NANOSECONDS_PER_SECOND = 1_000_000_000

# Drops for which the sound was never examined, so that they count as failures.
_NOT_EXAMINED_DROP_REASONS: dict[str, frozenset[str]] = {
    "localization": frozenset(
        {"no_sensors", "event_too_old", "buffer_lag_timeout", "no_window", "onset_span_uncovered"}
    ),
    "classification": frozenset({"backend_failure", "classification_unavailable"}),
}
# Skipped on purpose for an earlier item, whatever became of that one: no evidence either way.
_SKIPPED_DROP_REASONS: dict[str, frozenset[str]] = {
    "classification": frozenset({"chunk_suppressed", "report_window_saturated"}),
}
# Examined to the end, and nothing was found worth reporting.
_REJECTED_DROP_REASONS: dict[str, frozenset[str]] = {
    "localization": frozenset({"low_energy"}),
    "classification": frozenset({"empty_classification"}),
    "rules": frozenset({"below_display_threshold", "unknown_zero_confidence"}),
}


@dataclass(frozen=True, slots=True)
class DetectionProgressLimits(StageFailureLimits):
    """Settings: ``detection_health_*``, described in core/detection_progress_settings.py."""

    quiet_seconds: float = 60.0


class DetectionStopReason(str, Enum):
    WORKERS_NOT_RUNNING = "workers_not_running"
    TRIGGERS_NOT_PROCESSED = "triggers_not_processed"
    PROCESSING_FAILS = "processing_fails"
    # Some sounds still get through.
    PROCESSING_MOSTLY_FAILS = "processing_mostly_fails"


class _Outcome(Enum):
    FAILED = "failed"
    SKIPPED = "skipped"
    REJECTED = "rejected"


@dataclass(slots=True)
class _StageProgress:
    failures: StageFailureWatch
    started_ns_by_item_id: dict[str, int] = field(default_factory=dict)
    noted_outcome_by_item_id: dict[str, _Outcome] = field(default_factory=dict)
    # Since a sound last went through this stage and to a result, here or in a later stage.
    failed_since_one_got_through: int = 0
    last_failed_ns: int | None = None
    last_got_through_ns: int | None = None


@dataclass(frozen=True, slots=True)
class _Stop:
    reason: DetectionStopReason
    # None: not known.
    began_ns: int | None = None


class DetectionProgressTracker:
    """All times are of one monotonic clock: a set wall clock must not look like a stall."""

    def __init__(self, stage_names: tuple[str, ...], limits: DetectionProgressLimits | None = None) -> None:
        self.limits = limits or DetectionProgressLimits()
        self._stages = {stage_name: _StageProgress(StageFailureWatch(self.limits)) for stage_name in stage_names}
        self._last_stage_name = stage_names[-1]
        self._last_rejected_ns: int | None = None
        self._last_detection_ns: int | None = None
        # The last sound that went through to a result, a detection or not.
        self._last_examined_ns: int | None = None

    def detection_emitted(self, *, now_ns: int) -> None:
        """Also for detections that did not pass the stage workers."""
        self._last_detection_ns = now_ns

    def item_started(self, *, stage_name: str, item_id: str, now_ns: int) -> None:
        self._stages[stage_name].started_ns_by_item_id[item_id] = now_ns

    def note_drop(self, *, stage_name: str, reason: str, item_id: str | None) -> None:
        if reason in _NOT_EXAMINED_DROP_REASONS.get(stage_name, ()):
            self._note_outcome(stage_name, item_id, _Outcome.FAILED)
        elif reason in _SKIPPED_DROP_REASONS.get(stage_name, ()):
            self._note_outcome(stage_name, item_id, _Outcome.SKIPPED)
        elif reason in _REJECTED_DROP_REASONS.get(stage_name, ()):
            self._note_outcome(stage_name, item_id, _Outcome.REJECTED)

    def note_failure(self, *, stage_name: str, item_id: str) -> None:
        self._note_outcome(stage_name, item_id, _Outcome.FAILED)

    def _note_outcome(self, stage_name: str, item_id: str | None, outcome: _Outcome) -> None:
        """Counts when the worker finishes the item. Others than the workers drop items
        too; those are never finished here, so they are not kept."""
        stage = self._stages[stage_name]
        if item_id is None or item_id not in stage.started_ns_by_item_id:
            return
        if stage.noted_outcome_by_item_id.get(item_id) is not _Outcome.FAILED:
            stage.noted_outcome_by_item_id[item_id] = outcome

    def item_finished(self, *, stage_name: str, item_id: str, now_ns: int) -> None:
        stage = self._stages[stage_name]
        started_ns = stage.started_ns_by_item_id.pop(item_id, now_ns)
        outcome = stage.noted_outcome_by_item_id.pop(item_id, None)
        if outcome is _Outcome.REJECTED:
            self._last_rejected_ns = now_ns
        if outcome is _Outcome.SKIPPED:
            return
        if outcome is _Outcome.REJECTED or (outcome is None and stage_name == self._last_stage_name):
            self._sound_got_through(stage_name, now_ns)
        elif outcome is _Outcome.FAILED:
            # A sound that failed goes to no later stage, so none is counted twice.
            stage.failed_since_one_got_through += 1
            stage.last_failed_ns = now_ns
        stage.failures.item_finished(
            started_ns=started_ns, finished_ns=now_ns, has_failed=outcome is _Outcome.FAILED
        )

    def _sound_got_through(self, last_stage_name: str, now_ns: int) -> None:
        """Says nothing about the stages behind: wind that is rejected early does not try the classifier."""
        self._last_examined_ns = now_ns
        for stage_name, stage in self._stages.items():
            stage.failed_since_one_got_through = 0
            stage.last_got_through_ns = now_ns
            if stage_name == last_stage_name:
                return

    def _failed_sounds(self, now_ns: int) -> dict[str, Any]:
        """A fact, not a judgement: too few failures for a stop may still be all there was for hours."""
        failed_stages = [stage for stage in self._stages.values() if stage.failed_since_one_got_through]
        return {
            "failed_sounds_since_one_got_through": sum(stage.failed_since_one_got_through for stage in failed_stages),
            # Of those that are counted: a stage that is seldom reached can keep an old failure for days.
            "seconds_since_last_failed_sound": _seconds_since(
                max((stage.last_failed_ns for stage in failed_stages), default=None), now_ns
            ),
            # Through the last stage that failed; None also when no sound ever did.
            "seconds_since_a_sound_got_through": _seconds_since(failed_stages[-1].last_got_through_ns, now_ns)
            if failed_stages
            else _seconds_since(self._last_examined_ns, now_ns),
        }

    def health(self, *, now_ns: int, running_worker_count_by_stage: Mapping[str, int]) -> dict[str, Any]:
        """``active_drought``: detection has stopped, for ``detection_stop_reason``.
        ``running_worker_count_by_stage``: empty while the pipeline is not started."""
        stop = self._stop(now_ns, running_worker_count_by_stage)
        return {
            "seconds_since_last_emission": _seconds_since(self._last_detection_ns, now_ns),
            "active_drought": stop is not None,
            "detection_stop_reason": stop.reason.value if stop is not None else None,
            "seconds_since_stop_began": _seconds_since(stop.began_ns, now_ns) if stop is not None else None,
            "seconds_since_last_examined_sound": _seconds_since(self._last_examined_ns, now_ns),
            **self._failed_sounds(now_ns),
            "sounds_heard_none_recognised": stop is None and self._only_rejects_sounds(),
        }

    def _only_rejects_sounds(self) -> bool:
        if self._last_rejected_ns is None or self._last_detection_ns is None:
            return self._last_rejected_ns is not None
        quiet_ns = self.limits.quiet_seconds * _NANOSECONDS_PER_SECOND
        return self._last_rejected_ns - self._last_detection_ns > quiet_ns

    def _stop(self, now_ns: int, running_worker_count_by_stage: Mapping[str, int]) -> _Stop | None:
        if any(count == 0 for count in running_worker_count_by_stage.values()):
            return _Stop(DetectionStopReason.WORKERS_NOT_RUNNING)
        stall_ns = self.limits.stall_seconds * _NANOSECONDS_PER_SECOND
        for stage_name, worker_count in running_worker_count_by_stage.items():
            started_times_ns = self._stages[stage_name].started_ns_by_item_id.values()
            stuck_since_ns = [started_ns for started_ns in started_times_ns if now_ns - started_ns >= stall_ns]
            # A worker that is left goes on with the queue; a long queue is reported as lag.
            if len(stuck_since_ns) >= worker_count:
                return _Stop(DetectionStopReason.TRIGGERS_NOT_PROCESSED, max(stuck_since_ns))
        failing = [stage.failures for stage in self._stages.values() if stage.failures.is_failing]
        for failures in failing:
            if failures.has_only_failures:
                return _Stop(DetectionStopReason.PROCESSING_FAILS, failures.fault_began_ns)
        if failing:
            return _Stop(DetectionStopReason.PROCESSING_MOSTLY_FAILS, failing[0].fault_began_ns)
        return None


def _seconds_since(event_ns: int | None, now_ns: int) -> float | None:
    return (now_ns - event_ns) / _NANOSECONDS_PER_SECOND if event_ns is not None else None
