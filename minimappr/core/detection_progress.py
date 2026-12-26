"""Whether what triggers is worked through: "nothing recognised" is not "stopped".

A quiet site raises triggers from wind and insects that the pipeline examines and
rejects, for hours without one detection. That is healthy. Detection has stopped
only when the triggers are not examined: no workers, workers stuck, or failures.

Each stage is judged alone: a stage that still works must not hide one behind it
that does not. Written by the stage workers and read by ``FusionNode.status()``;
the audio ingest path does not touch it. Limits: core/detection_progress_settings.py.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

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
class DetectionProgressLimits:
    """Settings: ``detection_health_*``, described in core/detection_progress_settings.py."""

    quiet_seconds: float = 60.0
    stall_seconds: float = 60.0
    failure_window_seconds: float = 600.0
    failure_window_max_items: int = 20
    failure_min_items: int = 4
    failure_share: float = 0.6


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


@dataclass(frozen=True, slots=True)
class _FinishedItem:
    started_ns: int
    finished_ns: int
    has_failed: bool


@dataclass(slots=True)
class _StageProgress:
    started_ns_by_item_id: dict[str, int] = field(default_factory=dict)
    noted_outcome_by_item_id: dict[str, _Outcome] = field(default_factory=dict)
    recent_items: deque[_FinishedItem] = field(default_factory=deque)
    # Start of the oldest failure when most of the recent work began to fail.
    failing_since_ns: int | None = None


class DetectionProgressTracker:
    def __init__(self, stage_names: tuple[str, ...], limits: DetectionProgressLimits | None = None) -> None:
        self.limits = limits or DetectionProgressLimits()
        self._stages = {stage_name: _StageProgress() for stage_name in stage_names}
        self._last_rejected_ns = 0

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
        stage.recent_items.append(_FinishedItem(started_ns, now_ns, outcome is _Outcome.FAILED))
        self._forget_old_items(stage, now_ns)
        if not self._mostly_fails(stage):
            stage.failing_since_ns = None
        elif stage.failing_since_ns is None:
            stage.failing_since_ns = min(item.started_ns for item in stage.recent_items if item.has_failed)

    def _forget_old_items(self, stage: _StageProgress, now_ns: int) -> None:
        oldest_ns = now_ns - self.limits.failure_window_seconds * _NANOSECONDS_PER_SECOND
        recent = stage.recent_items
        while recent and (len(recent) > self.limits.failure_window_max_items or recent[0].finished_ns < oldest_ns):
            recent.popleft()

    def _mostly_fails(self, stage: _StageProgress) -> bool:
        item_count = len(stage.recent_items)
        failed_count = sum(item.has_failed for item in stage.recent_items)
        return item_count >= self.limits.failure_min_items and failed_count >= self.limits.failure_share * item_count

    def health(
        self,
        *,
        now_ns: int,
        last_trigger_ns: int,
        last_detection_ns: int,
        running_worker_count_by_stage: Mapping[str, int],
    ) -> dict[str, Any]:
        """``active_drought``: detection has stopped, for ``detection_stop_reason``.
        ``running_worker_count_by_stage``: empty while the pipeline is not started."""
        stop_reason = self._stop_reason(now_ns, running_worker_count_by_stage)
        has_only_rejected_triggers = (
            last_trigger_ns > last_detection_ns + self.limits.quiet_seconds * _NANOSECONDS_PER_SECOND
            and self._last_rejected_ns > last_detection_ns
        )
        return {
            "seconds_since_last_emission": _seconds_since(last_detection_ns, now_ns),
            "seconds_since_last_trigger": _seconds_since(last_trigger_ns, now_ns),
            "active_drought": stop_reason is not None,
            "detection_stop_reason": stop_reason.value if stop_reason is not None else None,
            "sounds_heard_none_recognised": stop_reason is None and has_only_rejected_triggers,
        }

    def _stop_reason(
        self, now_ns: int, running_worker_count_by_stage: Mapping[str, int]
    ) -> DetectionStopReason | None:
        if any(count == 0 for count in running_worker_count_by_stage.values()):
            return DetectionStopReason.WORKERS_NOT_RUNNING
        stall_ns = self.limits.stall_seconds * _NANOSECONDS_PER_SECOND
        for stage_name, worker_count in running_worker_count_by_stage.items():
            started_times_ns = self._stages[stage_name].started_ns_by_item_id.values()
            stuck_count = sum(now_ns - started_ns >= stall_ns for started_ns in started_times_ns)
            # A worker that is left goes on with the queue; a long queue is reported as lag.
            if stuck_count >= worker_count:
                return DetectionStopReason.TRIGGERS_NOT_PROCESSED
        reasons = {self._failure_reason(stage, now_ns, stall_ns) for stage in self._stages.values()}
        for reason in (DetectionStopReason.PROCESSING_FAILS, DetectionStopReason.PROCESSING_MOSTLY_FAILS):
            if reason in reasons:
                return reason
        return None

    def _failure_reason(self, stage: _StageProgress, now_ns: int, stall_ns: float) -> DetectionStopReason | None:
        self._forget_old_items(stage, now_ns)
        if stage.failing_since_ns is None or not self._mostly_fails(stage):
            return None
        # Up to the last outcome, not to now: after a short burst of failures and then
        # silence nothing is known to be wrong.
        if stage.recent_items[-1].finished_ns - stage.failing_since_ns < stall_ns:
            return None
        if all(item.has_failed for item in stage.recent_items):
            return DetectionStopReason.PROCESSING_FAILS
        return DetectionStopReason.PROCESSING_MOSTLY_FAILS


def _seconds_since(event_ns: int, now_ns: int) -> float | None:
    return (now_ns - event_ns) / _NANOSECONDS_PER_SECOND if event_ns else None
