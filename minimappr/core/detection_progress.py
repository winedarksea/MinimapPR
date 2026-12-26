"""Whether what triggers is worked through: "nothing recognised" is not "stopped".

A quiet site raises triggers from wind and insects that the pipeline examines and
rejects, for hours without one detection. That is healthy. Detection has stopped
only when the triggers are not examined: no workers, work that waits, or failures.

Written by the stage workers and read by ``FusionNode.status()``; the audio ingest
path does not touch it.
"""

from __future__ import annotations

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


@dataclass(frozen=True, slots=True)
class DetectionProgressLimits:
    # Without a detection for this long, the state says why.
    quiet_seconds: float = 60.0
    # Work that waits or fails for this long is a stop; shorter is a hiccup.
    stall_seconds: float = 60.0
    # Two failures far apart on a quiet site are not a stop.
    min_consecutive_failures: int = 3


class DetectionStopReason(str, Enum):
    WORKERS_NOT_RUNNING = "workers_not_running"
    TRIGGERS_NOT_PROCESSED = "triggers_not_processed"
    PROCESSING_FAILS = "processing_fails"


@dataclass(slots=True)
class _FailureRun:
    first_ns: int
    last_ns: int
    count: int = 1


@dataclass(slots=True)
class _StageProgress:
    failed_item_ids: set[str] = field(default_factory=set)
    skipped_item_ids: set[str] = field(default_factory=set)
    failure_run: _FailureRun | None = None


class DetectionProgressTracker:
    def __init__(self, stage_names: tuple[str, ...], limits: DetectionProgressLimits | None = None) -> None:
        self.limits = limits or DetectionProgressLimits()
        self._stages = {stage_name: _StageProgress() for stage_name in stage_names}
        self._last_finished_ns = 0

    def note_drop(self, *, stage_name: str, reason: str, item_id: str | None) -> None:
        if item_id is None:
            return
        if reason in _NOT_EXAMINED_DROP_REASONS.get(stage_name, ()):
            self.note_failure(stage_name=stage_name, item_id=item_id)
        elif reason in _SKIPPED_DROP_REASONS.get(stage_name, ()):
            self._stages[stage_name].skipped_item_ids.add(item_id)

    def note_failure(self, *, stage_name: str, item_id: str) -> None:
        """The outcome counts when the worker finishes the item."""
        self._stages[stage_name].failed_item_ids.add(item_id)

    def item_finished(self, *, stage_name: str, item_id: str, now_ns: int) -> None:
        stage = self._stages[stage_name]
        self._last_finished_ns = now_ns
        has_failed, was_skipped = item_id in stage.failed_item_ids, item_id in stage.skipped_item_ids
        stage.failed_item_ids.discard(item_id)
        stage.skipped_item_ids.discard(item_id)
        if has_failed:
            if stage.failure_run is None:
                stage.failure_run = _FailureRun(first_ns=now_ns, last_ns=now_ns)
            else:
                stage.failure_run.last_ns = now_ns
                stage.failure_run.count += 1
        elif not was_skipped:
            stage.failure_run = None

    def health(
        self,
        *,
        now_ns: int,
        last_trigger_ns: int,
        last_detection_ns: int,
        realtime_stages: Mapping[str, Mapping[str, Any]],
        has_stage_without_workers: bool,
    ) -> dict[str, Any]:
        """``active_drought``: detection has stopped, for ``detection_stop_reason``."""
        stop_reason = self._stop_reason(
            now_ns=now_ns,
            last_detection_ns=last_detection_ns,
            realtime_stages=realtime_stages,
            has_stage_without_workers=has_stage_without_workers,
        )
        has_only_unrecognised_triggers = (
            last_trigger_ns > last_detection_ns + self.limits.quiet_seconds * _NANOSECONDS_PER_SECOND
            and self._last_finished_ns > last_detection_ns
        )
        return {
            "seconds_since_last_emission": _seconds_since(last_detection_ns, now_ns),
            "seconds_since_last_trigger": _seconds_since(last_trigger_ns, now_ns),
            "active_drought": stop_reason is not None,
            "detection_stop_reason": stop_reason.value if stop_reason is not None else None,
            "sounds_heard_none_recognised": stop_reason is None and has_only_unrecognised_triggers,
        }

    def _stop_reason(
        self,
        *,
        now_ns: int,
        last_detection_ns: int,
        realtime_stages: Mapping[str, Mapping[str, Any]],
        has_stage_without_workers: bool,
    ) -> DetectionStopReason | None:
        if has_stage_without_workers:
            return DetectionStopReason.WORKERS_NOT_RUNNING
        quiet_ns = self.limits.quiet_seconds * _NANOSECONDS_PER_SECOND
        if last_detection_ns and now_ns - last_detection_ns < quiet_ns:
            return None
        stall_ns = self.limits.stall_seconds * _NANOSECONDS_PER_SECOND
        waits_seconds = [stage["seconds_behind_realtime"] for stage in realtime_stages.values()]
        longest_wait_seconds = max((wait for wait in waits_seconds if wait is not None), default=None)
        # A long queue that is being worked off is lag, which the status reports as such.
        if (
            longest_wait_seconds is not None
            and longest_wait_seconds >= self.limits.stall_seconds
            and now_ns - self._last_finished_ns >= stall_ns
        ):
            return DetectionStopReason.TRIGGERS_NOT_PROCESSED
        for stage in self._stages.values():
            run = stage.failure_run
            if (
                run is not None
                and run.count >= self.limits.min_consecutive_failures
                and run.last_ns - run.first_ns >= stall_ns
            ):
                return DetectionStopReason.PROCESSING_FAILS
        return None


def _seconds_since(event_ns: int, now_ns: int) -> float | None:
    return (now_ns - event_ns) / _NANOSECONDS_PER_SECOND if event_ns else None
