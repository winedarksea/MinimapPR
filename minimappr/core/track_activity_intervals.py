"""Per-track activity intervals built from applied solves and classifications (M8).

An observation (an applied solve or a classified detection on a track) says
the track was audible for one localization window starting at its packet event
time. Observations of one track closer than ``merge_gap_ns`` extend one open
interval; the interval id is stable, so the recorder re-upserts the same row
with a later end (``upsert_track_activity_intervals`` keeps min start / max end).

Label rule (the C2 key is "one track and label"):
- a classification with label L extends the track's open L interval when it is
  within the gap; otherwise it adopts an open *unlabelled* interval within the
  gap (the solve that preceded its own classification); otherwise it opens a
  new L interval;
- an applied solve carries no label: it extends the track's most recent open
  interval within the gap, whatever its label, else opens a new interval with
  the track's last known label (None before the first classification).

Memory is bounded: an interval whose end is more than the gap behind the
newest observation time seen can no longer be extended, so it is evicted once
its last change has been written; past ``max_open_intervals``
the oldest open interval is evicted outright (counted).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from minimappr.core.source_trajectory import SourceTrajectoryRecorder, TrackActivityInterval
from minimappr.core.tracking_position_observation_methods import classification_is_abstention

NANOSECONDS_PER_SECOND = 1_000_000_000
# Open intervals kept in memory before the oldest is evicted (each is ~200 B;
# far above the live track count, so it only bounds runaway track churn).
DEFAULT_MAX_OPEN_ACTIVITY_INTERVALS = 4096


@dataclass(frozen=True, slots=True)
class TrackActivityIntervalConfig:
    # Observations of one track closer than this extend one interval
    # (``track_activity_merge_gap_seconds``).
    merge_gap_ns: int
    # Audio span one observation stands for (``localization_window_seconds``):
    # an interval ends one span after its last observation, so a lone solve is
    # not a zero-length interval.
    observation_span_ns: int
    max_open_intervals: int = DEFAULT_MAX_OPEN_ACTIVITY_INTERVALS

    def __post_init__(self) -> None:
        if self.merge_gap_ns < 0 or self.observation_span_ns < 0 or self.max_open_intervals < 1:
            raise ValueError("TrackActivityIntervalConfig: gap/span must be >= 0 and max_open_intervals >= 1")


def track_activity_interval_config_from_seconds(
    *, merge_gap_seconds: float, observation_span_seconds: float
) -> TrackActivityIntervalConfig:
    return TrackActivityIntervalConfig(
        merge_gap_ns=int(round(merge_gap_seconds * NANOSECONDS_PER_SECOND)),
        observation_span_ns=int(round(observation_span_seconds * NANOSECONDS_PER_SECOND)),
    )


@dataclass(slots=True, eq=False)
class _OpenActivityInterval:
    interval_id: str
    track_id: str
    start_ns: int
    end_ns: int
    label: str | None
    label_category: str | None
    node_id: str | None
    # Changed since the last ``take_changed_intervals``.
    changed: bool = True

    def frozen(self) -> TrackActivityInterval:
        return TrackActivityInterval(
            interval_id=self.interval_id,
            track_id=self.track_id,
            start_ns=self.start_ns,
            end_ns=self.end_ns,
            label=self.label,
            label_category=self.label_category,
            node_id=self.node_id,
        )


class TrackActivityIntervalAccumulator:
    """Synchronous, O(open intervals of one track) per observation; never touches storage."""

    def __init__(self, config: TrackActivityIntervalConfig) -> None:
        self._config = config
        self._open_by_track: dict[str, list[_OpenActivityInterval]] = {}
        self._last_label_by_track: dict[str, tuple[str, str | None]] = {}
        self._open_count = 0
        self._newest_observation_ns: int | None = None
        self.intervals_opened = 0
        self.intervals_evicted_over_capacity = 0

    # -- observations -------------------------------------------------------------

    def observe_applied_solve(self, *, track_id: str, time_ns: int, node_id: str | None) -> None:
        candidates = self._intervals_within_gap(track_id, time_ns)
        if candidates:
            self._extend(max(candidates, key=lambda interval: interval.end_ns), time_ns)
            return
        label, label_category = self._last_label_by_track.get(track_id, (None, None))
        self._open(track_id=track_id, time_ns=time_ns, label=label, label_category=label_category, node_id=node_id)

    def observe_classification(
        self, *, track_id: str, time_ns: int, label: str, label_category: str | None, node_id: str | None
    ) -> None:
        self._last_label_by_track[track_id] = (label, label_category)
        candidates = self._intervals_within_gap(track_id, time_ns)
        same_label = [interval for interval in candidates if interval.label == label]
        if same_label:
            self._extend(max(same_label, key=lambda interval: interval.end_ns), time_ns)
            return
        unlabelled = [interval for interval in candidates if interval.label is None]
        if unlabelled:
            adopted = max(unlabelled, key=lambda interval: interval.end_ns)
            adopted.label, adopted.label_category = label, label_category
            self._extend(adopted, time_ns)
            return
        self._open(track_id=track_id, time_ns=time_ns, label=label, label_category=label_category, node_id=node_id)

    # -- write hand-off -------------------------------------------------------------

    def take_changed_intervals(self) -> list[TrackActivityInterval]:
        """Snapshot every interval changed since the last call (to be written)."""
        changed: list[TrackActivityInterval] = []
        for intervals in self._open_by_track.values():
            for interval in intervals:
                if interval.changed:
                    changed.append(interval.frozen())
                    interval.changed = False
        return changed

    def requeue_unwritten(self, intervals: list[TrackActivityInterval]) -> None:
        """Their write failed: the next take hands them out again (if still in memory)."""
        unwritten_ids = {interval.interval_id for interval in intervals}
        for open_intervals in self._open_by_track.values():
            for interval in open_intervals:
                if interval.interval_id in unwritten_ids:
                    interval.changed = True

    def has_changed_intervals(self) -> bool:
        return any(interval.changed for intervals in self._open_by_track.values() for interval in intervals)

    def open_interval_count(self) -> int:
        return self._open_count

    # -- internals ----------------------------------------------------------------

    def _intervals_within_gap(self, track_id: str, time_ns: int) -> list[_OpenActivityInterval]:
        gap = self._config.merge_gap_ns
        return [
            interval
            for interval in self._open_by_track.get(track_id, ())
            if interval.start_ns - gap <= time_ns <= interval.end_ns + gap
        ]

    def _note_time(self, time_ns: int) -> None:
        if self._newest_observation_ns is None or time_ns > self._newest_observation_ns:
            self._newest_observation_ns = time_ns

    def _extend(self, interval: _OpenActivityInterval, time_ns: int) -> None:
        self._note_time(time_ns)
        interval.start_ns = min(interval.start_ns, time_ns)
        interval.end_ns = max(interval.end_ns, time_ns + self._config.observation_span_ns)
        interval.changed = True

    def _open(
        self, *, track_id: str, time_ns: int, label: str | None, label_category: str | None, node_id: str | None
    ) -> None:
        self._note_time(time_ns)
        interval = _OpenActivityInterval(
            interval_id=f"act-{uuid.uuid4().hex}",
            track_id=track_id,
            start_ns=time_ns,
            end_ns=time_ns + self._config.observation_span_ns,
            label=label,
            label_category=label_category,
            node_id=node_id,
        )
        self._open_by_track.setdefault(track_id, []).append(interval)
        self._open_count += 1
        self.intervals_opened += 1
        while self._open_count > self._config.max_open_intervals:
            self._evict_oldest_open_interval()

    def _remove(self, interval: _OpenActivityInterval) -> None:
        intervals = self._open_by_track[interval.track_id]
        intervals.remove(interval)
        self._open_count -= 1
        if not intervals:
            del self._open_by_track[interval.track_id]
            self._last_label_by_track.pop(interval.track_id, None)

    def _evict_oldest_open_interval(self) -> None:
        oldest = min(
            (interval for intervals in self._open_by_track.values() for interval in intervals),
            key=lambda interval: interval.end_ns,
        )
        self._remove(oldest)
        self.intervals_evicted_over_capacity += 1

    def evict_closed_written_intervals(self) -> None:
        """Drop intervals no observation can extend any more and whose last change was written."""
        if self._newest_observation_ns is None:
            return
        closed_before_ns = self._newest_observation_ns - self._config.merge_gap_ns
        closed = [
            interval
            for intervals in self._open_by_track.values()
            for interval in intervals
            if not interval.changed and interval.end_ns < closed_before_ns
        ]
        for interval in closed:
            self._remove(interval)


def record_classified_track_activity(
    recorder: SourceTrajectoryRecorder, track: Any, classified_update_kwargs: dict[str, Any]
) -> None:
    """A classification resolved onto ``track``: one labelled activity observation.

    Abstentions name no source, so they add no labelled activity (their solve,
    if applied, already counted as unlabelled activity)."""
    if track is None or classification_is_abstention(classified_update_kwargs):
        return
    recorder.record_track_activity(
        track_id=track.id,
        time_ns=int(classified_update_kwargs["timestamp_ns"]),
        label=str(classified_update_kwargs["label"]),
        label_category=classified_update_kwargs.get("label_category"),
        node_id=classified_update_kwargs.get("source_node_id"),
    )
