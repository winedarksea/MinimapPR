"""Live trajectory recorder (M8): applied solves + track activity -> storage, off the drain.

``record_applied_solve`` / ``record_track_activity`` run inside the
position-observation drain and the classified-solve resolver, so they only
append to memory (O(1) for points) and never await. A background task flushes
every ``flush_interval_seconds``: one batched ``insert_source_trajectory_points``
and one ``upsert_track_activity_intervals``.

A blocked or failing DB never reaches the drain: the point buffer is a bounded
deque (``max_buffered_points``) that drops the oldest point when full, and a
batch whose write raises is dropped. Both are counted in ``stats()``. A batch
stuck in a write that never returns stays "in flight" (counted) while new
points keep buffering and dropping-oldest behind it.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from typing import TYPE_CHECKING, Any

from minimappr.core.source_trajectory import SourceTrajectoryPoint, source_trajectory_point_from_observation
from minimappr.core.source_trajectory_config import SourceTrajectoryConfig
from minimappr.core.track_activity_intervals import (
    TrackActivityIntervalAccumulator,
    track_activity_interval_config_from_seconds,
)

if TYPE_CHECKING:
    from minimappr.core.position_observation import PositionObservation

logger = logging.getLogger(__name__)

TRACK_TRAJECTORY_RECORDER_KIND = "track_trajectory"


class TrackTrajectoryRecorder:
    """``SourceTrajectoryRecorder`` writing to ``Storage`` (C2 tables)."""

    recorder_kind = TRACK_TRAJECTORY_RECORDER_KIND

    def __init__(self, *, config: SourceTrajectoryConfig, storage: Any, observation_span_seconds: float) -> None:
        self._config = config
        self._storage = storage
        self._points: deque[SourceTrajectoryPoint] = deque()
        self._activity = TrackActivityIntervalAccumulator(
            track_activity_interval_config_from_seconds(
                merge_gap_seconds=config.activity_merge_gap_seconds,
                observation_span_seconds=observation_span_seconds,
            )
        )
        self._flush_task: asyncio.Task | None = None
        # Serialises periodic and explicit flushes so a batch is written once, in order.
        self._write_lock: asyncio.Lock | None = None
        self._closed = False
        self._points_recorded = 0
        self._points_written = 0
        self._points_dropped_buffer_full = 0
        self._points_dropped_write_failed = 0
        self._points_dropped_on_close = 0
        self._points_in_flight = 0
        self._activity_observations = 0
        self._intervals_written = 0
        self._interval_write_failures = 0
        self._flush_count = 0

    # -- drain side (sync, never awaits) -----------------------------------------

    def record_applied_solve(self, *, observation: "PositionObservation", track_id: str) -> None:
        if self._closed:
            self._points_dropped_on_close += 1
            return
        if len(self._points) >= self._config.max_buffered_points:
            self._points.popleft()
            self._points_dropped_buffer_full += 1
        self._points.append(source_trajectory_point_from_observation(observation, track_id))
        self._points_recorded += 1
        self._activity.observe_applied_solve(
            track_id=track_id, time_ns=int(observation.event_time_ns), node_id=observation.reporting_node_id or None
        )
        self._ensure_flush_task()

    def record_track_activity(
        self, *, track_id: str, time_ns: int, label: str | None, label_category: str | None, node_id: str | None
    ) -> None:
        if self._closed:
            return
        self._activity_observations += 1
        if label is None:
            self._activity.observe_applied_solve(track_id=track_id, time_ns=int(time_ns), node_id=node_id)
        else:
            self._activity.observe_classification(
                track_id=track_id, time_ns=int(time_ns), label=label, label_category=label_category, node_id=node_id
            )
        self._ensure_flush_task()

    def _ensure_flush_task(self) -> None:
        if self._flush_task is not None and not self._flush_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No loop (sync caller): the next record on a loop, or ``flush()``, writes the buffer.
            return
        self._flush_task = loop.create_task(self._periodic_flush(), name="track-trajectory-recorder-flush")

    # -- writer side ----------------------------------------------------------------

    async def _periodic_flush(self) -> None:
        # Exits once nothing is pending (no idle wake-ups); the next record restarts it.
        while not self._closed:
            await asyncio.sleep(self._config.flush_interval_seconds)
            await self.flush()
            if not self._points and not self._activity.has_changed_intervals():
                return

    async def flush(self) -> None:
        if self._write_lock is None:
            self._write_lock = asyncio.Lock()
        async with self._write_lock:
            await self._write_buffered_points()
            await self._write_changed_intervals()
            self._flush_count += 1

    async def _write_buffered_points(self) -> None:
        if not self._points:
            return
        batch = list(self._points)
        self._points.clear()
        self._points_in_flight = len(batch)
        try:
            self._points_written += int(await self._storage.insert_source_trajectory_points(batch))
        except asyncio.CancelledError:
            self._points_dropped_on_close += len(batch)
            raise
        except Exception:  # noqa: BLE001 - a failed batch is dropped and counted; recording carries on
            self._points_dropped_write_failed += len(batch)
            logger.exception("Trajectory point batch write failed", extra={"point_count": len(batch)})
        finally:
            self._points_in_flight = 0

    async def _write_changed_intervals(self) -> None:
        intervals = self._activity.take_changed_intervals()
        if intervals:
            try:
                self._intervals_written += int(await self._storage.upsert_track_activity_intervals(intervals))
            except asyncio.CancelledError:
                self._activity.requeue_unwritten(intervals)
                raise
            except Exception:  # noqa: BLE001 - retried whole on the next flush
                self._activity.requeue_unwritten(intervals)
                self._interval_write_failures += 1
                logger.exception("Track activity interval write failed", extra={"interval_count": len(intervals)})
                return
        self._activity.evict_closed_written_intervals()

    def close(self) -> None:
        self._closed = True
        if self._flush_task is not None and not self._flush_task.done():
            self._flush_task.cancel()
        self._points_dropped_on_close += len(self._points)
        self._points.clear()

    def stats(self) -> dict[str, object]:
        return {
            "recorder_kind": self.recorder_kind,
            "points_recorded": self._points_recorded,
            "points_written": self._points_written,
            "points_buffered": len(self._points),
            "points_in_flight": self._points_in_flight,
            "points_dropped_buffer_full": self._points_dropped_buffer_full,
            "points_dropped_write_failed": self._points_dropped_write_failed,
            "points_dropped_on_close": self._points_dropped_on_close,
            "activity_observations": self._activity_observations,
            "activity_intervals_open": self._activity.open_interval_count(),
            "activity_intervals_opened": self._activity.intervals_opened,
            "activity_intervals_evicted_over_capacity": self._activity.intervals_evicted_over_capacity,
            "activity_intervals_written": self._intervals_written,
            "activity_interval_write_failures": self._interval_write_failures,
            "flush_count": self._flush_count,
        }
