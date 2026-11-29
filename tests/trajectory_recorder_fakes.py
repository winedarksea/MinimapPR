"""Shared fakes for the M8 trajectory recorder / activity / query tests."""

from __future__ import annotations

import asyncio

from minimappr.config import Settings
from minimappr.core.position_observation import PositionObservation
from minimappr.core.source_trajectory_config import source_trajectory_config_from_settings
from minimappr.core.track_trajectory_recorder import TrackTrajectoryRecorder

SECOND_NS = 1_000_000_000


def position_observation(**overrides) -> PositionObservation:
    values = dict(
        solve_id="solve-1",
        solve_origin="python_ingest",
        reporting_node_id="node-a",
        cluster_id=None,
        event_time_ns=1_000,
        window_center_time_ns=1_000,
        position_m=(3.0, 4.0, 1.5),
        position_covariance_m2=None,
        reporting_modality="localized",
        spatial_display_mode="localized",
        capability_tier="full_3d",
        contributing_sensor_count=4,
        attempt_kind=None,
        event_triggered=True,
        range_projection_mode="range_refined",
    )
    values.update(overrides)
    return PositionObservation(**values)


class RecordingFakeStorage:
    """Keeps every write in memory."""

    def __init__(self) -> None:
        self.points = []
        self.intervals = {}
        self.point_batches = 0

    async def insert_source_trajectory_points(self, points) -> int:
        self.point_batches += 1
        self.points.extend(points)
        return len(points)

    async def upsert_track_activity_intervals(self, intervals) -> int:
        for interval in intervals:
            self.intervals[interval.interval_id] = interval
        return len(intervals)


class BlockedForeverStorage(RecordingFakeStorage):
    """Every write awaits an event nobody sets (a wedged DB)."""

    def __init__(self) -> None:
        super().__init__()
        self.never_set = asyncio.Event()
        self.insert_calls = 0

    async def insert_source_trajectory_points(self, points) -> int:
        self.insert_calls += 1
        await self.never_set.wait()
        return len(points)

    async def upsert_track_activity_intervals(self, intervals) -> int:
        await self.never_set.wait()
        return len(intervals)


class FailingStorage(RecordingFakeStorage):
    def __init__(self) -> None:
        super().__init__()
        self.fail = True

    async def insert_source_trajectory_points(self, points) -> int:
        if self.fail:
            raise RuntimeError("disk I/O error")
        return await super().insert_source_trajectory_points(points)

    async def upsert_track_activity_intervals(self, intervals) -> int:
        if self.fail:
            raise RuntimeError("disk I/O error")
        return await super().upsert_track_activity_intervals(intervals)


def recorder(storage, **setting_overrides) -> TrackTrajectoryRecorder:
    settings = Settings(**setting_overrides)
    return TrackTrajectoryRecorder(
        config=source_trajectory_config_from_settings(settings),
        storage=storage,
        observation_span_seconds=settings.localization_window_seconds,
    )
