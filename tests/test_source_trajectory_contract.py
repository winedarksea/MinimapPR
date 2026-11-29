"""C2 source trajectory contract: tables, storage methods, no-op recorder wiring."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from minimappr.config import Settings
from minimappr.core.position_observation import PositionObservation
from minimappr.core.position_observation_config import position_observation_config_from_settings
from minimappr.core.position_observation_pipeline import PositionObservationPipeline
from minimappr.core.source_trajectory import (
    NOOP_REASON_DISABLED,
    NOOP_REASON_NO_STORAGE,
    SourceTrajectoryPoint,
    TrackActivityInterval,
    build_source_trajectory_recorder,
    source_trajectory_point_from_observation,
)
from minimappr.recording_objects_retention import run_recording_objects_retention
from minimappr.storage.db import Storage


def _observation(**overrides) -> PositionObservation:
    values = dict(
        solve_id="solve-1",
        solve_origin="python_ingest",
        reporting_node_id="node-a",
        cluster_id=None,
        event_time_ns=1_000,
        window_center_time_ns=1_000,
        position_m=(3.0, 4.0, 1.5),
        position_covariance_m2=[[4.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 9.0]],
        reporting_modality="localized",
        spatial_display_mode="point",
        capability_tier="full_3d",
        contributing_sensor_count=4,
        attempt_kind=None,
        event_triggered=True,
    )
    values.update(overrides)
    return PositionObservation(**values)


def _point(track_id: str, time_ns: int) -> SourceTrajectoryPoint:
    return source_trajectory_point_from_observation(_observation(event_time_ns=time_ns), track_id)


def test_point_from_observation_summarises_covariance() -> None:
    point = source_trajectory_point_from_observation(_observation(), "trk-1")
    assert (point.x_m, point.y_m, point.z_m) == (3.0, 4.0, 1.5)
    assert point.horizontal_major_std_m == pytest.approx(2.0)
    assert point.vertical_std_m == pytest.approx(3.0)
    assert point.solve_id == "solve-1" and point.time_ns == 1_000
    no_covariance = source_trajectory_point_from_observation(_observation(position_covariance_m2=None), "trk-1")
    assert no_covariance.horizontal_major_std_m is None and no_covariance.covariance_m2 is None


def test_storage_round_trip_query_and_retention(tmp_path) -> None:
    async def _run():
        storage = Storage(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            written = await storage.insert_source_trajectory_points(
                [_point("trk-1", 100), _point("trk-1", 200), _point("trk-2", 150), _point("trk-1", 900)]
            )
            await storage.upsert_track_activity_intervals(
                [TrackActivityInterval("iv-1", "trk-1", 100, 200, "Robin", "wildlife")]
            )
            # Extending an open interval re-writes the same id with a later end.
            await storage.upsert_track_activity_intervals(
                [TrackActivityInterval("iv-1", "trk-1", 150, 400, "Robin", "wildlife")]
            )
            window = await storage.query_source_trajectory_points(start_ns=100, end_ns=500)
            track_one = await storage.query_source_trajectory_points(start_ns=0, end_ns=10_000, track_ids=["trk-1"])
            none_selected = await storage.query_source_trajectory_points(start_ns=0, end_ns=10_000, track_ids=[])
            intervals = await storage.query_track_activity_intervals(start_ns=350, end_ns=1_000)
            deleted = await storage.delete_source_trajectories_older_than(500)
            remaining = await storage.query_source_trajectory_points(start_ns=0, end_ns=10_000)
            return written, window, track_one, none_selected, intervals, deleted, remaining
        finally:
            await storage.close()

    written, window, track_one, none_selected, intervals, deleted, remaining = asyncio.run(_run())
    assert written == 4
    assert [(p.track_id, p.time_ns) for p in window] == [("trk-1", 100), ("trk-1", 200), ("trk-2", 150)]
    assert [p.time_ns for p in track_one] == [100, 200, 900]
    assert none_selected == []
    assert [(i.interval_id, i.start_ns, i.end_ns) for i in intervals] == [("iv-1", 100, 400)]
    assert window[0].covariance_m2 == ((4.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 9.0))
    assert deleted == {"source_trajectory_points_deleted": 3, "track_activity_intervals_deleted": 1}
    assert [p.time_ns for p in remaining] == [900]


def test_housekeeping_runs_trajectory_retention(tmp_path) -> None:
    settings = Settings(trajectory_retention_seconds=1.0)

    async def _run():
        storage = Storage(tmp_path / "db.sqlite")
        await storage.initialize()
        try:
            await storage.insert_source_trajectory_points([_point("trk-1", 0)])
            return await run_recording_objects_retention(
                settings=settings, storage=storage, now_ns=10_000_000_000, dry_run=False
            )
        finally:
            await storage.close()

    assert asyncio.run(_run())["source_trajectory_points_deleted"] == 1


def test_factory_reports_why_it_records_nothing() -> None:
    assert build_source_trajectory_recorder(Settings(trajectory_recording_enabled=False), None).reason == (
        NOOP_REASON_DISABLED
    )
    assert build_source_trajectory_recorder(Settings(), None).reason == NOOP_REASON_NO_STORAGE
    assert build_source_trajectory_recorder(Settings(), object()).recorder_kind == "track_trajectory"


def test_applied_solve_reaches_recorder_hook() -> None:
    class _RecordingSpy:
        recorder_kind = "spy"

        def __init__(self) -> None:
            self.applied: list[tuple[str, str]] = []
            self.flushed = 0
            self.closed = False

        def record_applied_solve(self, *, observation, track_id) -> None:
            self.applied.append((observation.solve_id, track_id))

        def record_track_activity(self, **_kwargs) -> None:
            raise AssertionError("not expected")

        async def flush(self) -> None:
            self.flushed += 1

        def close(self) -> None:
            self.closed = True

        def stats(self) -> dict:
            return {}

    spy = _RecordingSpy()
    metrics = SimpleNamespace(position_observations_applied=0)
    pipeline = PositionObservationPipeline(
        config=position_observation_config_from_settings(Settings()),
        tracker_provider=lambda: None,
        metrics_provider=lambda: metrics,
        trajectory_recorder=spy,
    )
    entry = SimpleNamespace(observation=_observation(), state=None, track_id=None, started_track=False)
    outcome = SimpleNamespace(held_for_label=False, deferred_ambiguous=False, track_id="trk-9", started_track=True)
    pipeline._record_position_outcome(entry, outcome)
    asyncio.run(pipeline.drain())
    pipeline.close()
    assert spy.applied == [("solve-1", "trk-9")]
    assert metrics.position_observations_applied == 1
    assert spy.flushed == 1 and spy.closed
