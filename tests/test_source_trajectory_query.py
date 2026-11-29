"""M8 trajectory query: stored rows -> R5 TimedSitePosition / ActivityInterval per track."""

from __future__ import annotations

import aiosqlite

from minimappr.core.source_trajectory import TrackActivityInterval, source_trajectory_point_from_observation
from minimappr.core.source_trajectory_query import (
    StorageSourceTrajectoryQuery,
    live_track_trajectories_for_window,
)
from minimappr.object_render.types import ActivityInterval
from minimappr.storage.db import Storage
from tests.trajectory_recorder_fakes import position_observation


def _point(track_id: str, time_ns: int, *, mode: str | None = "range_refined", node: str = "node-a"):
    return source_trajectory_point_from_observation(
        position_observation(
            solve_id=f"{track_id}-{time_ns}",
            event_time_ns=time_ns,
            position_m=(float(time_ns), 1.0, 2.0),
            range_projection_mode=mode,
            reporting_node_id=node,
        ),
        track_id,
    )


async def _seeded_storage(tmp_path) -> Storage:
    storage = Storage(tmp_path / "db.sqlite")
    await storage.initialize()
    await storage.insert_source_trajectory_points(
        [
            _point("trk-1", 100),
            _point("trk-1", 200, mode="range_bearing_projected"),
            _point("trk-1", 300, mode="prior_projected"),  # legacy spelling of range_asymptotic
            _point("trk-1", 400, mode=None),
            _point("trk-2", 150, node="node-b"),
            _point("trk-3", 5_000),
        ]
    )
    await storage.upsert_track_activity_intervals(
        [
            TrackActivityInterval("iv-1", "trk-1", 100, 250, "robin", "wildlife", "node-a"),
            TrackActivityInterval("iv-2", "trk-1", 260, 500, "wren", "wildlife", "node-a"),
            TrackActivityInterval("iv-3", "trk-1", 300, 320, "robin", "wildlife", "node-a"),
            TrackActivityInterval("iv-4", "trk-9", 100, 200, "robin", "wildlife", "node-a"),
        ]
    )
    return storage


async def test_window_groups_points_and_activity_per_track_with_distance_observed(tmp_path) -> None:
    storage = await _seeded_storage(tmp_path)
    try:
        result = await live_track_trajectories_for_window(StorageSourceTrajectoryQuery(storage), start_ns=0, end_ns=1_000)
    finally:
        await storage.close()
    assert [track.track_id for track in result.tracks] == ["trk-1", "trk-2"]  # trk-9 has no position
    trk1 = result.tracks[0]
    assert [position.time_ns for position in trk1.positions] == [100, 200, 300, 400]
    assert [position.distance_observed for position in trk1.positions] == [True, False, False, True]
    assert trk1.positions[0].position_site_m == (100.0, 1.0, 2.0)
    assert trk1.observed_distance_point_count == 2
    assert trk1.activity_intervals == (ActivityInterval(100, 250), ActivityInterval(260, 500), ActivityInterval(300, 320))
    assert (trk1.label, trk1.label_category) == ("wren", "wildlife")  # 240 ns of wren vs 170 of robin
    assert result.tracks[1].activity_intervals == () and result.tracks[1].label is None
    assert not result.points_truncated and not result.intervals_truncated


async def test_node_and_track_filters(tmp_path) -> None:
    storage = await _seeded_storage(tmp_path)
    query = StorageSourceTrajectoryQuery(storage)
    try:
        by_node = await live_track_trajectories_for_window(query, start_ns=0, end_ns=10_000, node_ids=["node-b"])
        by_track = await live_track_trajectories_for_window(query, start_ns=0, end_ns=10_000, track_ids=["trk-3"])
        none_selected = await live_track_trajectories_for_window(query, start_ns=0, end_ns=10_000, track_ids=[])
    finally:
        await storage.close()
    assert [track.track_id for track in by_node.tracks] == ["trk-2"]
    assert by_node.tracks[0].reporting_node_ids == ("node-b",)
    assert [track.track_id for track in by_track.tracks] == ["trk-3"]
    assert none_selected.tracks == ()


async def test_row_limit_reports_truncation(tmp_path) -> None:
    storage = await _seeded_storage(tmp_path)
    try:
        result = await live_track_trajectories_for_window(
            StorageSourceTrajectoryQuery(storage, row_limit=2), start_ns=0, end_ns=10_000
        )
    finally:
        await storage.close()
    assert result.points_truncated and result.intervals_truncated


async def test_first_c2_schema_table_gains_the_range_mode_column(tmp_path) -> None:
    db_path = tmp_path / "db.sqlite"
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            "CREATE TABLE source_trajectory_points (id INTEGER PRIMARY KEY AUTOINCREMENT, track_id TEXT NOT NULL, "
            "time_ns INTEGER NOT NULL, x_m REAL NOT NULL, y_m REAL NOT NULL, z_m REAL NOT NULL, "
            "horizontal_major_std_m REAL, vertical_std_m REAL, covariance_json TEXT, reporting_node_id TEXT, "
            "contributing_node_ids_json TEXT NOT NULL DEFAULT '[]', solve_id TEXT, solve_origin TEXT, "
            "capability_tier TEXT)"
        )
        await db.commit()
    storage = Storage(db_path)
    await storage.initialize()
    try:
        await storage.insert_source_trajectory_points([_point("trk-1", 100, mode="range_boundary")])
        [point] = await storage.query_source_trajectory_points(start_ns=0, end_ns=1_000)
    finally:
        await storage.close()
    assert point.range_projection_mode == "range_boundary"
