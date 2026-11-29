"""``source_trajectory_points`` + ``track_activity_intervals`` tables (C2).

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_db`` /
``_write_guard`` / ``_commit_if_needed``). ``Storage.initialize`` calls
``_ensure_source_trajectory_tables`` once. Retention runs from the housekeeping
cycle (``recording_objects_retention.py``) with ``trajectory_retention_seconds``.
"""

from __future__ import annotations

import json
from typing import Sequence

from minimappr.core.source_trajectory import SourceTrajectoryPoint, TrackActivityInterval

SOURCE_TRAJECTORY_TABLES_DDL = """
CREATE TABLE IF NOT EXISTS source_trajectory_points (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id TEXT NOT NULL,
    time_ns INTEGER NOT NULL,
    x_m REAL NOT NULL,
    y_m REAL NOT NULL,
    z_m REAL NOT NULL,
    horizontal_major_std_m REAL,
    vertical_std_m REAL,
    covariance_json TEXT,
    reporting_node_id TEXT,
    contributing_node_ids_json TEXT NOT NULL DEFAULT '[]',
    solve_id TEXT,
    solve_origin TEXT,
    capability_tier TEXT,
    range_projection_mode TEXT
);
CREATE INDEX IF NOT EXISTS idx_source_trajectory_points_track_time
    ON source_trajectory_points(track_id, time_ns);
CREATE INDEX IF NOT EXISTS idx_source_trajectory_points_time
    ON source_trajectory_points(time_ns);

CREATE TABLE IF NOT EXISTS track_activity_intervals (
    interval_id TEXT PRIMARY KEY,
    track_id TEXT NOT NULL,
    start_ns INTEGER NOT NULL,
    end_ns INTEGER NOT NULL,
    label TEXT,
    label_category TEXT,
    node_id TEXT
);
CREATE INDEX IF NOT EXISTS idx_track_activity_intervals_track_start
    ON track_activity_intervals(track_id, start_ns);
CREATE INDEX IF NOT EXISTS idx_track_activity_intervals_end
    ON track_activity_intervals(end_ns);
"""


def _track_filter_sql(track_ids: Sequence[str] | None) -> tuple[str, tuple[str, ...]]:
    if track_ids is None:
        return "", ()
    identifiers = tuple(track_ids)
    if not identifiers:
        return " AND 0", ()
    return f" AND track_id IN ({','.join('?' for _ in identifiers)})", identifiers


def _point_from_row(row) -> SourceTrajectoryPoint:
    covariance = json.loads(row["covariance_json"]) if row["covariance_json"] else None
    return SourceTrajectoryPoint(
        track_id=row["track_id"],
        time_ns=row["time_ns"],
        x_m=row["x_m"],
        y_m=row["y_m"],
        z_m=row["z_m"],
        horizontal_major_std_m=row["horizontal_major_std_m"],
        vertical_std_m=row["vertical_std_m"],
        covariance_m2=tuple(tuple(float(value) for value in matrix_row) for matrix_row in covariance)
        if covariance is not None
        else None,
        reporting_node_id=row["reporting_node_id"],
        contributing_node_ids=tuple(json.loads(row["contributing_node_ids_json"] or "[]")),
        solve_id=row["solve_id"],
        solve_origin=row["solve_origin"],
        capability_tier=row["capability_tier"],
        range_projection_mode=row["range_projection_mode"],
    )


def _interval_from_row(row) -> TrackActivityInterval:
    return TrackActivityInterval(
        interval_id=row["interval_id"],
        track_id=row["track_id"],
        start_ns=row["start_ns"],
        end_ns=row["end_ns"],
        label=row["label"],
        label_category=row["label_category"],
        node_id=row["node_id"],
    )


class SourceTrajectoryStoreMixin:
    async def _ensure_source_trajectory_tables(self) -> None:
        await self._require_db().executescript(SOURCE_TRAJECTORY_TABLES_DDL)
        # M8 column, additive for tables created by the first C2 schema.
        await self._ensure_columns("source_trajectory_points", {"range_projection_mode": "TEXT"})

    async def insert_source_trajectory_points(self, points: Sequence[SourceTrajectoryPoint]) -> int:
        """Batched insert (one transaction); returns the row count written."""
        if not points:
            return 0
        db = self._require_db()
        async with self._write_guard():
            await db.executemany(
                "INSERT INTO source_trajectory_points ("
                "track_id, time_ns, x_m, y_m, z_m, horizontal_major_std_m, vertical_std_m, covariance_json, "
                "reporting_node_id, contributing_node_ids_json, solve_id, solve_origin, capability_tier, "
                "range_projection_mode) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    (
                        point.track_id,
                        point.time_ns,
                        point.x_m,
                        point.y_m,
                        point.z_m,
                        point.horizontal_major_std_m,
                        point.vertical_std_m,
                        json.dumps(point.covariance_m2) if point.covariance_m2 is not None else None,
                        point.reporting_node_id,
                        json.dumps(list(point.contributing_node_ids)),
                        point.solve_id,
                        point.solve_origin,
                        point.capability_tier,
                        point.range_projection_mode,
                    )
                    for point in points
                ],
            )
            await self._commit_if_needed(db)
        return len(points)

    async def query_source_trajectory_points(
        self, *, start_ns: int, end_ns: int, track_ids: Sequence[str] | None = None, limit: int = 100_000
    ) -> list[SourceTrajectoryPoint]:
        """Points with ``start_ns <= time_ns < end_ns``, ordered by track then time."""
        track_sql, track_params = _track_filter_sql(track_ids)
        db = self._require_db()
        rows = await (
            await db.execute(
                "SELECT * FROM source_trajectory_points WHERE time_ns >= ? AND time_ns < ?"
                f"{track_sql} ORDER BY track_id, time_ns LIMIT ?",
                (start_ns, end_ns, *track_params, limit),
            )
        ).fetchall()
        return [_point_from_row(row) for row in rows]

    async def upsert_track_activity_intervals(self, intervals: Sequence[TrackActivityInterval]) -> int:
        if not intervals:
            return 0
        db = self._require_db()
        async with self._write_guard():
            await db.executemany(
                "INSERT INTO track_activity_intervals "
                "(interval_id, track_id, start_ns, end_ns, label, label_category, node_id) "
                "VALUES (?,?,?,?,?,?,?) ON CONFLICT(interval_id) DO UPDATE SET "
                "start_ns = MIN(start_ns, excluded.start_ns), end_ns = MAX(end_ns, excluded.end_ns), "
                "label = excluded.label, label_category = excluded.label_category, node_id = excluded.node_id",
                [
                    (
                        interval.interval_id,
                        interval.track_id,
                        interval.start_ns,
                        interval.end_ns,
                        interval.label,
                        interval.label_category,
                        interval.node_id,
                    )
                    for interval in intervals
                ],
            )
            await self._commit_if_needed(db)
        return len(intervals)

    async def query_track_activity_intervals(
        self, *, start_ns: int, end_ns: int, track_ids: Sequence[str] | None = None, limit: int = 100_000
    ) -> list[TrackActivityInterval]:
        """Intervals overlapping ``[start_ns, end_ns)``, ordered by start."""
        track_sql, track_params = _track_filter_sql(track_ids)
        db = self._require_db()
        rows = await (
            await db.execute(
                "SELECT * FROM track_activity_intervals WHERE start_ns < ? AND end_ns > ?"
                f"{track_sql} ORDER BY start_ns, interval_id LIMIT ?",
                (end_ns, start_ns, *track_params, limit),
            )
        ).fetchall()
        return [_interval_from_row(row) for row in rows]

    async def delete_source_trajectories_older_than(self, cutoff_ns: int) -> dict[str, int]:
        db = self._require_db()
        async with self._write_guard():
            points = await db.execute("DELETE FROM source_trajectory_points WHERE time_ns < ?", (cutoff_ns,))
            intervals = await db.execute("DELETE FROM track_activity_intervals WHERE end_ns < ?", (cutoff_ns,))
            await self._commit_if_needed(db)
        return {
            "source_trajectory_points_deleted": points.rowcount,
            "track_activity_intervals_deleted": intervals.rowcount,
        }
