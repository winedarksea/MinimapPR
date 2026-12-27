"""Indexes the housekeeping passes need so that no statement scans a table.

All storage calls share one SQLite connection, so a scan delays every ingest
write queued behind it, with or without the write guard. Two kinds:

* lookups housekeeping runs every cycle (which rows still use this snippet
  file, which rows are past their age limit);
* columns referencing ``tracks``/``observations``, which SQLite searches once
  per deleted parent row (``ON DELETE SET NULL``).

Plain additive indexes: a revision that does not know them ignores them.
``CREATE INDEX IF NOT EXISTS`` is also the migration for existing databases.
"""

from __future__ import annotations

from typing import Any

# (index name, table, columns)
HOUSEKEEPING_INDEXES: tuple[tuple[str, str, str], ...] = (
    ("idx_detections_snippet_path", "detections", "snippet_path"),
    ("idx_observations_retention_tier_created", "observations", "retention_tier, created_ns"),
    ("idx_bit_reports_ts", "bit_reports", "timestamp_ns"),
    ("idx_pings_source_observation_id", "pings", "source_observation_id"),
    ("idx_pings_source_track_id", "pings", "source_track_id"),
    ("idx_alerts_track_id", "alerts", "track_id"),
    ("idx_large_artifacts_source_track_id", "large_artifacts", "source_track_id"),
    ("idx_detection_list_changes_changed", "detection_list_changes", "changed_ns"),
)


async def ensure_housekeeping_indexes(db: Any) -> None:
    for index_name, table, columns in HOUSEKEEPING_INDEXES:
        await db.execute(f"CREATE INDEX IF NOT EXISTS {index_name} ON {table}({columns})")
