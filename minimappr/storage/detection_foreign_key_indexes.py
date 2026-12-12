"""Indexes on every column that references ``detections(id)``.

``ON DELETE SET NULL`` makes SQLite look up each referencing row for every
detection deleted. Without an index on the child column that lookup is a full
table scan per detection, run while the retention pass holds the write guard.
``CREATE INDEX IF NOT EXISTS`` makes this the migration for existing DBs too;
it runs after the column migrations so an older table already has the column.
(``training_examples.detection_id`` is its primary key and needs nothing.)
"""

from __future__ import annotations

from typing import Any

# (index name, table, referencing column)
DETECTION_FOREIGN_KEY_INDEXES: tuple[tuple[str, str, str], ...] = (
    ("idx_track_updates_detection_id", "track_updates", "detection_id"),
    ("idx_alerts_detection_id", "alerts", "detection_id"),
    ("idx_pings_source_detection_id", "pings", "source_detection_id"),
    ("idx_large_artifacts_source_detection_id", "large_artifacts", "source_detection_id"),
    ("idx_transcripts_detection_id", "transcripts", "detection_id"),
)


async def ensure_detection_foreign_key_indexes(db: Any) -> None:
    for index_name, table, column in DETECTION_FOREIGN_KEY_INDEXES:
        await db.execute(f"CREATE INDEX IF NOT EXISTS {index_name} ON {table}({column})")
