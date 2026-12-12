"""The canonical-row unique index on ``detections`` and its idempotent migration.

One canonical detection per (node, label, reporting window) -- and, since
use-case plan 1F, per ``feature_summary.report_window_discriminator``: a
sidecar render whose labels fan out to several onset clusters stores one row
per cluster, even two of one species in one window. Rows without the key
(everything with the 1F flags off) index on ``''``, so they keep exactly the
old (node, label, window) uniqueness.

The index keeps its old name: ``FusionNode`` recognises a lost canonical
insert race by that name in the ``IntegrityError``. An old-shape index is
dropped and rebuilt once; later starts find the new shape and do nothing.
"""

from __future__ import annotations

from typing import Any

from minimappr.storage.detection_owned_files import collect_detection_owned_file_paths

REPORTING_WINDOW_UNIQUE_INDEX_NAME = "uq_detections_reporting_window_canonical"
REPORT_WINDOW_DISCRIMINATOR_JSON_PATH = "$.report_window_discriminator"
# json_valid guards rows written before feature_summary_json was always valid JSON.
REPORT_WINDOW_DISCRIMINATOR_SQL = (
    "COALESCE(CASE WHEN json_valid(feature_summary_json) "
    f"THEN json_extract(feature_summary_json, '{REPORT_WINDOW_DISCRIMINATOR_JSON_PATH}') END, '')"
)
_REPORTING_KEY_SQL = f"""
    COALESCE(source_node_id, '__none__'),
    lower(label),
    report_window_start_ns,
    report_window_end_ns,
    {REPORT_WINDOW_DISCRIMINATOR_SQL}
"""


async def deduplicate_reporting_window_canonicals(db: Any) -> list[str]:
    """Keep one canonical row per reporting key (localized first, then newest).

    Returns the files the deleted rows owned (snippets, training examples) for
    the caller to unlink after commit; deleting the rows alone orphaned them.
    """
    await db.execute("DROP TABLE IF EXISTS temp.reporting_window_duplicate_rowids")
    await db.execute(
        f"""
        CREATE TEMP TABLE reporting_window_duplicate_rowids AS
        WITH ranked AS (
            SELECT
                rowid,
                ROW_NUMBER() OVER (
                    PARTITION BY {_REPORTING_KEY_SQL}
                    ORDER BY
                        CASE WHEN reporting_modality = 'localized' THEN 1 ELSE 0 END DESC,
                        timestamp_ns DESC,
                        rowid DESC
                ) AS duplicate_rank
            FROM detections
            WHERE report_window_start_ns IS NOT NULL
              AND report_window_end_ns IS NOT NULL
        )
        SELECT rowid AS duplicate_rowid FROM ranked WHERE duplicate_rank > 1
        """
    )
    duplicate_selector = "rowid IN (SELECT duplicate_rowid FROM temp.reporting_window_duplicate_rowids)"
    try:
        owned_file_paths = await collect_detection_owned_file_paths(db, f"d.{duplicate_selector}", ())
        await db.execute(f"DELETE FROM detections WHERE {duplicate_selector}")
    finally:
        await db.execute("DROP TABLE IF EXISTS temp.reporting_window_duplicate_rowids")
    return owned_file_paths


async def ensure_reporting_window_uniqueness_index(db: Any) -> None:
    """Create the index, replacing one built before the discriminator existed."""
    row = await (
        await db.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'index' AND name = ?",
            (REPORTING_WINDOW_UNIQUE_INDEX_NAME,),
        )
    ).fetchone()
    if row is not None and REPORT_WINDOW_DISCRIMINATOR_JSON_PATH not in str(row[0] or ""):
        await db.execute(f"DROP INDEX {REPORTING_WINDOW_UNIQUE_INDEX_NAME}")
    await db.execute(
        f"""
        CREATE UNIQUE INDEX IF NOT EXISTS {REPORTING_WINDOW_UNIQUE_INDEX_NAME}
            ON detections({_REPORTING_KEY_SQL})
        WHERE report_window_start_ns IS NOT NULL
          AND report_window_end_ns IS NOT NULL
        """
    )
