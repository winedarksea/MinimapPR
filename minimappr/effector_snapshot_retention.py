"""Housekeeping for effector snapshots (called from ``CleanupService``).

``node_artifacts`` rows (the JPEGs written by the rule-driven ``capture``
action) older than ``retention_effector_snapshot_seconds`` lose their row and
file. Rows are deleted first under the storage write guard; files are unlinked
afterwards on a worker thread so disk I/O neither blocks the event loop nor
holds the writer.
"""

from __future__ import annotations

from typing import Any

from minimappr.storage.node_artifact_queries import (
    count_node_artifacts_created_before,
    delete_node_artifacts_created_before,
    unlink_artifact_files_off_loop,
)

NANOSECONDS_PER_SECOND = 1_000_000_000


async def run_effector_snapshot_retention(*, settings, storage, now_ns: int, dry_run: bool) -> dict[str, Any]:
    cutoff_ns = now_ns - int(settings.retention_effector_snapshot_seconds) * NANOSECONDS_PER_SECOND
    if dry_run:
        return {
            "cutoff_ns": cutoff_ns,
            "rows_deleted": await count_node_artifacts_created_before(storage, cutoff_ns),
            "files_removed": 0,
        }
    expired_paths = await delete_node_artifacts_created_before(storage, cutoff_ns)
    files_removed = await unlink_artifact_files_off_loop(expired_paths)
    return {"cutoff_ns": cutoff_ns, "rows_deleted": len(expired_paths), "files_removed": files_removed}
