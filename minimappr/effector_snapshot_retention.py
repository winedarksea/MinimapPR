"""Housekeeping for effector snapshots (called from ``CleanupService``).

``node_artifacts`` rows (the JPEGs written by the rule-driven ``capture``
action) older than ``retention_effector_snapshot_seconds`` lose their row and
file. Rows are deleted first under the storage write guard; files are unlinked
afterwards on a worker thread so disk I/O neither blocks the event loop nor
holds the writer. Live-view files of earlier releases go by file age.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from minimappr.storage.node_artifact_queries import (
    count_node_artifacts_created_before,
    delete_node_artifacts_created_before,
    delete_node_returning_artifact_paths,
    unlink_artifact_files_off_loop,
)
from minimappr.storage.retention_write_batch import run_to_completion

NANOSECONDS_PER_SECOND = 1_000_000_000
# Earlier releases wrote each camera's live view to this file, which no row names.
LEGACY_LIVE_VIEW_SUFFIX = "-live.jpg"


async def run_effector_snapshot_retention(*, settings, storage, now_ns: int, dry_run: bool) -> dict[str, Any]:
    # Clamped at 0: a huge retention would otherwise produce a cutoff below
    # SQLite's int64 range and raise OverflowError every cycle.
    cutoff_ns = max(0, now_ns - int(settings.retention_effector_snapshot_seconds) * NANOSECONDS_PER_SECOND)
    expired_rows = await count_node_artifacts_created_before(storage, cutoff_ns)
    if dry_run:
        return {"cutoff_ns": cutoff_ns, "rows_deleted": expired_rows, "files_removed": 0}
    snapshot_root = Path(settings.effector_snapshot_dir)
    live_view_paths = await asyncio.to_thread(_expired_legacy_live_views, snapshot_root, cutoff_ns)
    files_removed = await unlink_artifact_files_off_loop(live_view_paths, snapshot_root)
    if not expired_rows:
        # Nothing expired is the usual case; do not take the write lock for it.
        return {"cutoff_ns": cutoff_ns, "rows_deleted": 0, "files_removed": files_removed}
    rows_deleted, row_files_removed = await run_to_completion(_delete_rows_and_files(storage, cutoff_ns, snapshot_root))
    return {"cutoff_ns": cutoff_ns, "rows_deleted": rows_deleted, "files_removed": files_removed + row_files_removed}


def _expired_legacy_live_views(snapshot_root: Path, cutoff_ns: int) -> list[str]:
    expired = []
    for path in snapshot_root.glob(f"*{LEGACY_LIVE_VIEW_SUFFIX}"):
        try:
            if path.stat().st_mtime_ns < cutoff_ns:
                expired.append(str(path))
        except FileNotFoundError:  # removed since the listing
            continue
    return expired


async def _delete_rows_and_files(storage, cutoff_ns: int, snapshot_root: Path) -> tuple[int, int]:
    expired_paths = await delete_node_artifacts_created_before(storage, cutoff_ns)
    return len(expired_paths), await unlink_artifact_files_off_loop(expired_paths, snapshot_root)


async def delete_node_with_snapshot_files(storage, node_id: str, snapshot_root: Path) -> bool:
    """Delete a node (rows cascade) and unlink its snapshot files; True if it existed."""
    deleted, artifact_paths = await delete_node_returning_artifact_paths(storage, node_id)
    if deleted:
        artifact_paths = [*artifact_paths, str(snapshot_root / f"{node_id}{LEGACY_LIVE_VIEW_SUFFIX}")]
    await unlink_artifact_files_off_loop(artifact_paths, snapshot_root)
    return deleted
