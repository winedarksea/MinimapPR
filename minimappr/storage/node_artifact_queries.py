"""``node_artifacts`` retention / deletion queries plus the legacy-table drop.

Free functions over a :class:`minimappr.storage.db.Storage` (same pattern as
``transcript_relay_queries``) so retention ships without growing ``db.py``.
Each delete returns the file paths its rows referenced; callers unlink those
files *after* the write guard is released, so slow disk I/O never holds the
storage writer.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

# Superseded by ``node_artifacts`` in the nodes+effectors merge; its rows were
# copied across by ``Storage._migrate_effectors_into_nodes`` before the rename.
LEGACY_EFFECTOR_ARTIFACTS_BACKUP_TABLE = "effector_artifacts_backup_v1"


async def count_node_artifacts_created_before(storage, cutoff_ns: int) -> int:
    db = storage._require_db()
    row = await (
        await db.execute("SELECT COUNT(1) AS c FROM node_artifacts WHERE created_ns < ?", (int(cutoff_ns),))
    ).fetchone()
    return int(row["c"])


async def delete_node_artifacts_created_before(storage, cutoff_ns: int) -> list[str]:
    """Delete rows with ``created_ns < cutoff_ns``; returns their file paths."""
    db = storage._require_db()
    async with storage._write_guard():
        rows = await (
            await db.execute("SELECT path FROM node_artifacts WHERE created_ns < ?", (int(cutoff_ns),))
        ).fetchall()
        await db.execute("DELETE FROM node_artifacts WHERE created_ns < ?", (int(cutoff_ns),))
        await storage._commit_if_needed(db)
    return [str(row["path"]) for row in rows]


async def delete_node_returning_artifact_paths(storage, node_id: str) -> tuple[bool, list[str]]:
    """Delete a node row (cascading its artifacts); returns (existed, artifact paths).

    The paths are read inside the same write guard as the delete so a capture
    landing between the read and the cascade cannot leave an untracked file.
    """
    db = storage._require_db()
    async with storage._write_guard():
        rows = await (
            await db.execute("SELECT path FROM node_artifacts WHERE node_id = ?", (node_id,))
        ).fetchall()
        cursor = await db.execute("DELETE FROM nodes WHERE id = ?", (node_id,))
        await storage._commit_if_needed(db)
    return cursor.rowcount > 0, [str(row["path"]) for row in rows]


async def drop_legacy_effector_artifacts_backup(storage) -> None:
    """Schema migration: drop the legacy artifacts backup table if present.

    Caller commits (runs inside ``Storage.initialize``'s migration sequence).
    """
    db = storage._require_db()
    await db.execute(f"DROP TABLE IF EXISTS {LEGACY_EFFECTOR_ARTIFACTS_BACKUP_TABLE}")


def unlink_artifact_files(paths: Sequence[str], snapshot_root: Path) -> int:
    """Unlink each path inside ``snapshot_root``; returns how many were removed.

    Paths come from DB rows, so a row pointing outside the snapshot root is
    skipped (same containment rule as the artifact download endpoint). OSError
    is suppressed per file: one locked file must not stall the rest of the pass
    (its row is already gone either way).
    """
    resolved_root = snapshot_root.resolve()
    removed = 0
    for path in paths:
        try:
            candidate = Path(path).resolve()
            if not candidate.is_relative_to(resolved_root):
                logger.warning("node artifact %s is outside %s; file left in place", candidate, resolved_root)
                continue
            if candidate.is_file():
                candidate.unlink()
                removed += 1
        except OSError as exc:
            logger.warning("node artifact %s could not be removed: %s", path, exc)
    return removed


async def unlink_artifact_files_off_loop(paths: Sequence[str], snapshot_root: Path) -> int:
    if not paths:
        return 0
    return await asyncio.to_thread(unlink_artifact_files, list(paths), snapshot_root)
