"""Storage side of the split-mode registry sync (``core/node_override_storage_sync.py``).

Free functions over a :class:`minimappr.storage.db.Storage` (same pattern as
``node_artifact_queries``) so the sync ships without growing ``db.py``.

``nodes.position_estimator_reset_epoch`` is the operator-reset channel: an
API-process reset deletes the checkpoint row AND bumps the node's epoch in one
transaction; the ingest process compares epochs on its poll and drops its
in-memory estimator (which would otherwise re-checkpoint the old reservoir).
The ingest process's own checkpoint discards (filter switch, stale format) do
not bump it, so they never echo back as a reset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

POSITION_ESTIMATOR_RESET_EPOCH_COLUMN = "position_estimator_reset_epoch"
POSITION_ESTIMATOR_RESET_EPOCH_COLUMN_DEFINITION = "INTEGER NOT NULL DEFAULT 0"


@dataclass(frozen=True, slots=True)
class NodeRegistrySyncRow:
    overrides: dict[str, Any] = field(default_factory=dict)
    position_estimator_reset_epoch: int = 0


def _overrides_from_json(raw: str | None) -> dict[str, Any]:
    try:
        parsed = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        # Same tolerance as Storage._row_to_node: a corrupt column reads as no overrides.
        return {}
    return parsed if isinstance(parsed, dict) else {}


async def list_node_registry_sync_rows(storage) -> dict[str, NodeRegistrySyncRow]:
    """Every persisted node id with its overrides and reset epoch (one small read).

    Read under the write guard: the connection is shared, so a read while a
    frame batch holds BEGIN would see that batch's uncommitted first insert of
    a node; if the batch then rolled back, the next poll would take the node
    for deleted and drop its live registry and estimator state.
    """
    db = storage._require_db()
    async with storage._write_guard():
        rows = await (
            await db.execute(f"SELECT id, overrides_json, {POSITION_ESTIMATOR_RESET_EPOCH_COLUMN} FROM nodes")
        ).fetchall()
    return {
        str(row["id"]): NodeRegistrySyncRow(
            overrides=_overrides_from_json(row["overrides_json"]),
            position_estimator_reset_epoch=int(row[POSITION_ESTIMATOR_RESET_EPOCH_COLUMN]),
        )
        for row in rows
    }


async def reset_node_position_estimator_state(storage, node_id: str) -> None:
    """Operator reset: drop the checkpoint and bump the epoch the ingest poll watches."""
    db = storage._require_db()
    async with storage._write_guard():
        await db.execute("DELETE FROM node_position_estimator_states WHERE node_id = ?", (node_id,))
        await db.execute(
            f"UPDATE nodes SET {POSITION_ESTIMATOR_RESET_EPOCH_COLUMN} = {POSITION_ESTIMATOR_RESET_EPOCH_COLUMN} + 1 "
            "WHERE id = ?",
            (node_id,),
        )
        await storage._commit_if_needed(db)


async def discard_node_position_estimator_checkpoint(storage, node_id: str) -> None:
    """The ingest process dropping its own checkpoint: no epoch bump (no echo reset)."""
    db = storage._require_db()
    async with storage._write_guard():
        await db.execute("DELETE FROM node_position_estimator_states WHERE node_id = ?", (node_id,))
        await storage._commit_if_needed(db)
