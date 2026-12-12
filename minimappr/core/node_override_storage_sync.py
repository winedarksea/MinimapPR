"""Ingest-process pickup of operator node changes written by the API process.

In split mode (``process_role`` api + ingest) the API process writes the shared
SQLite ``nodes`` table; the ingest process's ``NodeRegistry`` and position
estimators only read it at startup. This loop polls one small read of every
node row and carries three operator actions across:

- overrides (``overrides_json``): swapped into the registry, which re-derives
  the affected nodes' sensor positions in one lock hold;
- deletes: a node id this loop has SEEN persisted that is now gone was deleted
  by the API, so the ingest process drops it from its registry and forgets its
  per-node state. Diffing the persisted id set (instead of a tombstone table
  the API writes) needs no API-side change and no tombstone retention policy,
  and it never removes a node the ingest process registered but has not
  persisted yet: such an id was never seen persisted. The one blind spot is a
  row persisted and deleted within a single poll interval; the API deletes only
  nodes offline for ``node_offline_after_seconds`` (far longer than the poll),
  so a deletable row has always been seen;
- estimator resets (``position_estimator_reset_epoch``): an operator reset or a
  KDE filter switch bumps the node's epoch with the checkpoint delete
  (``storage/node_registry_sync_queries.py``); a changed epoch resets the
  in-memory estimator, which would otherwise re-checkpoint the old reservoir.

Polling (not an event push) because the rows are tiny, both processes already
share the database, and the ingest process has no inbound control channel. It
never touches the audio hot path: the read runs on aiosqlite's worker thread
and the registry lock is held only when something changed.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Protocol

from minimappr.core.node_registry import NodeRegistry
from minimappr.storage.node_registry_sync_queries import NodeRegistrySyncRow

if TYPE_CHECKING:
    from minimappr.config import Settings

logger = logging.getLogger(__name__)


class NodeRegistrySyncSource(Protocol):
    async def list_node_registry_sync_rows(self) -> dict[str, NodeRegistrySyncRow]: ...


class IngestNodeLifecycle(Protocol):
    """The ingest-process state beyond the registry (``FusionNode`` implements it)."""

    async def forget_deleted_node(self, node_id: str) -> None: ...

    async def reset_node_position_estimator(self, node_id: str) -> None: ...


class NodeOverrideStorageSync:
    def __init__(
        self,
        *,
        storage: NodeRegistrySyncSource,
        registry: NodeRegistry,
        node_lifecycle: IngestNodeLifecycle,
        poll_interval_seconds: float,
    ) -> None:
        if poll_interval_seconds <= 0.0:
            raise ValueError("poll_interval_seconds must be > 0")
        self._storage = storage
        self._registry = registry
        self._node_lifecycle = node_lifecycle
        self._poll_interval_seconds = float(poll_interval_seconds)
        # Raw stored overrides last handed to the registry; None forces the first poll through.
        self._last_applied_overrides: dict[str, dict[str, Any]] | None = None
        # Persisted node id -> reset epoch at the last poll. None until the first
        # poll, which only records a baseline: startup already hydrated from storage.
        self._last_seen_reset_epochs: dict[str, int] | None = None

    @property
    def poll_interval_seconds(self) -> float:
        return self._poll_interval_seconds

    async def sync_once(self) -> list[str]:
        """Apply stored changes; return the node ids whose geometry was re-derived."""
        stored_rows = await self._storage.list_node_registry_sync_rows()
        await self._apply_deletes_and_resets(stored_rows)
        stored_overrides = {node_id: row.overrides for node_id, row in stored_rows.items() if row.overrides}
        if stored_overrides == self._last_applied_overrides:
            return []
        rederived_node_ids = await self._registry.load_overrides(stored_overrides)
        self._last_applied_overrides = stored_overrides
        if rederived_node_ids:
            logger.info("Applied changed node overrides from storage to %s", ", ".join(rederived_node_ids))
        return rederived_node_ids

    async def _apply_deletes_and_resets(self, stored_rows: dict[str, NodeRegistrySyncRow]) -> None:
        current_epochs = {node_id: row.position_estimator_reset_epoch for node_id, row in stored_rows.items()}
        previous_epochs = self._last_seen_reset_epochs
        if previous_epochs is not None:
            for node_id in sorted(previous_epochs.keys() - current_epochs.keys()):
                logger.info("Node %s was deleted from storage; dropping it from the ingest registry", node_id)
                await self._node_lifecycle.forget_deleted_node(node_id)
            for node_id, epoch in sorted(current_epochs.items()):
                previous_epoch = previous_epochs.get(node_id)
                if previous_epoch is not None and previous_epoch != epoch:
                    logger.info("Position estimator reset requested for node %s; resetting in memory", node_id)
                    await self._node_lifecycle.reset_node_position_estimator(node_id)
        # Recorded only after every action ran: a failure retries them next poll.
        self._last_seen_reset_epochs = current_epochs

    async def run_forever(self) -> None:
        while True:
            try:
                await self.sync_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - a transient DB error must not end the loop
                logger.warning("Node registry sync poll failed; retrying next interval", exc_info=True)
            await asyncio.sleep(self._poll_interval_seconds)


def maybe_start_node_override_sync_task(
    settings: "Settings",
    *,
    storage: NodeRegistrySyncSource,
    registry: NodeRegistry,
    node_lifecycle: IngestNodeLifecycle,
) -> asyncio.Task | None:
    """Start the poll in a split ingest process; combined mode's API handlers update its own state."""
    if settings.process_role != "ingest" or settings.node_override_sync_interval_seconds <= 0.0:
        return None
    sync = NodeOverrideStorageSync(
        storage=storage,
        registry=registry,
        node_lifecycle=node_lifecycle,
        poll_interval_seconds=settings.node_override_sync_interval_seconds,
    )
    return asyncio.create_task(sync.run_forever(), name="node-override-sync")
