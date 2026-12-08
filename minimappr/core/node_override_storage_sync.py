"""Ingest-process pickup of operator node overrides written by the API process.

In split mode (``process_role`` api + ingest) PATCH ``/api/v1/nodes/{id}``
writes ``nodes.overrides_json`` from the API process; the ingest process's
``NodeRegistry`` only read that column at startup. This loop polls the shared
SQLite column and swaps changed overrides into the registry, which re-derives
the affected nodes' sensor positions in one lock hold.

Polling (not an event push) because the column is tiny, both processes already
share the database, and the ingest process has no inbound control channel. It
never touches the audio hot path: the read runs on aiosqlite's worker thread
and the registry lock is held only when something changed.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Protocol

from minimappr.core.node_registry import NodeRegistry

if TYPE_CHECKING:
    from minimappr.config import Settings

logger = logging.getLogger(__name__)


class NodeOverrideSource(Protocol):
    async def list_node_overrides(self) -> dict[str, dict[str, Any]]: ...


class NodeOverrideStorageSync:
    def __init__(
        self,
        *,
        storage: NodeOverrideSource,
        registry: NodeRegistry,
        poll_interval_seconds: float,
    ) -> None:
        if poll_interval_seconds <= 0.0:
            raise ValueError("poll_interval_seconds must be > 0")
        self._storage = storage
        self._registry = registry
        self._poll_interval_seconds = float(poll_interval_seconds)
        # Raw stored rows last handed to the registry; None forces the first poll through.
        self._last_applied_rows: dict[str, dict[str, Any]] | None = None

    @property
    def poll_interval_seconds(self) -> float:
        return self._poll_interval_seconds

    async def sync_once(self) -> list[str]:
        """Apply stored overrides if they changed; return the node ids whose geometry was re-derived."""
        stored_rows = await self._storage.list_node_overrides()
        if stored_rows == self._last_applied_rows:
            return []
        rederived_node_ids = await self._registry.load_overrides(stored_rows)
        self._last_applied_rows = stored_rows
        if rederived_node_ids:
            logger.info("Applied changed node overrides from storage to %s", ", ".join(rederived_node_ids))
        return rederived_node_ids

    async def run_forever(self) -> None:
        while True:
            try:
                await self.sync_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - a transient DB error must not end the loop
                logger.warning("Node override sync poll failed; retrying next interval", exc_info=True)
            await asyncio.sleep(self._poll_interval_seconds)


def maybe_start_node_override_sync_task(
    settings: "Settings",
    *,
    storage: NodeOverrideSource,
    registry: NodeRegistry,
) -> asyncio.Task | None:
    """Start the poll in a split ingest process; combined mode's PATCH already updates its own registry."""
    if settings.process_role != "ingest" or settings.node_override_sync_interval_seconds <= 0.0:
        return None
    sync = NodeOverrideStorageSync(
        storage=storage,
        registry=registry,
        poll_interval_seconds=settings.node_override_sync_interval_seconds,
    )
    return asyncio.create_task(sync.run_forever(), name="node-override-sync")
