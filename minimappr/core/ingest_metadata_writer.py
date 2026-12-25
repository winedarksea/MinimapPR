"""Saves routine ingest metadata (node refreshes, environment entries) off the frame path.

SQLite writes share one lock with housekeeping and detection persistence. A
frame that waits for it stalls the node's upload, and the node buffers under a
second of audio, so a frame only hands its metadata over here and moves on.

Contract:
- One pending refresh and one pending environment entry per node, latest wins,
  and at most one task: a long storage block costs history rows, never memory.
- The pending entry is taken only once the write lock is held, so what lands is
  the newest state and ``discard_node`` still works while the writer waits.
- A failed write is logged and dropped. The next refresh carries the full row.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from minimappr.interfaces import StorageBackend
from minimappr.models import GeoPoint, NodeSpec

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class _PendingNodeRefresh:
    spec: NodeSpec
    last_seen_ns: int
    position_geo: GeoPoint | None


async def insert_environment_sample(storage: StorageBackend, sample: dict[str, Any]) -> None:
    await storage.insert_environment(
        node_id=sample["node_id"],
        timestamp_ns=sample["timestamp_ns"],
        temperature_c=sample["temperature_c"],
        pressure_pa=sample["pressure_pa"],
        humidity_fraction=sample["humidity_fraction"],
        wind_speed_mps=sample["wind_speed_mps"],
        wind_dir_deg=sample["wind_dir_deg"],
        solar_lux=sample["solar_lux"],
        metadata=sample["metadata"],
    )


class IngestMetadataWriter:
    """Callers queue only nodes whose row exists: environment rows reference it."""

    def __init__(self, storage: StorageBackend) -> None:
        self._storage = storage
        self._pending_refresh_by_node: dict[str, _PendingNodeRefresh] = {}
        self._pending_environment_by_node: dict[str, dict[str, Any]] = {}
        self._writer_task: asyncio.Task[None] | None = None
        self._failed_writes = 0
        self._replaced_environment_entries = 0

    def queue_node_refresh(self, spec: NodeSpec, *, last_seen_ns: int, position_geo: GeoPoint | None) -> None:
        pending = self._pending_refresh_by_node.get(spec.id)
        # Concurrent frames of one node can finish out of order.
        if pending is None or last_seen_ns >= pending.last_seen_ns:
            self._pending_refresh_by_node[spec.id] = _PendingNodeRefresh(spec, last_seen_ns, position_geo)
        self._ensure_writer_running()

    def queue_environment_sample(self, sample: dict[str, Any]) -> None:
        if sample["node_id"] in self._pending_environment_by_node:
            self._replaced_environment_entries += 1
        self._pending_environment_by_node[sample["node_id"]] = sample
        self._ensure_writer_running()

    def discard_node(self, node_id: str) -> None:
        """The node's row was deleted: a waiting refresh must not bring it back."""
        self._pending_refresh_by_node.pop(node_id, None)
        self._pending_environment_by_node.pop(node_id, None)

    def snapshot(self) -> dict[str, int]:
        return {
            "pending_nodes": len(self._pending_node_ids()),
            "failed_writes": self._failed_writes,
            "replaced_environment_entries": self._replaced_environment_entries,
        }

    async def drain(self, timeout_seconds: float) -> bool:
        """Finish pending writes (shutdown). False: gave up and dropped the rest."""
        task = self._writer_task
        if task is None or task.done():
            return True
        await asyncio.wait({task}, timeout=timeout_seconds)
        if task.done():
            return True
        abandoned_node_count = len(self._pending_node_ids())
        self._pending_refresh_by_node.clear()
        self._pending_environment_by_node.clear()
        task.cancel()
        await asyncio.wait({task}, timeout=timeout_seconds)
        _logger.warning(
            "Storage stayed blocked for %.1f s; dropped the last metadata refresh of %d node(s)",
            timeout_seconds,
            abandoned_node_count,
        )
        return False

    def _pending_node_ids(self) -> set[str]:
        return self._pending_refresh_by_node.keys() | self._pending_environment_by_node.keys()

    def _ensure_writer_running(self) -> None:
        if self._writer_task is None or self._writer_task.done():
            self._writer_task = asyncio.create_task(self._write_pending(), name="ingest-metadata-writer")

    async def _write_pending(self) -> None:
        begin_batch = getattr(self._storage, "begin_batch", None) or nullcontext
        while self._pending_refresh_by_node or self._pending_environment_by_node:
            node_id = next(iter(self._pending_refresh_by_node or self._pending_environment_by_node))
            taken = False
            try:
                # One batch per node, so one bad row cannot roll back another node's.
                async with begin_batch():
                    refresh = self._pending_refresh_by_node.pop(node_id, None)
                    environment_sample = self._pending_environment_by_node.pop(node_id, None)
                    taken = True
                    if refresh is not None:
                        await self._storage.upsert_node(
                            spec=refresh.spec,
                            last_seen_ns=refresh.last_seen_ns,
                            position_geo=refresh.position_geo,
                        )
                    if environment_sample is not None:
                        await insert_environment_sample(self._storage, environment_sample)
            except Exception as exc:  # noqa: BLE001 - the writer must outlive any storage error
                self._failed_writes += 1
                if not taken:
                    # The batch never opened; keeping the entry would spin on it.
                    self.discard_node(node_id)
                _logger.warning("Background metadata write failed for node %s: %s", node_id, exc, exc_info=True)
