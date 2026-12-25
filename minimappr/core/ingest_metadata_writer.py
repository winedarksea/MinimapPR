"""Saves ingest metadata (node refreshes, environment entries, BIT reports) off the frame path.

SQLite writes share one lock with housekeeping and detection persistence. A
frame that waits for it stalls the node's upload, and the node buffers under a
second of audio, so a frame only hands its metadata over here and moves on.

Contract:
- One pending refresh and one pending environment entry per node, latest wins.
- BIT reports are distinct events: all are kept, in order, up to a limit. Past it
  the oldest goes, since the newest describe the node's current state.
- At most one task: a long storage block costs history rows, never memory.
- The pending entry is taken only once the write lock is held, so what lands is
  the newest state and ``discard_node`` still works while the writer waits.
- A failed write is logged and dropped. The next refresh carries the full row.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from contextlib import AbstractAsyncContextManager, nullcontext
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

    def __init__(self, storage: StorageBackend, *, pending_bit_report_limit: int = 256) -> None:
        self._storage = storage
        self._pending_bit_report_limit = max(1, pending_bit_report_limit)
        # ``insert_bit_report`` keyword arguments, oldest first.
        self._pending_bit_reports: deque[dict[str, Any]] = deque()
        self._dropped_bit_reports = 0
        self._bit_reports_dropped_since_last_save = 0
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

    def queue_bit_report(self, report: dict[str, Any]) -> None:
        """``report``: the keyword arguments of ``StorageBackend.insert_bit_report``."""
        if len(self._pending_bit_reports) >= self._pending_bit_report_limit:
            self._pending_bit_reports.popleft()
            self._dropped_bit_reports += 1
            self._bit_reports_dropped_since_last_save += 1
            if self._bit_reports_dropped_since_last_save == 1:
                # Only the first: the total is logged once storage writes again.
                _logger.warning(
                    "%d BIT reports are waiting for storage; dropping the oldest from now on",
                    self._pending_bit_report_limit,
                )
        self._pending_bit_reports.append(report)
        self._ensure_writer_running()

    def discard_node(self, node_id: str) -> None:
        """The node's row was deleted: a waiting refresh must not bring it back,
        and its reports went with it."""
        self._pending_refresh_by_node.pop(node_id, None)
        self._pending_environment_by_node.pop(node_id, None)
        self._pending_bit_reports = deque(
            report for report in self._pending_bit_reports if report["node_id"] != node_id
        )

    def snapshot(self) -> dict[str, int]:
        return {
            "pending_nodes": len(self._pending_node_ids()),
            "pending_bit_reports": len(self._pending_bit_reports),
            "dropped_bit_reports": self._dropped_bit_reports,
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
        abandoned_bit_report_count = len(self._pending_bit_reports)
        self._dropped_bit_reports += abandoned_bit_report_count
        self._pending_bit_reports.clear()
        self._pending_refresh_by_node.clear()
        self._pending_environment_by_node.clear()
        task.cancel()
        await asyncio.wait({task}, timeout=timeout_seconds)
        _logger.warning(
            "Storage stayed blocked for %.1f s; dropped the last metadata refresh of %d node(s) and %d BIT report(s)",
            timeout_seconds,
            abandoned_node_count,
            abandoned_bit_report_count,
        )
        return False

    def _pending_node_ids(self) -> set[str]:
        return self._pending_refresh_by_node.keys() | self._pending_environment_by_node.keys()

    def _ensure_writer_running(self) -> None:
        if self._writer_task is None or self._writer_task.done():
            self._writer_task = asyncio.create_task(self._write_pending(), name="ingest-metadata-writer")

    async def _write_pending(self) -> None:
        while True:
            # Node rows first: reports reference them.
            if self._pending_refresh_by_node or self._pending_environment_by_node:
                await self._save_next_node_metadata()
            elif self._pending_bit_reports:
                await self._save_oldest_bit_report()
            else:
                return

    def _open_batch(self) -> AbstractAsyncContextManager[None]:
        return (getattr(self._storage, "begin_batch", None) or nullcontext)()

    async def _save_next_node_metadata(self) -> None:
        node_id = next(iter(self._pending_refresh_by_node or self._pending_environment_by_node))
        taken = False
        try:
            # One batch per node, so one bad row cannot roll back another node's.
            async with self._open_batch():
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
                self._pending_refresh_by_node.pop(node_id, None)
                self._pending_environment_by_node.pop(node_id, None)
            _logger.warning("Background metadata write failed for node %s: %s", node_id, exc, exc_info=True)

    async def _save_oldest_bit_report(self) -> None:
        report = self._pending_bit_reports[0]
        taken = False
        try:
            async with self._open_batch():
                # Re-read: the head may have been dropped while waiting for the lock.
                if not self._pending_bit_reports:
                    return
                report = self._pending_bit_reports.popleft()
                taken = True
                await self._storage.insert_bit_report(**report)
        except Exception as exc:  # noqa: BLE001 - the writer must outlive any storage error
            self._failed_writes += 1
            if not taken and self._pending_bit_reports:
                report = self._pending_bit_reports.popleft()
            _logger.warning(
                "Saving BIT report %s of node %s failed: %s", report["report_id"], report["node_id"], exc, exc_info=True
            )
            return
        if self._bit_reports_dropped_since_last_save:
            _logger.warning(
                "Storage is writing again; %d BIT report(s) were dropped while it was blocked",
                self._bit_reports_dropped_since_last_save,
            )
            self._bit_reports_dropped_since_last_save = 0
