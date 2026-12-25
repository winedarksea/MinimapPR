"""Saves what ``AudioLossTracker`` finds: a record per long gap, totals for every gap.

``observe`` only updates memory. One background task judges, once a second, which
gaps are final, looks up whether this server was stalled at the time, and writes.

A failed write is kept and tried again: storage tends to be blocked exactly when
audio is lost. What can wait is bounded by the record limit per node and day;
past it an outage still counts in the daily totals.
"""

from __future__ import annotations

import asyncio
import logging
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from minimappr.core.audio_loss_events import (
    NANOSECONDS_PER_SECOND,
    LossEvent,
    LossSettled,
    LossWindow,
    OutageStarted,
    OutageWithdrawn,
    PositionSource,
    StreamPosition,
)
from minimappr.core.audio_loss_tracker import AudioLossTracker, AudioLossTrackerConfig
from minimappr.core.event_loop_stall_monitor import EventLoopStallMonitor
from minimappr.core.ingest_health import node_link_snapshot
from minimappr.storage.audio_outage_store import (
    NANOSECONDS_PER_DAY,
    AudioLossChanges,
    AudioLossTotals,
    AudioOutageRow,
)

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AudioOutageRecorderConfig:
    tracker: AudioLossTrackerConfig = field(default_factory=AudioLossTrackerConfig)
    # A link that drops every few seconds must not fill the database.
    records_per_node_per_day: int = 200
    sweep_interval_seconds: float = 1.0
    # A lossy link loses frames all the time; records are written at once, totals this often.
    totals_write_interval_seconds: float = 60.0


class AudioOutageRecorder:
    def __init__(
        self,
        storage: Any,
        config: AudioOutageRecorderConfig | None = None,
        *,
        monotonic_seconds: Callable[[], float] = time.monotonic,
        wall_clock_ns: Callable[[], int] = time.time_ns,
    ) -> None:
        self._storage = storage
        self._config = config or AudioOutageRecorderConfig()
        self._monotonic_seconds = monotonic_seconds
        self._wall_clock_ns = wall_clock_ns
        self._tracker = AudioLossTracker(self._config.tracker, monotonic_seconds=monotonic_seconds)
        self._stall_monitor: EventLoopStallMonitor | None = None
        self._pending_by_node: dict[str, AudioLossChanges] = {}
        # Outages with a row, saved or waiting, that will change once more.
        self._open_record_ids: set[str] = set()
        self._records_today_by_node: dict[str, tuple[int, int]] = {}
        self._totals_written_seconds = monotonic_seconds()
        self._failed_writes = 0
        self._last_write_failed = False
        self._stop_requested = asyncio.Event()
        self._sweep_task: asyncio.Task[None] | None = None
        self.observe = self._tracker.observe

    def set_event_loop_stall_monitor(self, monitor: EventLoopStallMonitor) -> None:
        self._stall_monitor = monitor

    def snapshot(self) -> dict[str, int]:
        return {"nodes_with_unsaved_changes": len(self._pending_by_node), "failed_writes": self._failed_writes}

    def forget_node(self, node_id: str) -> None:
        """The node's row, and with it its records, was deleted."""
        self._tracker.forget_node(node_id)
        self._pending_by_node.pop(node_id, None)
        self._records_today_by_node.pop(node_id, None)

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        if self._sweep_task is not None or not hasattr(self._storage, "save_audio_loss_changes"):
            return
        try:
            await self._resume_open_outages()
        except Exception:  # noqa: BLE001 - records must not keep the server from starting
            _logger.exception("Could not read the open audio outages; they stay open")
        self._stop_requested.clear()
        self._sweep_task = asyncio.create_task(self._sweep_until_stopped(), name="audio-outage-recorder")

    async def stop(self, timeout_seconds: float) -> bool:
        """Save everything, with each live stream left as an open outage. False: gave up."""
        task, self._sweep_task = self._sweep_task, None
        if task is None:
            return True
        # Asked rather than cancelled: a commit cut off half-way might be counted twice.
        self._stop_requested.set()
        try:
            async with asyncio.timeout(timeout_seconds):
                await task
                for event in self._tracker.collect_at_shutdown():
                    self._apply(event)
                while True:
                    await self._write_pending(include_totals=True)
                    if not self._pending_by_node:
                        return True
                    await asyncio.sleep(self._config.sweep_interval_seconds)
        except TimeoutError:
            _logger.warning(
                "Storage stayed blocked for %.1f s; dropped the audio loss records of %d node(s)",
                timeout_seconds,
                len(self._pending_by_node),
            )
            return False

    async def _sweep_until_stopped(self) -> None:
        while not self._stop_requested.is_set():
            try:
                await asyncio.wait_for(self._stop_requested.wait(), self._config.sweep_interval_seconds)
            except TimeoutError:
                pass
            try:
                await self.sweep()
            except Exception:  # noqa: BLE001 - one bad event must not end the recording
                _logger.exception("Audio outage sweep failed")

    async def sweep(self) -> None:
        for event in self._tracker.collect():
            self._apply(event)
        now = self._monotonic_seconds()
        totals_due = now - self._totals_written_seconds >= self._config.totals_write_interval_seconds
        if totals_due:
            self._totals_written_seconds = now
        await self._write_pending(include_totals=totals_due)

    # -- from events to rows ------------------------------------------------

    def _apply(self, event: LossEvent) -> None:
        if isinstance(event, LossSettled):
            self._apply_settled_loss(event)
        elif isinstance(event, OutageStarted):
            if self._may_record(event.node_id, event.window.server_start_ns):
                self._open_record_ids.add(event.outage_id)
                self._pending(event.node_id).outages[event.outage_id] = _open_row(event)
        elif isinstance(event, OutageWithdrawn) and event.outage_id in self._open_record_ids:
            self._open_record_ids.discard(event.outage_id)
            self._pending(event.node_id).outages[event.outage_id] = None

    def _apply_settled_loss(self, event: LossSettled) -> None:
        window = event.window
        if event.lost_seconds is not None:
            for day_start_ns, fraction in _fractions_by_day(window.server_start_ns, window.server_end_ns):
                self._totals(event.node_id, day_start_ns).lost_seconds += event.lost_seconds * fraction
        totals = self._totals(event.node_id, _day_start_ns(window.server_start_ns))
        if not event.is_outage:
            totals.short_gap_count += 1
            totals.short_gap_lost_seconds += event.lost_seconds or 0.0
            return
        totals.outage_count += 1
        if event.lost_seconds is None:
            totals.outages_with_unknown_loss += 1
        if event.outage_id in self._open_record_ids:
            self._open_record_ids.discard(event.outage_id)
        elif not self._may_record(event.node_id, window.server_start_ns):
            totals.outages_without_record += 1
            return
        row = self._ended_row(event)
        self._pending(event.node_id).outages[event.outage_id] = row
        _logger.warning(
            "Audio outage on node %s: %s lost, uploads paused %.1f s, longest server stall %s%s",
            event.node_id,
            _seconds_text(row.lost_seconds),
            window.duration_seconds(),
            _seconds_text(row.server_longest_stall_seconds),
            ", server was stopped" if row.server_was_stopped else ", node restarted" if row.node_restarted else "",
        )

    def _ended_row(self, event: LossSettled) -> AudioOutageRow:
        window = event.window
        stalls = None
        if self._stall_monitor is not None and window.monotonic_end_seconds is not None:
            stalls = self._stall_monitor.stalls_between(window.monotonic_start_seconds, window.monotonic_end_seconds)
        return AudioOutageRow(
            id=event.outage_id,
            node_id=event.node_id,
            server_start_ns=window.server_start_ns,
            server_end_ns=window.server_end_ns,
            capture_start_ns=window.capture_start_ns,
            capture_end_ns=window.capture_end_ns,
            lost_seconds=event.lost_seconds,
            lost_frames=event.lost_frames,
            node_restarted=event.node_restarted,
            server_was_stopped=event.server_was_stopped,
            server_longest_stall_seconds=None if stalls is None else stalls.longest_seconds,
            server_stalled_seconds=None if stalls is None else stalls.total_seconds,
            node_state_before=node_link_snapshot(window.before_diagnostics),
            node_state_after=node_link_snapshot(window.after_diagnostics),
            resume=None,
            is_open=False,
        )

    def _may_record(self, node_id: str, server_start_ns: int) -> bool:
        day = _day_start_ns(server_start_ns)
        counted_day, count = self._records_today_by_node.get(node_id, (day, 0))
        if counted_day != day:
            count = 0
        if count >= self._config.records_per_node_per_day:
            return False
        self._records_today_by_node[node_id] = (day, count + 1)
        return True

    def _pending(self, node_id: str) -> AudioLossChanges:
        return self._pending_by_node.setdefault(node_id, AudioLossChanges())

    def _totals(self, node_id: str, day_start_ns: int) -> AudioLossTotals:
        return self._pending(node_id).totals_by_day.setdefault(day_start_ns, AudioLossTotals())

    # -- storage ------------------------------------------------------------

    async def _write_pending(self, *, include_totals: bool) -> None:
        for node_id, waiting in list(self._pending_by_node.items()):
            if not waiting.outages and not include_totals:
                continue
            changes = self._pending_by_node.pop(node_id, None)
            if changes is None:
                continue  # Forgotten while another node was being saved.
            try:
                await self._storage.save_audio_loss_changes(node_id, changes)
            except sqlite3.IntegrityError as exc:
                # The node's row was deleted; its records would have gone with it.
                _logger.info("Dropped audio loss records of deleted node %s: %s", node_id, exc)
            except Exception as exc:  # noqa: BLE001 - kept for the next sweep
                self._failed_writes += 1
                self._keep_for_retry(node_id, changes)
                if not self._last_write_failed:
                    _logger.warning("Saving audio loss records failed, will retry: %s", exc)
                self._last_write_failed = True
                return
            self._last_write_failed = False

    def _keep_for_retry(self, node_id: str, changes: AudioLossChanges) -> None:
        newer = self._pending_by_node.get(node_id)
        if newer is not None:
            changes.outages.update(newer.outages)
            for day_start_ns, totals in newer.totals_by_day.items():
                changes.totals_by_day.setdefault(day_start_ns, AudioLossTotals()).add(totals)
        self._pending_by_node[node_id] = changes

    async def _resume_open_outages(self) -> None:
        open_outages = await self._storage.list_open_audio_outages()
        newest_id_by_node = {row.node_id: row.id for row, _ in open_outages}
        window_ns = int(self._config.tracker.late_audio_window_seconds * NANOSECONDS_PER_SECOND)
        for row, node_last_seen_ns in open_outages:
            # Heard from since, by a server that keeps no such records or one that
            # died before it closed this: when the outage ended is unknown.
            end_was_missed = node_last_seen_ns > row.server_start_ns + window_ns
            if row.resume is None or end_was_missed or newest_id_by_node[row.node_id] != row.id:
                row.is_open, row.resume = False, None
                self._pending(row.node_id).outages[row.id] = row
                totals = self._totals(row.node_id, _day_start_ns(row.server_start_ns))
                totals.outage_count += 1
                totals.outages_with_unknown_loss += 1
                continue
            # Whatever began it, this server was away for part of it.
            row.server_was_stopped = True
            self._pending(row.node_id).outages[row.id] = row
            self._open_record_ids.add(row.id)
            self._tracker.resume_outage(self._started_event(row))

    def _started_event(self, row: AudioOutageRow) -> OutageStarted:
        silent_seconds = max(0, self._wall_clock_ns() - row.server_start_ns) / NANOSECONDS_PER_SECOND
        return OutageStarted(
            node_id=row.node_id,
            outage_id=row.id,
            window=LossWindow(
                server_start_ns=row.server_start_ns,
                monotonic_start_seconds=self._monotonic_seconds() - silent_seconds,
                capture_start_ns=row.capture_start_ns,
                before_diagnostics=row.node_state_before,
            ),
            position=StreamPosition(**{**row.resume, "source": PositionSource(row.resume["source"])}),
            server_was_stopped=True,
        )


def _open_row(event: OutageStarted) -> AudioOutageRow:
    position = event.position
    return AudioOutageRow(
        id=event.outage_id,
        node_id=event.node_id,
        server_start_ns=event.window.server_start_ns,
        server_end_ns=None,
        capture_start_ns=event.window.capture_start_ns,
        capture_end_ns=None,
        lost_seconds=None,
        lost_frames=None,
        node_restarted=False,
        server_was_stopped=event.server_was_stopped,
        server_longest_stall_seconds=None,
        server_stalled_seconds=None,
        node_state_before=node_link_snapshot(event.window.before_diagnostics),
        node_state_after=None,
        resume={
            "source": position.source.value,
            "next_position": position.next_position,
            "units_per_second": position.units_per_second,
            "wrap_modulus": position.wrap_modulus,
            "last_sequence": position.last_sequence,
            "boot_session": position.boot_session,
            "boot_id": position.boot_id,
        },
        is_open=True,
    )


def _day_start_ns(time_ns: int) -> int:
    return time_ns - time_ns % NANOSECONDS_PER_DAY


def _fractions_by_day(start_ns: int, end_ns: int | None) -> list[tuple[int, float]]:
    """How a period divides over UTC days, so no day loses more than it has."""
    day = _day_start_ns(start_ns)
    if end_ns is None or end_ns <= day + NANOSECONDS_PER_DAY:
        return [(day, 1.0)]
    fractions = []
    while day < end_ns:
        overlap_ns = min(end_ns, day + NANOSECONDS_PER_DAY) - max(start_ns, day)
        fractions.append((day, overlap_ns / (end_ns - start_ns)))
        day += NANOSECONDS_PER_DAY
    return fractions


def _seconds_text(seconds: float | None) -> str:
    return "unknown" if seconds is None else f"{seconds:.1f} s"
