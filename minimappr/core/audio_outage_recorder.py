"""Saves what ``AudioLossTracker`` finds: a record per long gap, totals for every gap.

``observe`` only updates memory. One background task judges, once a second, which
gaps are final, looks up whether this server was stalled at the time, and writes.

A failed write is kept and tried again: storage tends to be blocked exactly when
audio is lost. A record that itself cannot be saved is logged and dropped instead,
or it would hold back all others for good. Records are limited per node and day,
and in how many can wait. Either way an outage still counts in the daily totals.

Every few seconds the task also saves where each stream stands and that the
server is alive. The next start resumes from that, so audio lost to a restart is
counted even when the server was killed.
"""

from __future__ import annotations

import asyncio
import logging
import math
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from minimappr.core.audio_loss_changes_writer import save_or_drop_unsavable
from minimappr.core.audio_loss_events import (
    NANOSECONDS_PER_SECOND,
    LossEvent,
    LossSettled,
    LossWindow,
    OutageStarted,
    OutageWithdrawn,
)
from minimappr.core.audio_loss_stream import NodeStream, restored_stream, saved_stream
from minimappr.core.audio_loss_tracker import AudioLossTracker, AudioLossTrackerConfig
from minimappr.core.event_loop_stall_monitor import EventLoopStallMonitor
from minimappr.core.host_clock import host_boot_id, host_uptime_seconds
from minimappr.core.ingest_health import node_link_snapshot
from minimappr.storage.audio_outage_store import (
    NANOSECONDS_PER_DAY,
    AudioLossChanges,
    AudioLossTotals,
    AudioOutageRow,
    AudioServerRun,
    AudioStreamRow,
)

_logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AudioOutageRecorderConfig:
    tracker: AudioLossTrackerConfig = field(default_factory=AudioLossTrackerConfig)
    # A link that drops every few seconds must not fill the database.
    records_per_node_per_day: int = 200
    # Nor the memory, over all nodes, while the database cannot be written.
    waiting_records_limit: int = 1000
    sweep_interval_seconds: float = 1.0
    # A lossy link loses frames all the time; records are written at once, totals this often.
    totals_write_interval_seconds: float = 60.0
    # Also how much a killed server can overstate the loss of its restart. Each
    # node's own row is refreshed as often.
    streams_save_interval_seconds: float = 5.0
    # Writes are tried again every second, for as long as it takes.
    failed_write_log_interval_seconds: float = 300.0


class AudioOutageRecorder:
    def __init__(
        self,
        storage: Any,
        config: AudioOutageRecorderConfig | None = None,
        *,
        monotonic_seconds: Callable[[], float] = host_uptime_seconds,
        wall_clock_ns: Callable[[], int] = time.time_ns,
        boot_id: Callable[[], str | None] = host_boot_id,
    ) -> None:
        self._storage = storage
        self._config = config or AudioOutageRecorderConfig()
        self._monotonic_seconds = monotonic_seconds
        self._wall_clock_ns = wall_clock_ns
        self._host_boot_id = boot_id()
        self._tracker = AudioLossTracker(self._config.tracker, monotonic_seconds=monotonic_seconds)
        self._stall_monitor: EventLoopStallMonitor | None = None
        self._pending_by_node: dict[str, AudioLossChanges] = {}
        # Outages with a row, saved or waiting, that will change once more.
        self._open_record_ids: set[str] = set()
        self._record_counts_by_node_and_day: dict[tuple[str, int], int] = {}
        # Last audio of each stream as saved, and up to which position; a stream is
        # written when it moved on. The time alone is the same for a whole upload.
        self._saved_audio_by_node: dict[str, tuple[int, int] | None] = {}
        self._streams_saved_seconds = -math.inf
        self._totals_written_seconds = monotonic_seconds()
        self._failed_writes = 0
        self._failed_write_logged_seconds = -math.inf
        self._waiting_limit_logged = False
        self._stop_requested = asyncio.Event()
        self._sweep_task: asyncio.Task[None] | None = None
        self.observe = self._tracker.observe

    def set_event_loop_stall_monitor(self, monitor: EventLoopStallMonitor) -> None:
        self._stall_monitor = monitor

    def snapshot(self) -> dict[str, int]:
        return {
            "nodes_with_unsaved_changes": len(self._pending_by_node),
            "waiting_records": self._waiting_record_count(),
            "failed_writes": self._failed_writes,
        }

    def forget_node(self, node_id: str) -> None:
        """The node's row, and with it its records, was deleted."""
        self._tracker.forget_node(node_id)
        self._pending_by_node.pop(node_id, None)
        self._saved_audio_by_node.pop(node_id, None)

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        if self._sweep_task is not None or not hasattr(self._storage, "save_audio_loss_changes"):
            return
        try:
            await self._resume_streams()
        except Exception:  # noqa: BLE001 - records must not keep the server from starting
            _logger.exception("Could not read the saved audio streams; the loss of this restart is not recorded")
        self._stop_requested.clear()
        self._sweep_task = asyncio.create_task(self._sweep_until_stopped(), name="audio-outage-recorder")

    async def stop(self, timeout_seconds: float) -> bool:
        """Save everything, including where each stream stands. False: gave up."""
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
                    if not self._pending_by_node and await self._save_streams(stopping=True):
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
        if now - self._streams_saved_seconds >= self._config.streams_save_interval_seconds:
            if await self._save_streams(stopping=False):
                self._streams_saved_seconds = now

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
            end_ns = window.server_start_ns + _nanoseconds(_silent_seconds(window) or 0.0)
            for day_start_ns, fraction in _fractions_by_day(window.server_start_ns, end_ns):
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
            "Audio outage on node %s: %s lost, uploads paused %s, longest server stall %s%s",
            event.node_id,
            _seconds_text(row.lost_seconds),
            _seconds_text(row.silent_seconds),
            _seconds_text(row.server_longest_stall_seconds),
            ", began with a server stop" if row.server_was_stopped else ", node restarted" if row.node_restarted else "",
        )

    def _ended_row(self, event: LossSettled) -> AudioOutageRow:
        window = event.window
        stalls = None
        watched = window.server_stopped_ns is None and window.monotonic_end_seconds is not None
        if self._stall_monitor is not None and watched:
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
            silent_seconds=_silent_seconds(window),
            node_restarted=event.node_restarted,
            server_was_stopped=event.server_was_stopped,
            server_stopped_ns=window.server_stopped_ns,
            start_uncertain_seconds=window.start_uncertain_seconds,
            times_uncertain=window.times_uncertain,
            server_longest_stall_seconds=None if stalls is None else stalls.longest_seconds,
            server_stalled_seconds=None if stalls is None else stalls.total_seconds,
            node_state_before=node_link_snapshot(window.before_diagnostics),
            node_state_after=node_link_snapshot(window.after_diagnostics),
            is_open=False,
        )

    def _may_record(self, node_id: str, server_start_ns: int) -> bool:
        key = (node_id, _day_start_ns(server_start_ns))
        counts = self._record_counts_by_node_and_day
        count = counts.get(key, 0)
        if count >= self._config.records_per_node_per_day or self._too_many_waiting():
            return False
        if key not in counts:
            oldest_day = _counted_days_start_ns(self._wall_clock_ns())
            for old_key in [old_key for old_key in counts if old_key[1] < oldest_day]:
                del counts[old_key]
        counts[key] = count + 1
        return True

    def _waiting_record_count(self) -> int:
        return sum(len(changes.outages) for changes in self._pending_by_node.values())

    def _too_many_waiting(self) -> bool:
        if self._waiting_record_count() < self._config.waiting_records_limit:
            return False
        if not self._waiting_limit_logged:
            _logger.warning(
                "%d audio outage records are waiting to be saved; further outages only count in the daily totals",
                self._config.waiting_records_limit,
            )
        self._waiting_limit_logged = True
        return True

    def _pending(self, node_id: str) -> AudioLossChanges:
        return self._pending_by_node.setdefault(node_id, AudioLossChanges())

    def _totals(self, node_id: str, day_start_ns: int) -> AudioLossTotals:
        return self._pending(node_id).totals_by_day.setdefault(day_start_ns, AudioLossTotals())

    # -- storage ------------------------------------------------------------

    async def _write_pending(self, *, include_totals: bool) -> None:
        # One writer at a time, and only it adds changes, so none can be added to
        # an entry while it is being saved: it stays until it is.
        for node_id, changes in list(self._pending_by_node.items()):
            if not changes.outages and not include_totals:
                continue
            try:
                dropped = await save_or_drop_unsavable(self._storage, node_id, changes)
                # An ongoing one gets another chance when it ends.
                self._open_record_ids.difference_update(row.id for row in dropped)
            except sqlite3.IntegrityError as exc:
                # The node's row was deleted; its records would have gone with it.
                _logger.info("Dropped audio loss records of deleted node %s: %s", node_id, exc)
            except Exception as exc:  # noqa: BLE001 - kept for the next sweep
                self._note_failed_write(exc)
                return
            self._pending_by_node.pop(node_id, None)
        self._waiting_limit_logged = False

    async def _save_streams(self, *, stopping: bool) -> bool:
        saved_audio = self._saved_audio_by_node
        streams = self._tracker.streams()
        newest_audio = {node_id: (stream.last_arrival_ns, stream.next_position) for node_id, stream in streams.items()}
        moved = [
            AudioStreamRow(node_id, stream.last_arrival_ns, saved_stream(stream, node_link_snapshot))
            for node_id, stream in streams.items()
            if saved_audio.get(node_id) != newest_audio[node_id]
        ]
        ended = [node_id for node_id in saved_audio if node_id not in streams]
        if not streams and not ended:
            return True
        try:
            await self._storage.save_audio_streams(
                moved,
                ended_node_ids=ended,
                server=AudioServerRun(self._wall_clock_ns(), stopping, self._host_boot_id),
            )
        except Exception as exc:  # noqa: BLE001 - tried again on the next sweep
            self._note_failed_write(exc)
            return False
        for node_id in ended:
            saved_audio.pop(node_id, None)
        saved_audio.update(newest_audio)
        return True

    def _note_failed_write(self, error: Exception) -> None:
        self._failed_writes += 1
        now = self._monotonic_seconds()
        # By time, not by whether the last write failed: streams may save while records do not.
        if now - self._failed_write_logged_seconds < self._config.failed_write_log_interval_seconds:
            return
        self._failed_write_logged_seconds = now
        _logger.warning(
            "Saving audio loss records failed, will retry (%d failures since the start): %r", self._failed_writes, error
        )

    async def _resume_streams(self) -> None:
        now_ns = self._wall_clock_ns()
        counted_since_ns = _counted_days_start_ns(now_ns)
        self._record_counts_by_node_and_day = await self._storage.count_audio_outages_by_day(since_ns=counted_since_ns)
        open_outages = {row.id: row for row in await self._storage.list_open_audio_outages()}
        server = await self._storage.last_audio_server_run()
        same_host_boot = server is not None and server.host_boot_id == self._host_boot_id is not None
        for row in await self._storage.list_audio_streams() if server is not None else ():
            self._saved_audio_by_node[row.node_id] = None
            # Heard from after this server's last sign of life: another one, without
            # these records, ran in between, so what was lost since is unknown.
            unseen_after_ns = server.alive_ns + _nanoseconds(
                self._config.streams_save_interval_seconds + self._config.tracker.late_audio_window_seconds
            )
            if row.node_last_seen_ns > unseen_after_ns:
                continue
            try:
                stream = restored_stream(
                    row.state,
                    clock_offset_seconds=self._clock_offset_seconds(row, now_ns, same_host_boot=same_host_boot),
                )
            except (KeyError, TypeError, ValueError) as exc:
                # Without a stream to go with it, the row is deleted by the next save.
                _logger.warning(
                    "The saved audio stream of node %s is unreadable; what it lost since is not recorded: %r",
                    row.node_id,
                    exc,
                )
                continue
            stream.host_restarted = stream.host_restarted or not same_host_boot
            self._mark_server_stop(stream, server)
            self._resume_outages(row, stream, open_outages)
            self._tracker.resume_stream(row.node_id, stream)
        for outage in open_outages.values():
            # The node came back, but the server died before it could settle this.
            outage.is_open = False
            self._pending(outage.node_id).outages[outage.id] = outage
            totals = self._totals(outage.node_id, _day_start_ns(outage.server_start_ns))
            totals.outage_count += 1
            totals.outages_with_unknown_loss += 1

    def _resume_outages(
        self, row: AudioStreamRow, stream: NodeStream, open_outages: dict[str, AudioOutageRow]
    ) -> None:
        """Takes those out of ``open_outages`` that this stream will settle."""
        for outage in open_outages.values():
            if outage.node_id == row.node_id and outage.server_start_ns == row.last_audio_ns:
                stream.silence_outage_id = outage.id
                outage.server_stopped_ns = stream.server_stopped_ns
                outage.times_uncertain = stream.host_restarted
                self._pending(row.node_id).outages[outage.id] = outage
                break
        for outage_id in [stream.silence_outage_id, *(pause.outage_id for pause in stream.pauses)]:
            if open_outages.pop(outage_id, None) is not None:
                self._open_record_ids.add(outage_id)

    def _clock_offset_seconds(self, row: AudioStreamRow, now_ns: int, *, same_host_boot: bool) -> float:
        """From the saved clock readings to this process's. Only a host restart needs the wall clock."""
        if same_host_boot:
            return 0.0
        silent_seconds = max(0, now_ns - row.last_audio_ns) / NANOSECONDS_PER_SECOND
        return self._monotonic_seconds() - silent_seconds - row.state["last_arrival_monotonic_seconds"]

    def _mark_server_stop(self, stream: NodeStream, server: AudioServerRun) -> None:
        if stream.server_stopped_ns is not None:
            return  # An even earlier stop is already on it.
        stream.server_stopped_ns = server.alive_ns
        was_streaming = server.alive_ns - stream.last_arrival_ns < _nanoseconds(
            self._config.tracker.late_audio_window_seconds
        )
        if was_streaming and not server.stopped_cleanly:
            stream.start_uncertain_seconds = self._config.streams_save_interval_seconds


def _open_row(event: OutageStarted) -> AudioOutageRow:
    return AudioOutageRow(
        id=event.outage_id,
        node_id=event.node_id,
        server_start_ns=event.window.server_start_ns,
        server_end_ns=None,
        capture_start_ns=event.window.capture_start_ns,
        capture_end_ns=None,
        lost_seconds=None,
        lost_frames=None,
        silent_seconds=None,
        node_restarted=False,
        server_was_stopped=event.server_was_stopped,
        server_stopped_ns=event.window.server_stopped_ns,
        start_uncertain_seconds=event.window.start_uncertain_seconds,
        times_uncertain=event.window.times_uncertain,
        server_longest_stall_seconds=None,
        server_stalled_seconds=None,
        node_state_before=node_link_snapshot(event.window.before_diagnostics),
        node_state_after=None,
        is_open=True,
    )


def _silent_seconds(window: LossWindow) -> float | None:
    return None if window.times_uncertain else window.duration_seconds()


def _day_start_ns(time_ns: int) -> int:
    return time_ns - time_ns % NANOSECONDS_PER_DAY


def _counted_days_start_ns(now_ns: int) -> int:
    """Records are counted for yesterday too: an outage over midnight settles today."""
    return _day_start_ns(now_ns) - NANOSECONDS_PER_DAY


def _nanoseconds(seconds: float) -> int:
    return int(seconds * NANOSECONDS_PER_SECOND)


def _fractions_by_day(start_ns: int, end_ns: int) -> list[tuple[int, float]]:
    """How a period divides over UTC days, so no day loses more than it has."""
    day = _day_start_ns(start_ns)
    if end_ns <= day + NANOSECONDS_PER_DAY:
        return [(day, 1.0)]
    fractions = []
    while day < end_ns:
        overlap_ns = min(end_ns, day + NANOSECONDS_PER_DAY) - max(start_ns, day)
        fractions.append((day, overlap_ns / (end_ns - start_ns)))
        day += NANOSECONDS_PER_DAY
    return fractions


def _seconds_text(seconds: float | None) -> str:
    return "unknown" if seconds is None else f"{seconds:.1f} s"
