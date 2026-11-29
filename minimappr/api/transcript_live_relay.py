"""Split-process live relay: transcripts written by the ingest process -> api-role WebSocket clients.

In ``process_role=api`` the speech pipeline (and ``FusionNode._on_transcript``,
which broadcasts the live ``transcript`` event) runs in the ingest process,
whose live hub has no WebSocket clients. Like ``main._api_live_db_poll_loop``
does for detections and tracks, this relay polls the shared SQLite DB from the
api process and re-broadcasts each new row on the api live hub with the exact
payload the combined role emits.

Exactly-once:
- cursor = ``transcripts.rowid`` (commit order, see
  ``storage/transcript_relay_queries``); each tick drains every row past it;
- a bounded memory of broadcast ids drops a row seen twice (rowid regression
  rescans, restarted cursor);
- rowid regression (``MAX(rowid)`` below the cursor: the newest rows were
  deleted and SQLite reuses ``max + 1``) rewinds the cursor to 0 and relies on
  the id memory to skip rows already sent. Residual gap: if more rows than the
  old cursor are inserted between the deletion and the next tick, the reused
  rowids up to the old cursor are missed. Retention deletes the oldest rows,
  so this needs every transcript expired and a burst within one poll period.
- the relay starts at the current ``MAX(rowid)``: history is served by the
  REST routes, not replayed onto the socket.

Run it ONLY in the api role (the combined role broadcasts directly). Hook:
``start_transcript_live_relay(app)`` after the api-only runtime services start
and ``await stop_transcript_live_relay(app)`` before storage closes.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from minimappr.api.transcript_row_views import transcript_record_from_row
from minimappr.storage.transcript_relay_queries import list_transcripts_after_rowid, max_transcript_rowid

logger = logging.getLogger(__name__)

LiveBroadcast = Callable[[dict], Awaitable[None]]
TRANSCRIPT_LIVE_RELAY_STATE_ATTRIBUTE = "transcript_live_relay"


@dataclass(frozen=True, slots=True)
class TranscriptLiveRelayConfig:
    # Poll period; transcripts are seconds-scale events, 1 s keeps UI latency low at one indexed query.
    poll_interval_seconds: float = 1.0
    # Rows fetched per query; a tick keeps fetching until a short page, so this bounds memory, not throughput.
    max_rows_per_query: int = 200
    # Broadcast ids remembered for dedupe; covers far more rows than one regression rescan returns.
    remembered_transcript_id_capacity: int = 4096
    # Seconds to wait for the poll task to exit on stop.
    stop_timeout_seconds: float = 5.0


class TranscriptLiveRelay:
    """Poll ``transcripts`` by rowid and broadcast each new row once."""

    def __init__(self, *, storage, broadcast: LiveBroadcast, config: TranscriptLiveRelayConfig | None = None) -> None:
        self._storage = storage
        self._broadcast = broadcast
        self._config = config or TranscriptLiveRelayConfig()
        self._cursor_rowid: int | None = None
        self._broadcast_ids: OrderedDict[str, None] = OrderedDict()
        self._task: asyncio.Task | None = None
        self._broadcast_count = 0
        self._duplicate_skip_count = 0
        self._rowid_regression_count = 0
        self._poll_error_count = 0
        self._decode_error_count = 0

    async def initialize_cursor(self) -> None:
        """Start after the newest existing row (history is not replayed)."""
        self._cursor_rowid = await max_transcript_rowid(self._storage)

    async def poll_once(self) -> int:
        """Drain every row committed past the cursor; returns rows broadcast this call."""
        if self._cursor_rowid is None:
            await self.initialize_cursor()
        await self._rewind_cursor_on_rowid_regression()
        broadcast_this_call = 0
        while True:
            rows = await list_transcripts_after_rowid(
                self._storage, after_rowid=self._cursor_rowid, limit=self._config.max_rows_per_query
            )
            for row in rows:
                broadcast_this_call += await self._relay_row(row)
                self._cursor_rowid = int(row["relay_rowid"])
            if len(rows) < self._config.max_rows_per_query:
                return broadcast_this_call

    async def _rewind_cursor_on_rowid_regression(self) -> None:
        newest_rowid = await max_transcript_rowid(self._storage)
        if newest_rowid < self._cursor_rowid:
            self._rowid_regression_count += 1
            logger.info(
                "transcript relay: rowid regressed (max %d < cursor %d); rescanning with id dedupe",
                newest_rowid,
                self._cursor_rowid,
            )
            self._cursor_rowid = 0

    async def _relay_row(self, row: dict) -> int:
        transcript_id = str(row["id"])
        if transcript_id in self._broadcast_ids:
            self._duplicate_skip_count += 1
            return 0
        try:
            record = transcript_record_from_row(row)
        except (ValueError, TypeError):
            # A malformed row would otherwise wedge the cursor forever; skip it, counted and logged.
            self._decode_error_count += 1
            logger.warning("transcript relay: cannot decode row %s; skipped", transcript_id, exc_info=True)
            return 0
        await self._broadcast(
            {
                "type": "transcript",
                "event_type": "transcript",
                "transcript": record.model_dump(mode="json"),
                "server_time_ns": time.time_ns(),
            }
        )
        self._remember_broadcast_id(transcript_id)
        self._broadcast_count += 1
        return 1

    def _remember_broadcast_id(self, transcript_id: str) -> None:
        self._broadcast_ids[transcript_id] = None
        while len(self._broadcast_ids) > self._config.remembered_transcript_id_capacity:
            self._broadcast_ids.popitem(last=False)

    async def _run(self) -> None:
        while True:
            try:
                await self.poll_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - the relay must outlive transient DB errors
                self._poll_error_count += 1
                logger.exception("transcript relay poll failed (%d total)", self._poll_error_count)
            await asyncio.sleep(self._config.poll_interval_seconds)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run(), name="transcript_live_relay")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, asyncio.TimeoutError):
            await asyncio.wait_for(task, timeout=self._config.stop_timeout_seconds)

    def stats(self) -> dict[str, Any]:
        return {
            "running": self._task is not None and not self._task.done(),
            "cursor_rowid": self._cursor_rowid,
            "broadcast_count": self._broadcast_count,
            "duplicate_skip_count": self._duplicate_skip_count,
            "rowid_regression_count": self._rowid_regression_count,
            "poll_error_count": self._poll_error_count,
            "decode_error_count": self._decode_error_count,
        }


def start_transcript_live_relay(app, config: TranscriptLiveRelayConfig | None = None) -> TranscriptLiveRelay:
    """Build the relay from ``app.state.storage`` / ``app.state.live_hub`` and start it (api role only)."""
    relay = TranscriptLiveRelay(storage=app.state.storage, broadcast=app.state.live_hub.broadcast, config=config)
    relay.start()
    setattr(app.state, TRANSCRIPT_LIVE_RELAY_STATE_ATTRIBUTE, relay)
    return relay


async def stop_transcript_live_relay(app) -> None:
    relay = getattr(app.state, TRANSCRIPT_LIVE_RELAY_STATE_ATTRIBUTE, None)
    if relay is None:
        return
    await relay.stop()
    setattr(app.state, TRANSCRIPT_LIVE_RELAY_STATE_ATTRIBUTE, None)
