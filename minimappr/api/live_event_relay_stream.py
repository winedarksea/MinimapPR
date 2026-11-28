"""SSE wire format + ingest-process endpoint for the ingest→API live event relay.

Lives under ``/api/v1/ingest`` so the ingest process's route guard
(``_INGEST_PATH_PREFIXES``) already serves it. The endpoint answers 404 unless
the outbox is bound at ``app.state.live_event_relay_outbox``, so including the
router in every role is harmless.

Frames (one SSE event each, blank-line terminated):
- ``event: relay_hello`` — first frame; ``{"instance_id", "cursor_sequence"}``.
- default ``message`` with ``id: <instance_id>:<sequence>`` — one live event.
- ``event: relay_gap`` — ``{"missed_event_count"}`` when the reader fell behind the ring.
- ``: keepalive`` comment — idle heartbeat.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from minimappr.api.live_event_relay import LiveEventRelayOutbox

logger = logging.getLogger(__name__)

LIVE_EVENT_RELAY_STREAM_PATH = "/api/v1/ingest/live-events/stream"
LIVE_EVENT_RELAY_STATUS_PATH = "/api/v1/ingest/live-events/status"
LIVE_EVENT_RELAY_OUTBOX_STATE_ATTRIBUTE = "live_event_relay_outbox"
RELAY_HELLO_SSE_EVENT = "relay_hello"
RELAY_GAP_SSE_EVENT = "relay_gap"
_KEEPALIVE_FRAME = ": keepalive\n\n"
_UNSERIALIZABLE_LOG_EVERY = 100

live_event_relay_router = APIRouter()


def encode_sse_frame(*, data: str, event_name: str | None = None, event_id: str | None = None) -> str:
    lines = []
    if event_name:
        lines.append(f"event: {event_name}")
    if event_id:
        lines.append(f"id: {event_id}")
    # json.dumps never emits raw newlines, but split defensively so a payload
    # can never terminate its own frame early.
    lines.extend(f"data: {line}" for line in data.split("\n"))
    return "\n".join(lines) + "\n\n"


def format_relay_event_id(instance_id: str, sequence: int) -> str:
    return f"{instance_id}:{sequence}"


def parse_relay_event_id(event_id: str) -> tuple[str, int] | None:
    instance_id, separator, sequence_text = event_id.rpartition(":")
    if not separator or not instance_id:
        return None
    try:
        return instance_id, int(sequence_text)
    except ValueError:
        return None


@dataclass(slots=True)
class ServerSentEvent:
    event_name: str = "message"
    event_id: str | None = None
    data: str = ""


@dataclass(slots=True)
class ServerSentEventLineParser:
    """Incremental SSE line parser (subset used by the relay: event/id/data/comments)."""

    _event_name: str = "message"
    _event_id: str | None = None
    _data_lines: list[str] = field(default_factory=list)

    def feed_line(self, line: str) -> ServerSentEvent | None:
        line = line.rstrip("\r")
        if line == "":
            if not self._data_lines:
                self._event_name, self._event_id = "message", None
                return None
            completed = ServerSentEvent(
                event_name=self._event_name, event_id=self._event_id, data="\n".join(self._data_lines)
            )
            self._event_name, self._event_id, self._data_lines = "message", None, []
            return completed
        if line.startswith(":"):
            return None
        field_name, separator, field_value = line.partition(":")
        if not separator:
            return None
        if field_value.startswith(" "):
            field_value = field_value[1:]
        if field_name == "data":
            self._data_lines.append(field_value)
        elif field_name == "event":
            self._event_name = field_value or "message"
        elif field_name == "id":
            self._event_id = field_value or None
        return None


async def iterate_live_event_relay_frames(
    outbox: LiveEventRelayOutbox,
    *,
    client_instance_id: str | None,
    client_after_sequence: int | None,
) -> AsyncIterator[str]:
    """Yield SSE frames for one reader until the client disconnects (cancellation)."""
    config = outbox.config
    cursor_sequence = outbox.resolve_start_cursor(
        client_instance_id=client_instance_id, client_after_sequence=client_after_sequence
    )
    unserializable_event_count = 0
    outbox.active_reader_count += 1
    try:
        yield encode_sse_frame(
            event_name=RELAY_HELLO_SSE_EVENT,
            data=json.dumps({"instance_id": outbox.instance_id, "cursor_sequence": cursor_sequence}),
        )
        while True:
            wake_event = outbox.reader_wake_event()
            read_result = outbox.read_after(cursor_sequence)
            if read_result.missed_event_count:
                yield encode_sse_frame(
                    event_name=RELAY_GAP_SSE_EVENT,
                    data=json.dumps({"missed_event_count": read_result.missed_event_count}),
                )
            for entry in read_result.entries:
                try:
                    # Same serializer settings as LiveEventHub.broadcast.
                    data = json.dumps(entry.event, separators=(",", ":"), ensure_ascii=False)
                except (TypeError, ValueError):
                    unserializable_event_count += 1
                    if unserializable_event_count == 1 or unserializable_event_count % _UNSERIALIZABLE_LOG_EVERY == 0:
                        logger.warning(
                            "live event relay skipped unserializable %s event (%d total)",
                            entry.event.get("type"),
                            unserializable_event_count,
                            exc_info=True,
                        )
                    continue
                yield encode_sse_frame(
                    data=data, event_id=format_relay_event_id(outbox.instance_id, entry.sequence)
                )
            cursor_sequence = read_result.next_cursor_sequence
            if read_result.entries:
                continue  # Drain a backlog before sleeping.
            try:
                await asyncio.wait_for(wake_event.wait(), timeout=config.stream_keepalive_interval_seconds)
            except asyncio.TimeoutError:
                yield _KEEPALIVE_FRAME
    finally:
        outbox.active_reader_count -= 1


def _bound_outbox(request: Request) -> LiveEventRelayOutbox:
    outbox = getattr(request.app.state, LIVE_EVENT_RELAY_OUTBOX_STATE_ATTRIBUTE, None)
    if outbox is None:
        raise HTTPException(status_code=404, detail="Live event relay is not running in this process")
    return outbox


@live_event_relay_router.get(LIVE_EVENT_RELAY_STREAM_PATH)
async def live_event_relay_stream(
    request: Request,
    instance_id: str | None = Query(default=None),
    after_sequence: int | None = Query(default=None, ge=0),
) -> StreamingResponse:
    outbox = _bound_outbox(request)
    return StreamingResponse(
        iterate_live_event_relay_frames(
            outbox, client_instance_id=instance_id, client_after_sequence=after_sequence
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@live_event_relay_router.get(LIVE_EVENT_RELAY_STATUS_PATH)
async def live_event_relay_status(request: Request) -> dict[str, Any]:
    return _bound_outbox(request).snapshot()
