"""API-process end of the ingest→API live event relay.

Holds one SSE stream open to the ingest process and republishes every relayed
event on the API process's ``LiveEventHub`` (``republish`` is normally
``live_hub.broadcast``). Reconnects with capped exponential backoff and resumes
from its last ``(instance_id, sequence)`` so a dropped connection neither
duplicates nor silently loses events; losses the ingest ring could not cover
arrive as ``relay_gap`` frames and are counted in ``missed_event_count``.
"""

from __future__ import annotations

import asyncio
import contextlib
from http import HTTPStatus
import json
import logging
import time
import urllib.parse
from typing import Any, Awaitable, Callable

import httpx

from minimappr.api.live_event_relay import LiveEventRelayConfig
from minimappr.api.live_event_relay_stream import (
    LIVE_EVENT_RELAY_STREAM_PATH,
    RELAY_GAP_SSE_EVENT,
    RELAY_HELLO_SSE_EVENT,
    ServerSentEvent,
    ServerSentEventLineParser,
    parse_relay_event_id,
)

logger = logging.getLogger(__name__)

LiveEventRepublisher = Callable[[dict], Awaitable[None]]
_REPUBLISH_ERROR_LOG_EVERY = 100


class LiveEventRelayClient:
    def __init__(
        self,
        *,
        ingest_base_url: str,
        republish: LiveEventRepublisher,
        config: LiveEventRelayConfig | None = None,
    ) -> None:
        self._ingest_base_url = ingest_base_url.rstrip("/")
        self._republish = republish
        self._config = config or LiveEventRelayConfig()
        self._task: asyncio.Task | None = None
        self._cursor_instance_id: str | None = None
        self._cursor_sequence: int | None = None
        self.connected = False
        self.successful_connection_count = 0
        self.failed_connection_attempt_count = 0
        self.relayed_event_count = 0
        self.missed_event_count = 0
        self.malformed_event_count = 0
        self.republish_error_count = 0
        self.ingest_restart_count = 0
        self.last_error: str | None = None
        # One warning per streak of 404s, re-armed by a successful handshake.
        self._warned_relay_not_served = False
        # Per attempt, kept on the instance because ``_connect_and_consume``'s
        # return value is lost when the stream raises after the handshake.
        self._handshake_completed_this_attempt = False
        self._handshake_monotonic_s: float | None = None
        self._frame_received_after_handshake = False

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._run_forever(), name="live_event_relay_client")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        self.connected = False

    def stream_url(self) -> str:
        query: dict[str, str] = {}
        if self._cursor_instance_id is not None:
            query["instance_id"] = self._cursor_instance_id
        if self._cursor_sequence is not None:
            query["after_sequence"] = str(self._cursor_sequence)
        suffix = f"?{urllib.parse.urlencode(query)}" if query else ""
        return f"{self._ingest_base_url}{LIVE_EVENT_RELAY_STREAM_PATH}{suffix}"

    async def _run_forever(self) -> None:
        reconnect_backoff_seconds = self._config.client_initial_reconnect_backoff_seconds
        while True:
            self._handshake_completed_this_attempt = False
            self._handshake_monotonic_s = None
            self._frame_received_after_handshake = False
            try:
                await self._connect_and_consume()
                self.last_error = "ingest closed the live event stream"
            except asyncio.CancelledError:
                raise
            except httpx.HTTPStatusError as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                if exc.response.status_code == HTTPStatus.NOT_FOUND and not self._warned_relay_not_served:
                    # This process stopped polling stored detections/tracks for the
                    # relay; a 404 means ingest is not serving it (different
                    # live_track_publishing_enabled, or not restarted after a PATCH),
                    # so live clients get nothing until both processes agree.
                    self._warned_relay_not_served = True
                    logger.warning(
                        "live event relay is not served by ingest (%s): live detections and tracks "
                        "will not reach WebSocket clients until both processes run with "
                        "live_track_publishing_enabled",
                        self.stream_url(),
                    )
            except Exception as exc:  # noqa: BLE001 - any transport failure means reconnect
                self.last_error = f"{type(exc).__name__}: {exc}"
            finally:
                self.connected = False
            hello_received = self._handshake_completed_this_attempt
            if hello_received:
                self._warned_relay_not_served = False
            else:
                self.failed_connection_attempt_count += 1
            session_was_stable = hello_received and self._session_proved_stable()
            if session_was_stable:
                reconnect_backoff_seconds = self._config.client_initial_reconnect_backoff_seconds
            logger.debug(
                "live event relay disconnected (%s); reconnecting in %.2fs",
                self.last_error,
                reconnect_backoff_seconds,
            )
            await asyncio.sleep(reconnect_backoff_seconds)
            if not session_was_stable:
                reconnect_backoff_seconds = min(
                    reconnect_backoff_seconds * 2, self._config.client_max_reconnect_backoff_seconds
                )

    def _session_proved_stable(self) -> bool:
        if self._frame_received_after_handshake:
            return True
        if self._handshake_monotonic_s is None:
            return False
        session_seconds = time.monotonic() - self._handshake_monotonic_s
        return session_seconds >= self._config.client_stable_session_min_seconds

    async def _connect_and_consume(self) -> bool:
        """Consume one connection; returns whether the stream handshake completed."""
        timeout = httpx.Timeout(
            connect=self._config.client_connect_timeout_seconds,
            read=self._config.client_read_timeout_seconds,
            write=self._config.client_connect_timeout_seconds,
            pool=self._config.client_connect_timeout_seconds,
        )
        hello_received = False
        parser = ServerSentEventLineParser()
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "GET", self.stream_url(), headers={"Accept": "text/event-stream"}
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    server_sent_event = parser.feed_line(line)
                    if server_sent_event is None:
                        continue
                    if server_sent_event.event_name == RELAY_HELLO_SSE_EVENT:
                        self._handle_hello(server_sent_event)
                        hello_received = True
                        continue
                    await self._handle_frame(server_sent_event)
        return hello_received

    def _handle_hello(self, server_sent_event: ServerSentEvent) -> None:
        hello = json.loads(server_sent_event.data)
        instance_id = str(hello["instance_id"])
        if self._cursor_instance_id is not None and instance_id != self._cursor_instance_id:
            self.ingest_restart_count += 1
            logger.info("live event relay: ingest process restarted (new relay instance)")
        self._cursor_instance_id = instance_id
        self._cursor_sequence = int(hello["cursor_sequence"])
        self.connected = True
        self.successful_connection_count += 1
        self._handshake_completed_this_attempt = True
        self._handshake_monotonic_s = time.monotonic()

    async def _handle_frame(self, server_sent_event: ServerSentEvent) -> None:
        self._frame_received_after_handshake = True
        if server_sent_event.event_name == RELAY_GAP_SSE_EVENT:
            missed = int(json.loads(server_sent_event.data).get("missed_event_count") or 0)
            self.missed_event_count += missed
            logger.warning("live event relay fell behind the ingest ring; %d events missed", missed)
            return
        if server_sent_event.event_name != "message":
            return
        parsed_event_id = parse_relay_event_id(server_sent_event.event_id or "")
        if parsed_event_id is not None:
            # Advance the cursor before republishing: a republish failure must
            # not cause a replay loop of the same event on reconnect.
            self._cursor_instance_id, self._cursor_sequence = parsed_event_id
        try:
            event = json.loads(server_sent_event.data)
        except json.JSONDecodeError:
            self.malformed_event_count += 1
            return
        if not isinstance(event, dict):
            self.malformed_event_count += 1
            return
        try:
            await self._republish(event)
        except Exception:  # noqa: BLE001 - one bad websocket fan-out must not kill the relay
            self.republish_error_count += 1
            if self.republish_error_count == 1 or self.republish_error_count % _REPUBLISH_ERROR_LOG_EVERY == 0:
                logger.warning(
                    "live event relay republish failed (%d total)", self.republish_error_count, exc_info=True
                )
            return
        self.relayed_event_count += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "ingest_base_url": self._ingest_base_url,
            "cursor_instance_id": self._cursor_instance_id,
            "cursor_sequence": self._cursor_sequence,
            "successful_connection_count": self.successful_connection_count,
            "failed_connection_attempt_count": self.failed_connection_attempt_count,
            "ingest_restart_count": self.ingest_restart_count,
            "relayed_event_count": self.relayed_event_count,
            "missed_event_count": self.missed_event_count,
            "malformed_event_count": self.malformed_event_count,
            "republish_error_count": self.republish_error_count,
            "last_error": self.last_error,
        }
