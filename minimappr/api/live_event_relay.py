"""Ingest→API live event relay for split-process mode (``process_role`` ingest/api).

In split mode the browser only talks to the API process, but tracks,
detections, alerts and entity events are produced by ``FusionNode`` in the
ingest process. The API process used to learn about them only by polling
SQLite, so anything never stored (provisional / live-only tracks) could not
cross. This relay forwards them over the channel split mode already uses for
API→ingest traffic: plain HTTP to ``settings.ingest_base_url``. The API process
opens a long-lived SSE stream (same pattern as ``IngestStreamConsumer`` reading
the Rust sidecar) and republishes each event on its own ``LiveEventHub``.

Ingest side (this module): ``LiveEventRelayOutbox`` — a bounded ring of
``(sequence, event)``. ``publish(event)`` is synchronous, O(1), never blocks and
never raises, so it is safe as a ``LiveEventHub`` subscriber on the fusion hot
path. When full, the oldest entry is overwritten (``ring_evicted_event_count``).
Sequence numbers + a per-process ``instance_id`` let a reconnecting API client
resume without duplicates and detect both gaps and ingest restarts.

API side: ``minimappr.api.live_event_relay_client.LiveEventRelayClient``.
Wire format: ``minimappr.api.live_event_relay_stream``.

Combined mode: ``ingest_process_should_run_live_event_relay`` and
``api_process_should_run_live_event_relay`` both return False, so nothing is
built and behaviour is unchanged. Gated by ``live_track_publishing_enabled``
(read once at startup; a runtime PATCH needs a restart to take effect).
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)

LiveEventSink = Callable[[dict], None]
"""Synchronous, non-blocking, non-raising event sink (``LiveEventHub`` subscriber contract)."""

LIVE_EVENT_RELAY_HUB_SUBSCRIBER_NAME = "ingest_to_api_live_event_relay"

DEFAULT_RELAYED_LIVE_EVENT_TYPES: frozenset[str] = frozenset(
    {
        # Wave 3A live track publisher (minimappr/api/live_track_event_shapes.py).
        "track_update",
        "track_removed",
        # FusionNode._process_rules_and_delivery payload; same shape combined mode sends.
        "detection",
        # WebsocketRuleActionHandler flat alert payload.
        "alert",
        # Field Mode W3-entity updates (entity_routes.py says they ride /ws/live).
        "entity",
    }
)


@dataclass(frozen=True, slots=True)
class LiveEventRelayConfig:
    """Operational constants for both relay ends (AGENTS.md: no magic numbers)."""

    # Ring size: ~a few seconds of solve-rate track updates for dozens of tracks.
    outbox_capacity_events: int = 2048
    relayed_event_types: frozenset[str] = DEFAULT_RELAYED_LIVE_EVENT_TYPES
    # SSE comment heartbeat; lets the client's read timeout detect a dead ingest.
    stream_keepalive_interval_seconds: float = 5.0
    stream_max_batch_events: int = 256
    # On (re)connect, skip retained events older than this: a live map gains
    # nothing from a burst of stale positions, and the next solve republishes.
    reconnect_replay_max_age_seconds: float = 5.0
    client_connect_timeout_seconds: float = 2.0
    # Must exceed the keepalive interval or a healthy idle stream would time out.
    client_read_timeout_seconds: float = 15.0
    client_initial_reconnect_backoff_seconds: float = 0.25
    client_max_reconnect_backoff_seconds: float = 5.0
    # A session resets the reconnect backoff only once it proved stable: it
    # delivered a frame after the handshake, or stayed up this long. A stream
    # that dies right after its hello (crash-looping ingest) keeps backing off.
    client_stable_session_min_seconds: float = 10.0

    def __post_init__(self) -> None:
        if self.outbox_capacity_events < 1:
            raise ValueError("outbox_capacity_events must be >= 1")
        if self.stream_max_batch_events < 1:
            raise ValueError("stream_max_batch_events must be >= 1")
        if self.stream_keepalive_interval_seconds <= 0.0:
            raise ValueError("stream_keepalive_interval_seconds must be > 0")
        if self.reconnect_replay_max_age_seconds < 0.0:
            raise ValueError("reconnect_replay_max_age_seconds must be >= 0")
        if self.client_read_timeout_seconds <= self.stream_keepalive_interval_seconds:
            raise ValueError("client_read_timeout_seconds must exceed stream_keepalive_interval_seconds")
        if self.client_connect_timeout_seconds <= 0.0:
            raise ValueError("client_connect_timeout_seconds must be > 0")
        if not 0.0 < self.client_initial_reconnect_backoff_seconds <= self.client_max_reconnect_backoff_seconds:
            raise ValueError("reconnect backoff must satisfy 0 < initial <= max")
        if self.client_stable_session_min_seconds < 0.0:
            raise ValueError("client_stable_session_min_seconds must be >= 0")


def ingest_process_should_run_live_event_relay(settings: Any) -> bool:
    """The ingest process of a split deployment hosts the outbox + stream endpoint."""
    return settings.process_role == "ingest" and bool(settings.live_track_publishing_enabled)


def api_process_should_run_live_event_relay(settings: Any) -> bool:
    """The API process consumes the stream only when a Python ingest worker exists.

    ``process_role=ingest`` is Python-only (Settings validation), so an API
    process with the Rust backend has no Python ingest peer to connect to.
    """
    return (
        settings.process_role == "api"
        and settings.ingest_backend == "python"
        and settings.ingest_port != settings.port
        and bool(settings.live_track_publishing_enabled)
    )


@dataclass(slots=True)
class LiveEventRelayOutboxEntry:
    sequence: int
    published_monotonic_seconds: float
    event: dict


@dataclass(slots=True)
class LiveEventRelayReadResult:
    entries: list[LiveEventRelayOutboxEntry] = field(default_factory=list)
    # Events the reader wanted but that were evicted before it read them.
    missed_event_count: int = 0
    next_cursor_sequence: int = 0


class LiveEventRelayOutbox:
    """Bounded multi-reader ring of live events, written by ``publish``.

    Thread-safe: ``publish`` may be called from any thread; readers run on the
    event loop that serves the SSE stream and are woken via that loop.
    """

    def __init__(
        self,
        config: LiveEventRelayConfig | None = None,
        *,
        monotonic_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config or LiveEventRelayConfig()
        self._monotonic_clock = monotonic_clock
        self.instance_id = uuid.uuid4().hex
        self._ring: deque[LiveEventRelayOutboxEntry] = deque(maxlen=self._config.outbox_capacity_events)
        self._lock = threading.Lock()
        self._last_sequence = 0
        self._wake_event = asyncio.Event()
        self._reader_loop: asyncio.AbstractEventLoop | None = None
        self.published_event_count = 0
        self.filtered_event_count = 0
        self.ring_evicted_event_count = 0
        self.reader_missed_event_count = 0
        self.active_reader_count = 0

    @property
    def config(self) -> LiveEventRelayConfig:
        return self._config

    def publish(self, event: dict) -> None:
        """Ingest-side entry point; matches ``LiveEventSink``.

        Accepts any live payload; only types in ``relayed_event_types`` are kept.
        Never blocks or raises (hot-path contract of ``LiveEventHub.subscribe``).
        """
        event_type = event.get("type") if isinstance(event, dict) else None
        if event_type not in self._config.relayed_event_types:
            self.filtered_event_count += 1
            return
        with self._lock:
            if len(self._ring) == self._ring.maxlen:
                self.ring_evicted_event_count += 1
            self._last_sequence += 1
            self._ring.append(
                LiveEventRelayOutboxEntry(
                    sequence=self._last_sequence,
                    published_monotonic_seconds=self._monotonic_clock(),
                    event=event,
                )
            )
            self.published_event_count += 1
        self._wake_readers()

    def attach_to_live_hub(self, live_hub: Any) -> Callable[[], None]:
        """Tee every ingest-process hub broadcast into the outbox; returns unsubscribe."""
        return live_hub.subscribe(LIVE_EVENT_RELAY_HUB_SUBSCRIBER_NAME, self.publish)

    def _wake_readers(self) -> None:
        loop = self._reader_loop
        if loop is None:
            return  # No reader has ever attached; nothing is waiting.
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is loop:
            self._swap_and_set_wake_event()
            return
        try:
            loop.call_soon_threadsafe(self._swap_and_set_wake_event)
        except RuntimeError:
            pass  # Reader loop closed; readers are gone with it.

    def _swap_and_set_wake_event(self) -> None:
        # Swap-then-set wakes every reader holding the old event and gives later
        # readers a fresh one, without a Condition lock on the publish path.
        previous_wake_event = self._wake_event
        self._wake_event = asyncio.Event()
        previous_wake_event.set()

    def reader_wake_event(self) -> asyncio.Event:
        """Take this BEFORE ``read_after`` so a publish in between is not lost."""
        running_loop = asyncio.get_running_loop()
        if running_loop is not self._reader_loop:
            # An asyncio.Event binds to the first loop that waits on it; a new
            # serving loop (server restart, tests) needs a fresh one.
            self._reader_loop = running_loop
            self._wake_event = asyncio.Event()
        return self._wake_event

    def resolve_start_cursor(self, *, client_instance_id: str | None, client_after_sequence: int | None) -> int:
        """Return the sequence a (re)connecting reader has already seen.

        Same instance + cursor: resume exactly there (gaps are reported by
        ``read_after``). New/unknown instance (first connect or ingest restart):
        start at the oldest retained event young enough to still be live.
        """
        with self._lock:
            if client_instance_id == self.instance_id and client_after_sequence is not None:
                return max(0, min(int(client_after_sequence), self._last_sequence))
            oldest_live_seconds = self._monotonic_clock() - self._config.reconnect_replay_max_age_seconds
            for entry in self._ring:
                if entry.published_monotonic_seconds >= oldest_live_seconds:
                    return entry.sequence - 1
            return self._last_sequence

    def read_after(self, cursor_sequence: int, *, max_events: int | None = None) -> LiveEventRelayReadResult:
        limit = max_events or self._config.stream_max_batch_events
        with self._lock:
            if not self._ring or cursor_sequence >= self._last_sequence:
                return LiveEventRelayReadResult(next_cursor_sequence=cursor_sequence)
            oldest_sequence = self._ring[0].sequence
            missed_event_count = max(0, oldest_sequence - cursor_sequence - 1)
            start_index = max(0, cursor_sequence + 1 - oldest_sequence)
            entries = [self._ring[index] for index in range(start_index, min(len(self._ring), start_index + limit))]
            if missed_event_count:
                self.reader_missed_event_count += missed_event_count
        return LiveEventRelayReadResult(
            entries=entries,
            missed_event_count=missed_event_count,
            next_cursor_sequence=entries[-1].sequence if entries else cursor_sequence,
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            retained = len(self._ring)
            last_sequence = self._last_sequence
        return {
            "instance_id": self.instance_id,
            "last_sequence": last_sequence,
            "retained_event_count": retained,
            "capacity_events": self._config.outbox_capacity_events,
            "published_event_count": self.published_event_count,
            "filtered_event_count": self.filtered_event_count,
            "ring_evicted_event_count": self.ring_evicted_event_count,
            "reader_missed_event_count": self.reader_missed_event_count,
            "active_reader_count": self.active_reader_count,
        }
