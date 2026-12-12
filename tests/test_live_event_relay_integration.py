"""Integration: relay across two event loops over real TCP.

The "ingest process" is a uvicorn server on its own thread + event loop serving
the relay router; the "API process" is a ``LiveEventRelayClient`` on the test's
loop republishing into a real ``LiveEventHub``. Covers delivery order,
cross-thread publish, reconnect-resume without duplicates (same outbox), and
ingest restart (new outbox instance).
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI

from minimappr.api.live import LiveEventHub
from minimappr.api.live_event_relay import LiveEventRelayConfig, LiveEventRelayOutbox
from minimappr.api.live_event_relay_client import LiveEventRelayClient
from minimappr.api.live_event_relay_stream import live_event_relay_router

FAST_RELAY_CONFIG = LiveEventRelayConfig(
    stream_keepalive_interval_seconds=0.1,
    client_read_timeout_seconds=1.0,
    client_connect_timeout_seconds=0.5,
    client_initial_reconnect_backoff_seconds=0.05,
    client_max_reconnect_backoff_seconds=0.2,
    reconnect_replay_max_age_seconds=30.0,
)
_WAIT_TIMEOUT_SECONDS = 10.0


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class _IngestProcessStandIn:
    """uvicorn on a dedicated thread/loop, with the outbox bound like the ingest lifespan does."""

    def __init__(self, port: int, outbox: LiveEventRelayOutbox) -> None:
        self.outbox = outbox
        ingest_app = FastAPI()
        ingest_app.include_router(live_event_relay_router)
        ingest_app.state.live_event_relay_outbox = outbox
        self._server = uvicorn.Server(
            uvicorn.Config(
                ingest_app,
                host="127.0.0.1",
                port=port,
                log_level="warning",
                lifespan="off",
                timeout_graceful_shutdown=0.2,
            )
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def start(self) -> None:
        self._thread.start()
        deadline = time.monotonic() + _WAIT_TIMEOUT_SECONDS
        while not self._server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("uvicorn stand-in did not start")
            time.sleep(0.01)

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=_WAIT_TIMEOUT_SECONDS)


class _RecordingHubClient:
    """Stands in for a browser websocket: records what the API hub would send."""

    def __init__(self, hub: LiveEventHub) -> None:
        self.received: list[dict] = []
        hub.subscribe("test_recorder", self.received.append)

    def track_ids(self) -> list[str]:
        return [event["track_id"] for event in self.received if event.get("type") == "track_update"]


async def _wait_until(predicate, description: str) -> None:
    deadline = time.monotonic() + _WAIT_TIMEOUT_SECONDS
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {description}")
        await asyncio.sleep(0.02)


@pytest.fixture
def ingest_port() -> int:
    return _free_tcp_port()


async def test_events_cross_loops_in_order_and_resume_without_duplicates(ingest_port: int) -> None:
    outbox = LiveEventRelayOutbox(FAST_RELAY_CONFIG)
    ingest = _IngestProcessStandIn(ingest_port, outbox)
    ingest.start()
    api_hub = LiveEventHub()
    recorder = _RecordingHubClient(api_hub)
    client = LiveEventRelayClient(
        ingest_base_url=f"http://127.0.0.1:{ingest_port}", republish=api_hub.broadcast, config=FAST_RELAY_CONFIG
    )
    client.start()
    try:
        await _wait_until(lambda: client.connected, "client connected")
        # Published from this (foreign) thread: exercises the call_soon_threadsafe wake path.
        for index in range(20):
            outbox.publish({"type": "track_update", "track_id": f"t{index}", "provisional": True})
        outbox.publish({"type": "node_updated", "node_id": "n1"})  # not relayed
        outbox.publish({"type": "detection", "event_id": "e1", "detection": {"label": "drone"}})
        await _wait_until(lambda: len(recorder.received) >= 21, "first batch relayed")
        assert recorder.track_ids() == [f"t{index}" for index in range(20)]
        assert recorder.received[-1]["type"] == "detection"

        # Ingest HTTP server goes away but the process (outbox) survives: events
        # published while disconnected arrive after reconnect, nothing twice.
        ingest.stop()
        await _wait_until(lambda: not client.connected, "client noticed disconnect")
        outbox.publish({"type": "track_removed", "track_id": "t0", "reason": "dropped"})
        ingest = _IngestProcessStandIn(ingest_port, outbox)
        ingest.start()
        await _wait_until(lambda: len(recorder.received) >= 22, "event published while down")
        await asyncio.sleep(0.3)  # allow any (wrong) duplicate replay to show up
        assert len(recorder.received) == 22
        assert recorder.received[-1]["type"] == "track_removed"
        assert client.ingest_restart_count == 0
        assert client.missed_event_count == 0
        assert client.successful_connection_count == 2
    finally:
        await client.stop()
        ingest.stop()


async def test_ingest_restart_switches_instance_and_keeps_relaying(ingest_port: int) -> None:
    first_ingest = _IngestProcessStandIn(ingest_port, LiveEventRelayOutbox(FAST_RELAY_CONFIG))
    first_ingest.start()
    api_hub = LiveEventHub()
    recorder = _RecordingHubClient(api_hub)
    client = LiveEventRelayClient(
        ingest_base_url=f"http://127.0.0.1:{ingest_port}", republish=api_hub.broadcast, config=FAST_RELAY_CONFIG
    )
    client.start()
    second_ingest = None
    try:
        await _wait_until(lambda: client.connected, "client connected")
        first_ingest.outbox.publish({"type": "track_update", "track_id": "before", "provisional": False})
        await _wait_until(lambda: recorder.track_ids() == ["before"], "pre-restart event")
        first_ingest.stop()

        # A restarted ingest process: fresh outbox, sequence numbering restarts at 1.
        second_ingest = _IngestProcessStandIn(ingest_port, LiveEventRelayOutbox(FAST_RELAY_CONFIG))
        second_ingest.outbox.publish({"type": "track_update", "track_id": "after", "provisional": True})
        second_ingest.start()
        await _wait_until(lambda: recorder.track_ids() == ["before", "after"], "post-restart event replayed")
        assert client.ingest_restart_count == 1
        assert client.snapshot()["cursor_instance_id"] == second_ingest.outbox.instance_id
    finally:
        await client.stop()
        first_ingest.stop()
        if second_ingest is not None:
            second_ingest.stop()


async def test_client_backs_off_while_ingest_is_absent(ingest_port: int) -> None:
    client = LiveEventRelayClient(
        ingest_base_url=f"http://127.0.0.1:{ingest_port}",
        republish=LiveEventHub().broadcast,
        config=FAST_RELAY_CONFIG,
    )
    client.start()
    try:
        await _wait_until(lambda: client.failed_connection_attempt_count >= 2, "repeated failed attempts")
        assert not client.connected
        assert client.last_error is not None
    finally:
        await client.stop()


async def test_client_warns_once_when_ingest_does_not_serve_the_relay(caplog) -> None:
    # The API process stops polling stored detections/tracks while the relay is on,
    # so an ingest without the relay (settings mismatch) must not fail silently.
    import httpx

    client = LiveEventRelayClient(
        ingest_base_url="http://127.0.0.1:9", republish=LiveEventHub().broadcast, config=FAST_RELAY_CONFIG
    )

    async def ingest_without_relay() -> bool:
        request = httpx.Request("GET", client.stream_url())
        response = httpx.Response(404, request=request)
        raise httpx.HTTPStatusError("not found", request=request, response=response)

    client._connect_and_consume = ingest_without_relay  # type: ignore[method-assign]
    with caplog.at_level("WARNING", logger="minimappr.api.live_event_relay_client"):
        client.start()
        try:
            await _wait_until(lambda: client.failed_connection_attempt_count >= 3, "repeated 404s")
        finally:
            await client.stop()
    warnings = [record for record in caplog.records if "not served by ingest" in record.getMessage()]
    assert len(warnings) == 1


@pytest.mark.parametrize(
    ("session_shape", "expect_reset"),
    [("frame_after_hello", True), ("stayed_up", True), ("died_right_after_hello", False)],
)
async def test_backoff_resets_only_after_a_stable_session(monkeypatch, session_shape: str, expect_reset: bool) -> None:
    # A session resets the backoff only once it proved stable (a frame after the
    # hello, or up for client_stable_session_min_seconds); one that dies right
    # after its hello (crash-looping ingest) keeps doubling.
    import json
    import types

    from minimappr.api import live_event_relay_client as relay_client_module
    from minimappr.api.live_event_relay_stream import RELAY_GAP_SSE_EVENT, RELAY_HELLO_SSE_EVENT, ServerSentEvent

    client = LiveEventRelayClient(
        ingest_base_url="http://127.0.0.1:9", republish=LiveEventHub().broadcast, config=FAST_RELAY_CONFIG
    )
    hello_event = ServerSentEvent(
        event_name=RELAY_HELLO_SSE_EVENT,
        data=json.dumps({"instance_id": "ingest-a", "cursor_sequence": 0}),
        event_id=None,
    )
    fake_now_s = 1_000.0

    async def session_then_drop() -> bool:
        nonlocal fake_now_s
        client._handle_hello(hello_event)
        if session_shape == "frame_after_hello":
            await client._handle_frame(
                ServerSentEvent(event_name=RELAY_GAP_SSE_EVENT, data=json.dumps({"missed_event_count": 0}))
            )
        elif session_shape == "stayed_up":
            fake_now_s += FAST_RELAY_CONFIG.client_stable_session_min_seconds
        raise ConnectionResetError("stream dropped after hello")

    recorded_sleeps: list[float] = []

    async def record_sleep(seconds: float) -> None:
        recorded_sleeps.append(seconds)
        if len(recorded_sleeps) >= 4:
            raise asyncio.CancelledError

    client._connect_and_consume = session_then_drop  # type: ignore[method-assign]
    monkeypatch.setattr(
        relay_client_module,
        "asyncio",
        types.SimpleNamespace(sleep=record_sleep, CancelledError=asyncio.CancelledError),
    )
    monkeypatch.setattr(relay_client_module, "time", types.SimpleNamespace(monotonic=lambda: fake_now_s))
    with pytest.raises(asyncio.CancelledError):
        await client._run_forever()
    initial = FAST_RELAY_CONFIG.client_initial_reconnect_backoff_seconds
    maximum = FAST_RELAY_CONFIG.client_max_reconnect_backoff_seconds
    if expect_reset:
        assert recorded_sleeps == [initial] * 4
    else:
        assert recorded_sleeps == [min(initial * 2**attempt, maximum) for attempt in range(4)]
    # Handshakes are still successful connections either way.
    assert client.failed_connection_attempt_count == 0
    assert client.successful_connection_count == 4
