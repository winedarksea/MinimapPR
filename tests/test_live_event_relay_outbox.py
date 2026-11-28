"""Unit tests: ingest-side relay outbox, SSE framing, role gates and wiring hooks."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from minimappr.api.live import LiveEventHub
from minimappr.api.live_event_relay import (
    LIVE_EVENT_RELAY_HUB_SUBSCRIBER_NAME,
    LiveEventRelayConfig,
    LiveEventRelayOutbox,
    api_process_should_run_live_event_relay,
    ingest_process_should_run_live_event_relay,
)
from minimappr.api.live_event_relay_stream import (
    RELAY_GAP_SSE_EVENT,
    RELAY_HELLO_SSE_EVENT,
    ServerSentEventLineParser,
    encode_sse_frame,
    iterate_live_event_relay_frames,
    parse_relay_event_id,
)
from minimappr.api.live_event_relay_wiring import (
    attach_ingest_side_live_event_relay,
    start_api_side_live_event_relay,
)


class _FakeMonotonicClock:
    def __init__(self) -> None:
        self.now_seconds = 1000.0

    def __call__(self) -> float:
        return self.now_seconds


def _track_update(track_id: str) -> dict:
    return {"type": "track_update", "track_id": track_id, "provisional": True}


def _split_settings(**overrides) -> SimpleNamespace:
    values = dict(
        process_role="combined",
        ingest_backend="python",
        port=8080,
        ingest_port=8091,
        ingest_base_url="http://127.0.0.1:8091",
        live_track_publishing_enabled=True,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _parse_frames(frames: list[str]):
    parser = ServerSentEventLineParser()
    events = []
    for frame in frames:
        for line in frame.split("\n"):
            parsed = parser.feed_line(line)
            if parsed is not None:
                events.append(parsed)
    return events


# --- outbox ---------------------------------------------------------------


def test_publish_keeps_only_relayed_event_types() -> None:
    outbox = LiveEventRelayOutbox()
    outbox.publish(_track_update("t1"))
    outbox.publish({"type": "node_updated", "node_id": "n1"})
    outbox.publish({"type": "detection", "event_id": "e1"})
    outbox.publish("not-a-dict")  # type: ignore[arg-type]

    read_result = outbox.read_after(0)
    assert [entry.event["type"] for entry in read_result.entries] == ["track_update", "detection"]
    assert outbox.filtered_event_count == 2
    assert read_result.next_cursor_sequence == 2


def test_full_ring_drops_oldest_counts_eviction_and_reports_reader_gap() -> None:
    outbox = LiveEventRelayOutbox(LiveEventRelayConfig(outbox_capacity_events=3))
    for index in range(5):
        outbox.publish(_track_update(f"t{index}"))

    assert outbox.ring_evicted_event_count == 2
    read_result = outbox.read_after(0)
    assert read_result.missed_event_count == 2
    assert [entry.event["track_id"] for entry in read_result.entries] == ["t2", "t3", "t4"]
    assert outbox.reader_missed_event_count == 2
    # A reader that kept up sees no gap.
    assert outbox.read_after(3).missed_event_count == 0


def test_read_after_respects_batch_limit() -> None:
    outbox = LiveEventRelayOutbox()
    for index in range(10):
        outbox.publish(_track_update(f"t{index}"))
    first = outbox.read_after(0, max_events=4)
    assert [entry.sequence for entry in first.entries] == [1, 2, 3, 4]
    second = outbox.read_after(first.next_cursor_sequence, max_events=100)
    assert [entry.sequence for entry in second.entries] == [5, 6, 7, 8, 9, 10]
    assert outbox.read_after(10).entries == []


def test_resolve_start_cursor_resumes_same_instance_and_age_filters_new_readers() -> None:
    clock = _FakeMonotonicClock()
    outbox = LiveEventRelayOutbox(
        LiveEventRelayConfig(reconnect_replay_max_age_seconds=5.0), monotonic_clock=clock
    )
    outbox.publish(_track_update("stale"))  # seq 1 at t=1000
    clock.now_seconds += 10.0
    outbox.publish(_track_update("fresh"))  # seq 2 at t=1010
    clock.now_seconds += 1.0

    # Same instance: resume exactly at the client's cursor, even for old events.
    assert outbox.resolve_start_cursor(client_instance_id=outbox.instance_id, client_after_sequence=0) == 0
    # Cursor beyond head is clamped (cannot skip future events).
    assert outbox.resolve_start_cursor(client_instance_id=outbox.instance_id, client_after_sequence=99) == 2
    # First connect / ingest restart: only still-live events are replayed.
    assert outbox.resolve_start_cursor(client_instance_id=None, client_after_sequence=None) == 1
    assert outbox.resolve_start_cursor(client_instance_id="other", client_after_sequence=1) == 1
    clock.now_seconds += 60.0
    assert outbox.resolve_start_cursor(client_instance_id=None, client_after_sequence=None) == 2


def test_live_hub_broadcast_is_teed_into_outbox() -> None:
    hub = LiveEventHub()
    outbox = LiveEventRelayOutbox()
    unsubscribe = outbox.attach_to_live_hub(hub)
    assert LIVE_EVENT_RELAY_HUB_SUBSCRIBER_NAME in hub.subscriber_names()

    asyncio.run(hub.broadcast(_track_update("t1")))
    assert outbox.published_event_count == 1

    unsubscribe()
    asyncio.run(hub.broadcast(_track_update("t2")))
    assert outbox.published_event_count == 1


async def test_publish_from_another_thread_wakes_waiting_reader() -> None:
    outbox = LiveEventRelayOutbox()
    wake_event = outbox.reader_wake_event()
    assert outbox.read_after(0).entries == []

    publisher_thread = threading.Thread(target=outbox.publish, args=(_track_update("t1"),))
    publisher_thread.start()
    await asyncio.wait_for(wake_event.wait(), timeout=2.0)
    publisher_thread.join()
    assert [entry.event["track_id"] for entry in outbox.read_after(0).entries] == ["t1"]


def test_config_rejects_read_timeout_not_exceeding_keepalive() -> None:
    with pytest.raises(ValueError):
        LiveEventRelayConfig(stream_keepalive_interval_seconds=5.0, client_read_timeout_seconds=5.0)
    with pytest.raises(ValueError):
        LiveEventRelayConfig(outbox_capacity_events=0)
    with pytest.raises(ValueError):
        LiveEventRelayConfig(client_initial_reconnect_backoff_seconds=2.0, client_max_reconnect_backoff_seconds=1.0)


# --- SSE framing ----------------------------------------------------------


def test_sse_frame_round_trip_and_event_id_parsing() -> None:
    frame = encode_sse_frame(data='{"a":1}\n{"b":2}', event_name="relay_gap", event_id="abc:7")
    (parsed,) = _parse_frames([frame])
    assert parsed.event_name == "relay_gap"
    assert parsed.event_id == "abc:7"
    assert parsed.data == '{"a":1}\n{"b":2}'
    assert parse_relay_event_id("abc:7") == ("abc", 7)
    assert parse_relay_event_id("abc") is None
    assert parse_relay_event_id("abc:x") is None
    assert _parse_frames([": keepalive\n\n"]) == []


async def test_stream_frames_hello_events_gap_and_keepalive() -> None:
    outbox = LiveEventRelayOutbox(
        LiveEventRelayConfig(
            outbox_capacity_events=2,
            stream_keepalive_interval_seconds=0.05,
            client_read_timeout_seconds=1.0,
        )
    )
    for index in range(3):
        outbox.publish(_track_update(f"t{index}"))

    frames = iterate_live_event_relay_frames(
        outbox, client_instance_id=outbox.instance_id, client_after_sequence=0
    )
    collected = [await frames.__anext__() for _ in range(5)]
    assert outbox.active_reader_count == 1
    await frames.aclose()
    assert outbox.active_reader_count == 0

    hello, gap, first, second = _parse_frames(collected)
    assert hello.event_name == RELAY_HELLO_SSE_EVENT
    assert json.loads(hello.data) == {"instance_id": outbox.instance_id, "cursor_sequence": 0}
    assert gap.event_name == RELAY_GAP_SSE_EVENT
    assert json.loads(gap.data) == {"missed_event_count": 1}
    assert [json.loads(event.data)["track_id"] for event in (first, second)] == ["t1", "t2"]
    assert parse_relay_event_id(second.event_id) == (outbox.instance_id, 3)
    assert collected[-1] == ": keepalive\n\n"


# --- role gates + wiring ---------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "ingest_expected", "api_expected"),
    [
        ({"process_role": "combined"}, False, False),
        ({"process_role": "ingest"}, True, False),
        ({"process_role": "api"}, False, True),
        ({"process_role": "api", "ingest_backend": "rust"}, False, False),
        ({"process_role": "api", "ingest_port": 8080}, False, False),
        ({"process_role": "ingest", "live_track_publishing_enabled": False}, False, False),
        ({"process_role": "api", "live_track_publishing_enabled": False}, False, False),
    ],
)
def test_role_gates(overrides, ingest_expected, api_expected) -> None:
    settings = _split_settings(**overrides)
    assert ingest_process_should_run_live_event_relay(settings) is ingest_expected
    assert api_process_should_run_live_event_relay(settings) is api_expected


def test_ingest_wiring_binds_outbox_and_detach_clears_it() -> None:
    hub = LiveEventHub()
    app_state = SimpleNamespace()
    assert attach_ingest_side_live_event_relay(app_state, _split_settings(), live_hub=hub) is None
    assert not hasattr(app_state, "live_event_relay_outbox")

    detach = attach_ingest_side_live_event_relay(app_state, _split_settings(process_role="ingest"), live_hub=hub)
    assert detach is not None
    asyncio.run(hub.broadcast(_track_update("t1")))
    assert app_state.live_event_relay_outbox.published_event_count == 1

    detach()
    assert not hasattr(app_state, "live_event_relay_outbox")
    assert LIVE_EVENT_RELAY_HUB_SUBSCRIBER_NAME not in hub.subscriber_names()


async def test_api_wiring_is_noop_in_combined_mode_and_starts_client_in_api_role() -> None:
    hub = LiveEventHub()
    assert start_api_side_live_event_relay(_split_settings(), live_hub=hub) is None

    client = start_api_side_live_event_relay(
        _split_settings(process_role="api", ingest_base_url="http://127.0.0.1:1"), live_hub=hub
    )
    assert client is not None
    try:
        assert client.stream_url() == "http://127.0.0.1:1/api/v1/ingest/live-events/stream"
    finally:
        await client.stop()


def test_stream_path_is_served_by_ingest_process_route_guard() -> None:
    from minimappr.api.live_event_relay_stream import LIVE_EVENT_RELAY_STATUS_PATH, LIVE_EVENT_RELAY_STREAM_PATH
    from minimappr.main import _INGEST_PATH_PREFIXES

    assert LIVE_EVENT_RELAY_STREAM_PATH.startswith(_INGEST_PATH_PREFIXES)
    assert LIVE_EVENT_RELAY_STATUS_PATH.startswith(_INGEST_PATH_PREFIXES)
