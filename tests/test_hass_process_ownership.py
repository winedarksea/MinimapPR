"""Which process runs the Home Assistant bridge, when it listens, and who may control it.

The two-real-processes counterpart is ``test_hass_split_processes.py``.
"""

from __future__ import annotations

import asyncio
import logging
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from minimappr.api import hass_routes
from minimappr.api.live import LiveEventHub
from minimappr.core.hass import bridge as bridge_module
from minimappr.core.hass.bridge import HassBridge
from minimappr.core.zones import ZoneMatcher
from minimappr.main import app
from tests.hass_helpers import RecordingMqttTransport, build_test_bridge, hass_test_config, snapshot, zone

HASS = "/api/v1/integrations/hass"
CONTROL_ACTIONS = ("republish-discovery", "purge-discovery")
DETECTION = {"type": "detection", "detection": {"id": "d1", "label": "gunshot"}}
ZONE = {
    "id": "z1",
    "name": "Zone One",
    "zone_type": "alert_zone",
    "polygon_geo": [[37.0, -122.0], [37.001, -122.0], [37.001, -121.999]],
}


def _configure(monkeypatch, tmp_path: Path, *, role: str, hass_enabled: bool = False, **extra: str) -> None:
    values = {
        "PROCESS_ROLE": role,
        "INGEST_BACKEND": "python",
        "DIRECT_INGEST_ENABLED": "false" if role == "api" else "true",
        "INGEST_SIDECAR_ENABLED": "false",
        "PORT": "18080",
        "DB_PATH": str(tmp_path / "test.db"),
        "SNIPPET_DIR": str(tmp_path / "snippets"),
        "LARGE_ARTIFACT_DIR": str(tmp_path / "artifacts"),
        "CONFIG_PATH": str(tmp_path / "config.yml"),
        "HASS_DISCOVERY_LEDGER_PATH": str(tmp_path / "ledger.json"),
        **({"HASS_ENABLED": "true", "HASS_MQTT_HOST": "broker.test"} if hass_enabled else {}),
        **extra,
    }
    for name, value in values.items():
        monkeypatch.setenv(f"MINIMAPPR_{name}", value)


@pytest.fixture
def recorder(monkeypatch) -> RecordingMqttTransport:
    transport = RecordingMqttTransport()
    monkeypatch.setattr(bridge_module, "_build_transport", lambda _config: transport)
    return transport


@pytest.fixture
def silent_ingest_port():
    """A worker that accepts connections and never answers, like a stalled event loop."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(16)
        yield listener.getsockname()[1]


# -- when the bridge listens ---------------------------------------------------


@pytest.mark.parametrize("role", ["combined", "ingest"])
def test_a_disabled_bridge_neither_queues_nor_drops_events(monkeypatch, tmp_path: Path, role: str) -> None:
    _configure(monkeypatch, tmp_path, role=role, HASS_QUEUE_SIZE="5")
    with TestClient(app) as client:
        assert "hass_bridge" not in app.state.live_hub.subscriber_names()
        for _ in range(20):
            client.portal.call(app.state.live_hub.broadcast, DETECTION)
        body = client.get(f"{HASS}/status").json()
        assert body["connection_state"] == "disabled"
        assert body["metrics"]["live_events_dropped"] == 0
        assert app.state.hass_bridge._inbound.empty()


@pytest.mark.asyncio
async def test_subscription_lasts_exactly_as_long_as_the_publisher(tmp_path: Path, recorder) -> None:
    hub = LiveEventHub()
    bridge = HassBridge(
        config=hass_test_config(tmp_path, queue_size=5),
        subscribe_to_live_events=lambda sink: hub.subscribe("hass_bridge", sink),
    )
    for _ in range(2):
        assert hub.subscriber_names() == []
        await bridge.start()
        await bridge.start()  # idempotent
        assert hub.subscriber_names() == ["hass_bridge"]
        await hub.broadcast(DETECTION)
        await bridge.stop()
        assert bridge._inbound.empty(), "a stopped bridge must not hold on to events"
    await hub.broadcast(DETECTION)
    assert bridge._inbound.empty()


@pytest.mark.asyncio
async def test_a_failing_first_cycle_does_not_end_the_publisher(tmp_path: Path, monkeypatch, recorder) -> None:
    """A dead publisher would leave the subscribed queue with no reader."""
    bridge = HassBridge(config=hass_test_config(tmp_path, publish_interval_seconds=0.01))
    cycles = 0

    async def failing_once() -> None:
        nonlocal cycles
        cycles += 1
        if cycles == 1:
            raise RuntimeError("boom")

    monkeypatch.setattr(bridge, "_publish_cycle_once", failing_once)
    await bridge.start()
    await asyncio.sleep(0.2)
    assert cycles > 1
    await bridge.stop()


def test_toggling_in_settings_takes_effect_cleanly_at_the_next_start(monkeypatch, tmp_path: Path, recorder) -> None:
    """``hass_*`` keys are restart-required. Until then the bridge stays as it
    was: never subscribed without a publisher, never a publisher left deaf."""
    _configure(monkeypatch, tmp_path, role="combined")

    def patch(client: TestClient, body: dict) -> None:
        response = client.patch("/api/v1/config", json=body)
        assert response.status_code == 200
        assert "hass_enabled" in response.json()["restart_required"]

    def subscribed() -> bool:
        return "hass_bridge" in app.state.live_hub.subscriber_names()

    with TestClient(app) as client:
        patch(client, {"hass_enabled": True, "hass_mqtt_host": "broker.test"})
        assert not subscribed()
        assert client.get(f"{HASS}/status").json()["enabled"] is False
    with TestClient(app) as client:
        assert subscribed()
        patch(client, {"hass_enabled": False})
        assert subscribed() and client.get(f"{HASS}/status").json()["enabled"] is True
    with TestClient(app):
        assert not subscribed()


# -- api role ------------------------------------------------------------------


def test_an_unresponsive_ingest_process_gives_an_error_and_never_delays_an_edit(
    monkeypatch, tmp_path: Path, silent_ingest_port: int, caplog
) -> None:
    monkeypatch.setattr(
        hass_routes,
        "HASS_FORWARDING_CONFIG",
        hass_routes.HassForwardingConfig(
            status_timeout_seconds=0.3, action_timeout_seconds=0.3, reconcile_timeout_seconds=2.0
        ),
    )
    _configure(
        monkeypatch, tmp_path, role="api", hass_enabled=True,
        INGEST_PORT=str(silent_ingest_port), HASS_MQTT_PASSWORD="broker-secret",
    )
    caplog.set_level(logging.DEBUG, logger="minimappr")
    with TestClient(app) as client:
        started = time.monotonic()
        assert client.put("/api/v1/zones/z1", json=ZONE).status_code == 200
        assert time.monotonic() - started < 1.5, "the edit waited for the reconcile forward"

        responses = [client.get(f"{HASS}/status"), *(client.post(f"{HASS}/{name}") for name in CONTROL_ACTIONS)]
        for response in responses:
            assert response.status_code == 504
            assert "did not answer" in response.json()["detail"]

        deadline = time.monotonic() + 10.0
        while "reconcile was not forwarded" not in caplog.text and time.monotonic() < deadline:
            time.sleep(0.05)
    assert "reconcile was not forwarded" in caplog.text
    assert "broker-secret" not in caplog.text


@pytest.mark.asyncio
async def test_a_burst_of_edits_costs_two_forwards(monkeypatch) -> None:
    sent: list[str] = []
    release = asyncio.Event()

    async def fake_proxy(_state, *, endpoint_path: str, **_kwargs) -> dict:
        sent.append(endpoint_path)
        await release.wait()
        return {}

    monkeypatch.setattr(hass_routes, "proxy_json_to_python_worker", fake_proxy)
    monkeypatch.setattr(hass_routes, "should_proxy_ingest_to_python_worker", lambda _state: True)
    state = SimpleNamespace(settings=SimpleNamespace(hass_enabled=True))
    for _ in range(25):
        hass_routes.request_hass_reconcile(state)
        await asyncio.sleep(0)
    release.set()
    await state.hass_reconcile_forwarder._task
    assert sent == [f"{HASS}/reconcile"] * 2
    await hass_routes.stop_hass_reconcile_forwarding(state)
    assert not hasattr(state, "hass_reconcile_forwarder")


def test_api_role_over_a_rust_backend_says_that_nobody_runs_the_bridge(monkeypatch, tmp_path: Path) -> None:
    _configure(monkeypatch, tmp_path, role="api", hass_enabled=True, INGEST_BACKEND="rust")
    with TestClient(app) as client:
        body = client.get(f"{HASS}/status").json()
        assert body["enabled"] is False
        assert "no process" in body["last_connect_error"]
        assert client.post(f"{HASS}/purge-discovery").status_code == 503


# -- ingest role ---------------------------------------------------------------


def test_ingest_role_serves_the_routes_and_hides_the_password(monkeypatch, tmp_path: Path, recorder) -> None:
    _configure(monkeypatch, tmp_path, role="ingest", hass_enabled=True, HASS_MQTT_PASSWORD="broker-secret")
    with TestClient(app) as client:
        status = client.get(f"{HASS}/status")
        assert status.status_code == 200 and status.json()["enabled"] is True
        assert "broker-secret" not in status.text
        assert client.post(f"{HASS}/reconcile").json() == {"ok": True, "bridge_enabled": True}
        for action in CONTROL_ACTIONS:
            assert client.post(f"{HASS}/{action}").status_code == 200


def test_reconcile_is_not_an_error_while_disabled(monkeypatch, tmp_path: Path) -> None:
    """The API process sends it after every edit, bridge or not."""
    _configure(monkeypatch, tmp_path, role="ingest")
    with TestClient(app) as client:
        assert client.post(f"{HASS}/reconcile").json() == {"ok": True, "bridge_enabled": False}


@pytest.mark.parametrize(
    ("api_host", "caller", "expected_status"),
    [
        ("0.0.0.0", "192.168.1.9", 200),
        ("127.0.0.1", "192.168.1.9", 403),
        ("127.0.0.1", "127.0.0.1", 200),
    ],
)
def test_the_ingest_port_does_not_bypass_a_loopback_only_api(
    monkeypatch, tmp_path: Path, recorder, api_host: str, caller: str, expected_status: int
) -> None:
    _configure(monkeypatch, tmp_path, role="ingest", hass_enabled=True, HOST=api_host)
    with TestClient(app, client=(caller, 50000)) as client:
        assert client.get(f"{HASS}/status").status_code == expected_status
        for action in ("reconcile", *CONTROL_ACTIONS):
            assert client.post(f"{HASS}/{action}").status_code == expected_status


# -- the reconcile sees the edit -----------------------------------------------


@pytest.mark.asyncio
async def test_a_requested_refresh_rereads_zones_before_the_interval_ends() -> None:
    rows: list[dict] = []

    class _Storage:
        async def list_zones(self) -> list[dict]:
            return list(rows)

    matcher = ZoneMatcher(_Storage(), refresh_interval_seconds=3600.0)
    assert await matcher.match_geo_point(37.0005, -121.9995) == []
    rows.append({**ZONE, "polygon_geo": [[37.0, -122.0], [37.001, -122.0], [37.001, -121.999], [37.0, -121.999]]})
    assert await matcher.match_geo_point(37.0005, -121.9995) == []
    matcher.request_refresh()
    assert await matcher.match_geo_point(37.0005, -121.9995) == ["z1"]


@pytest.mark.asyncio
async def test_a_requested_refresh_is_not_used_up_by_a_caller_still_reading() -> None:
    """The fusion path and the bridge share the matcher: the bridge must not get
    the old zones because fusion's read for the same edit has not finished."""
    rows: list[dict] = []
    release_first_read = asyncio.Event()
    reads = 0

    class _Storage:
        async def list_zones(self) -> list[dict]:
            nonlocal reads
            reads += 1
            result = list(rows)
            if reads == 2:
                await release_first_read.wait()
            return result

    matcher = ZoneMatcher(_Storage(), refresh_interval_seconds=3600.0)
    await matcher.refresh_if_due()
    rows.append(ZONE)
    matcher.request_refresh()
    fusion_read = asyncio.create_task(matcher.refresh_if_due())
    await asyncio.sleep(0)
    await matcher.refresh_if_due()
    assert [shape.zone_id for shape in matcher._zones] == ["z1"]

    # A second edit is loaded while that first read is still out: the old read
    # must neither overwrite it nor cause another one.
    rows.append({**ZONE, "id": "z2"})
    matcher.request_refresh()
    await matcher.refresh_if_due()
    release_first_read.set()
    await fusion_read
    await matcher.refresh_if_due()
    assert [shape.zone_id for shape in matcher._zones] == ["z1", "z2"]
    assert reads == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("first_poll_fails", [False, True])
async def test_a_reconcile_request_survives_the_poll_it_interrupts(
    tmp_path: Path, monkeypatch, first_poll_fails: bool
) -> None:
    bridge, _transport = build_test_bridge(tmp_path, monkeypatch)
    zones: list = []

    async def provider():
        polled = snapshot(zones=tuple(zones))
        if not zones:
            zones.append(zone("z1"))  # the edit lands after the poll read the zones
            if first_poll_fails:
                raise RuntimeError("database busy")
            bridge.request_reconcile()
        return polled

    bridge.set_state_snapshot_provider(provider)
    config_topic = "homeassistant/binary_sensor/minimappr/zone_occupancy_z1/config"
    await bridge._collect_pending()
    assert config_topic not in bridge._ledger.entries()
    await bridge._collect_pending()
    assert config_topic in bridge._ledger.entries()
    reconciles = bridge.metrics.reconcile_count
    await bridge._collect_pending()
    assert bridge.metrics.reconcile_count == reconciles, "a served request must not repeat"
