"""Home Assistant bridge across two real processes: ``process_role`` api + ingest.

Only the ingest process owns the MQTT client. Before the API process forwarded
to it, the Settings page read "disabled" for a working bridge, republish and
purge always failed, and node/zone edits waited for the periodic reconcile.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from tests.fake_mqtt_broker import FakeMqttBroker

pytest.importorskip("aiomqtt")

HASS = "/api/v1/integrations/hass"
MQTT_PASSWORD = "broker-secret-do-not-leak"
_START_TIMEOUT_SECONDS = 90.0
_WAIT_TIMEOUT_SECONDS = 20.0
# Far beyond the waits above: entities can only change through a forwarded
# request, never through the periodic reconcile.
_PERIODIC_RECONCILE_SECONDS = "3600"

ZONE = {
    "id": "z1",
    "name": "Zone One",
    "zone_type": "alert_zone",
    "polygon_geo": [[37.0, -122.0], [37.001, -122.0], [37.001, -121.999]],
}
NODE = {
    "id": "n1",
    "node_type": "point",
    "position_m": [0.0, 0.0, 0.0],
    "sensor_offsets_m": [[0.0, 0.0, 0.0]],
}
ZONE_CONFIG_TOPIC = "homeassistant/binary_sensor/minimappr/zone_occupancy_z1/config"
NODE_CONFIG_TOPIC = "homeassistant/binary_sensor/minimappr/node_online_n1/config"


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _wait_for(predicate, description: str, timeout_seconds: float = _WAIT_TIMEOUT_SECONDS):
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {description}")


class _SplitDeployment:
    def __init__(self, tmp_path: Path, *, broker_port: int) -> None:
        self.api_port, self.ingest_port = _free_port(), _free_port()
        self.log_paths = {role: tmp_path / f"{role}.log" for role in ("api", "ingest")}
        self._processes: dict[str, subprocess.Popen] = {}
        self._tmp_path = tmp_path
        self._env = {
            **{key: value for key, value in os.environ.items() if not key.startswith("MINIMAPPR_")},
            "MINIMAPPR_HOST": "127.0.0.1",
            "MINIMAPPR_INGEST_HOST": "127.0.0.1",
            "MINIMAPPR_PORT": str(self.api_port),
            "MINIMAPPR_INGEST_PORT": str(self.ingest_port),
            "MINIMAPPR_INGEST_BACKEND": "python",
            "MINIMAPPR_INGEST_SIDECAR_ENABLED": "false",
            "MINIMAPPR_DB_PATH": str(tmp_path / "split.db"),
            "MINIMAPPR_SNIPPET_DIR": str(tmp_path / "snippets"),
            "MINIMAPPR_LARGE_ARTIFACT_DIR": str(tmp_path / "artifacts"),
            "MINIMAPPR_HASS_ENABLED": "true",
            "MINIMAPPR_HASS_MQTT_HOST": "127.0.0.1",
            "MINIMAPPR_HASS_MQTT_PORT": str(broker_port),
            "MINIMAPPR_HASS_MQTT_USERNAME": "minimappr",
            "MINIMAPPR_HASS_MQTT_PASSWORD": MQTT_PASSWORD,
            "MINIMAPPR_HASS_PUBLISH_INTERVAL_SECONDS": "1",
            "MINIMAPPR_HASS_RECONCILE_INTERVAL_SECONDS": _PERIODIC_RECONCILE_SECONDS,
            "MINIMAPPR_HASS_DISCOVERY_LEDGER_PATH": str(tmp_path / "ledger.json"),
        }
        self.api = httpx.Client(base_url=f"http://127.0.0.1:{self.api_port}", timeout=20.0)
        self.ingest = httpx.Client(base_url=f"http://127.0.0.1:{self.ingest_port}", timeout=20.0)

    def start(self, role: str) -> None:
        env = {
            **self._env,
            "MINIMAPPR_PROCESS_ROLE": role,
            "MINIMAPPR_DIRECT_INGEST_ENABLED": "true" if role == "ingest" else "false",
        }
        command = [sys.executable, "-m", "minimappr", *(["ingest"] if role == "ingest" else [])]
        # The working directory holds data/config.yml overrides: keep it private.
        env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
        with self.log_paths[role].open("ab") as log:
            process = subprocess.Popen(command, env=env, cwd=self._tmp_path, stdout=log, stderr=log)
        self._processes[role] = process
        client = self.api if role == "api" else self.ingest

        def healthy() -> bool:
            if process.poll() is not None:
                raise AssertionError(f"{role} exited:\n{self.logs(role)[-4000:]}")
            try:
                return client.get("/health").status_code == 200
            except httpx.TransportError:
                return False

        _wait_for(healthy, f"{role} process", _START_TIMEOUT_SECONDS)

    def stop(self, role: str) -> None:
        process = self._processes.pop(role, None)
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def close(self) -> None:
        for role in list(self._processes):
            self.stop(role)
        self.api.close()
        self.ingest.close()

    def logs(self, role: str) -> str:
        return self.log_paths[role].read_text(encoding="utf-8", errors="replace")


@pytest.fixture
def broker():
    with FakeMqttBroker() as running:
        yield running


def test_api_process_controls_the_bridge_in_the_ingest_process(tmp_path: Path, broker: FakeMqttBroker) -> None:
    split = _SplitDeployment(tmp_path, broker_port=broker.port)
    try:
        split.start("ingest")
        split.start("api")

        def connected_status():
            body = split.api.get(f"{HASS}/status").raise_for_status().json()
            return body if body["connection_state"] == "connected" else None

        status = _wait_for(connected_status, "the API to report the ingest bridge as connected")
        assert status["enabled"] is True and status["transport"] == "aiomqtt"
        assert MQTT_PASSWORD not in str(status)

        split.api.put("/api/v1/zones/z1", json=ZONE).raise_for_status()
        _wait_for(lambda: ZONE_CONFIG_TOPIC in broker.retained(), "the new zone in Home Assistant")
        split.api.post("/api/v1/nodes", json=NODE).raise_for_status()
        _wait_for(lambda: NODE_CONFIG_TOPIC in broker.retained(), "the new node in Home Assistant")
        split.api.delete("/api/v1/zones/z1").raise_for_status()
        _wait_for(lambda: ZONE_CONFIG_TOPIC not in broker.retained(), "the deleted zone to go")

        published_before = broker.count_for(NODE_CONFIG_TOPIC)
        assert split.api.post(f"{HASS}/republish-discovery").raise_for_status().json()["ok"] is True
        _wait_for(lambda: broker.count_for(NODE_CONFIG_TOPIC) > published_before, "the republish")

        purged = split.api.post(f"{HASS}/purge-discovery").raise_for_status().json()
        assert purged["ok"] is True and purged["queued_removals"] > 0
        _wait_for(lambda: broker.retained() == {}, "the purge to empty the broker")

        assert broker.connect_count == 1, "exactly one process may own the MQTT client"
        assert MQTT_PASSWORD.encode() in broker.connect_packets[0], "the fixture must really use the secret"

        # Ingest dies: the API says so, and edits neither fail nor wait for it.
        split.stop("ingest")
        for response in (
            split.api.get(f"{HASS}/status"),
            split.api.post(f"{HASS}/republish-discovery"),
            split.api.post(f"{HASS}/purge-discovery"),
        ):
            assert response.status_code == 503
            assert "unreachable" in response.json()["detail"]
        assert split.api.put("/api/v1/zones/z1", json=ZONE).status_code == 200
        assert split.api.patch("/api/v1/nodes/n1", json={"metadata": {"note": "x"}}).status_code == 200
        _wait_for(
            lambda: "Home Assistant reconcile was not forwarded" in split.logs("api"),
            "the failed forward to be logged",
        )
        assert MQTT_PASSWORD not in split.logs("api") + split.logs("ingest")
    finally:
        split.close()
