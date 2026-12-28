"""When a node counts as in contact: its heartbeats, or the answers of a camera that sends none."""

from __future__ import annotations

import time
from functools import partial
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minimappr.core.effectors import registry as registry_module
from minimappr.main import _build_hass_state_snapshot_provider, app
from minimappr.models import NodeSpec
from tests.effector_test_helpers import MockCameraDriver

_SECOND_NS = 1_000_000_000


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_EFFECTOR_SNAPSHOT_DIR", str(tmp_path / "effector_snapshots"))
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")
    # No poll during a test: the age of the last answer is set by hand.
    monkeypatch.setenv("MINIMAPPR_EFFECTOR_STATUS_POLL_INTERVAL_SECONDS", "3600")
    monkeypatch.setattr(registry_module, "_build_driver", lambda *_args, **_kwargs: MockCameraDriver())
    with TestClient(app) as test_client:
        # Ages are judged with the poll interval below; the loop above has begun its long sleep.
        object.__setattr__(app.state.settings, "effector_status_poll_interval_seconds", 5.0)
        yield test_client


def _register(client: TestClient, *capabilities: str) -> None:
    body = {
        "id": "cam-1", "node_type": "point", "position_m": [0.0, 0.0, 2.0],
        "capabilities": list(capabilities), "transport": {"host": "192.0.2.1"},
    }
    assert client.post("/api/v1/nodes", json=body).status_code == 201


def _register_seen(client: TestClient, spec: NodeSpec, seconds_ago: float) -> None:
    seen_ns = time.time_ns() - int(seconds_ago * _SECOND_NS)

    async def _store() -> None:
        await app.state.storage.delete_node(spec.id)
        await app.state.storage.upsert_node(spec, last_seen_ns=seen_ns)

    client.portal.call(_store)


def _answered(client: TestClient, *, seconds_ago: float, state: str = "idle") -> int:
    runtime = app.state.effector_manager._runtimes["cam-1"]
    answered_ns = time.time_ns() - int(seconds_ago * _SECOND_NS)
    runtime.camera_status = runtime.camera_status.model_copy(update={"last_seen_ns": answered_ns, "state": state})
    return answered_ns


def _health(client: TestClient) -> set[str]:
    """The one health of the node, as the list, its own page and the bridge to Home Assistant have it."""
    listed = next(node for node in client.get("/api/v1/nodes").json() if node["id"] == "cam-1")
    detail = client.get("/api/v1/nodes/cam-1").json()
    snapshot = client.portal.call(_build_hass_state_snapshot_provider(app.state))
    bridged = next(node for node in snapshot.nodes if node.node_id == "cam-1")
    assert listed["last_seen_ns"] == detail["last_seen_ns"] == bridged.last_seen_ns
    counts = client.get("/api/v1/cop/status").json()
    counted = {"online": "active_nodes", "degraded": "degraded_nodes", "offline": "offline_nodes"}[listed["health_status"]]
    assert counts[counted] == 1
    return {listed["health_status"], detail["health_status"], bridged.health_status}


# An answer is due once per poll (5 s), so the limits for heartbeats (15 s and 45 s) begin after that.
@pytest.mark.parametrize(
    ("seconds_ago", "health"), [(1, "online"), (18, "online"), (30, "degraded"), (48, "degraded"), (60, "offline")]
)
def test_a_camera_node_is_as_fresh_as_its_last_answer(client: TestClient, seconds_ago: float, health: str) -> None:
    _register(client, "ptz_camera")
    answered_ns = _answered(client, seconds_ago=seconds_ago)

    assert _health(client) == {health}
    assert client.get("/api/v1/nodes/cam-1").json()["last_seen_ns"] == answered_ns
    # Unlike a node with sensors, a removed camera does not come back by itself.
    assert client.delete("/api/v1/nodes/cam-1").status_code == 200
    assert [node["id"] for node in client.get("/api/v1/nodes").json()] == []
    assert client.portal.call(app.state.effector_manager.get_status, "cam-1") is None


def test_a_camera_with_sensors_in_contact_is_not_deleted(client: TestClient) -> None:
    _register(client, "ptz_camera", "audio")
    spec = NodeSpec(id="cam-1", node_type="point", position_m=(0.0, 0.0, 2.0), capabilities=["ptz_camera", "audio"])
    client.portal.call(partial(app.state.storage.upsert_node, spec, last_seen_ns=time.time_ns()))

    assert client.delete("/api/v1/nodes/cam-1").status_code == 409


def test_a_failed_self_test_does_not_hide_whether_the_node_is_in_contact(client: TestClient) -> None:
    spec = NodeSpec(id="cam-1", node_type="point", position_m=(0.0, 0.0, 2.0), capabilities=["audio"])
    failed = {"report_type": "pbit", "results": [{"test_name": "microphone", "status": "fail"}]}
    for seconds_ago, in_contact, answer in [(1, True, 409), (3600, False, 200)]:
        _register_seen(client, spec, seconds_ago)
        report = client.post("/api/v1/nodes/cam-1/bit", json=failed)
        assert report.status_code == 200, report.text
        listed = next(node for node in client.get("/api/v1/nodes").json() if node["id"] == "cam-1")
        if in_contact:
            assert listed["health_status"] == "bit_fail"
        assert listed["in_contact"] is in_contact
        assert client.delete("/api/v1/nodes/cam-1").status_code == answer


def test_a_failed_poll_ages_the_last_answer_instead_of_ending_it(client: TestClient) -> None:
    _register(client, "ptz_camera")
    _answered(client, seconds_ago=6, state="error")
    assert _health(client) == {"online"}


def test_a_camera_that_calls_itself_offline_is_offline(client: TestClient) -> None:
    _register(client, "ptz_camera")
    _answered(client, seconds_ago=1, state="offline")
    assert _health(client) == {"offline"}


@pytest.mark.parametrize("other_capability", ["audio", "environment"])
def test_a_camera_does_not_vouch_for_the_sensors_beside_it(client: TestClient, other_capability: str) -> None:
    _register(client, "ptz_camera", other_capability)
    answered_ns = _answered(client, seconds_ago=1)

    assert _health(client) == {"offline"}
    assert client.get("/api/v1/nodes/cam-1").json()["last_seen_ns"] != answered_ns
    assert client.delete("/api/v1/nodes/cam-1").status_code == 200
