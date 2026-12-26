"""Every PTZ camera route over HTTP, on the real Reolink driver and a fake camera."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minimappr.core.effectors import registry as registry_module
from minimappr.core.effectors.base import EffectorCommand, ExecutionResult
from minimappr.core.effectors.reolink_http import ReolinkHttpClient
from minimappr.core.effectors.reolink_ptz import ReolinkPtzDriver
from minimappr.main import app
from tests.fake_reolink_camera import (
    FAKE_CAMERA_PASSWORD,
    FAKE_FULL_JPEG,
    FAKE_REDUCED_JPEG,
    FakeReolinkCamera,
)

_BASE = "/api/v1/nodes/cam-1/effector"


def _node_body(**changes) -> dict:
    return {
        "id": "cam-1",
        "node_type": "point",
        "position_m": [0.0, 0.0, 2.0],
        "capabilities": ["ptz_camera"],
        "transport": {
            "driver": "reolink",
            "host": "192.0.2.1",
            "username": "admin",
            "password": FAKE_CAMERA_PASSWORD,
            "rtsp_url": f"rtsp://admin:{FAKE_CAMERA_PASSWORD}@192.0.2.1/main",
        },
        **changes,
    }


class _MovableReolinkDriver(ReolinkPtzDriver):
    async def execute(self, command: EffectorCommand) -> ExecutionResult:
        return ExecutionResult(status="COMPLETED")


@pytest.fixture
def camera() -> FakeReolinkCamera:
    return FakeReolinkCamera()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, camera: FakeReolinkCamera):
    monkeypatch.setenv("MINIMAPPR_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("MINIMAPPR_SNIPPET_DIR", str(tmp_path / "snippets"))
    monkeypatch.setenv("MINIMAPPR_LARGE_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MINIMAPPR_EFFECTOR_SNAPSHOT_DIR", str(tmp_path / "effector_snapshots"))
    monkeypatch.setenv("MINIMAPPR_INGEST_SIDECAR_ENABLED", "false")
    monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")
    driver_class = {"value": ReolinkPtzDriver}

    def _build(spec, *, snapshot_dir):
        transport = spec.transport
        return driver_class["value"](
            effector_id=spec.id,
            client=ReolinkHttpClient(
                host=transport["host"],
                port=80,
                username=transport["username"],
                password=transport["password"],
                transport=camera.transport(),
            ),
        )

    monkeypatch.setattr(registry_module, "_build_driver", _build)
    with TestClient(app) as test_client:
        test_client.driver_class = driver_class  # type: ignore[attr-defined]
        yield test_client


def test_every_route_answers_and_never_returns_the_password(
    client: TestClient, camera: FakeReolinkCamera, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    responses = [client.post("/api/v1/nodes", json=_node_body())]
    assert responses[0].status_code == 201

    status = client.get(f"{_BASE}/status")
    assert status.json()["status"]["state"] == "idle"
    assert status.json()["capabilities"]["extra"]["model"] == "RLC-823S1"

    armed = client.post(f"{_BASE}/arm", json={})
    assert (armed.status_code, armed.json()["status"]) == (200, "COMPLETED")
    assert client.get(f"{_BASE}/status").json()["status"]["armed"] is True
    disarmed = client.post(f"{_BASE}/disarm")
    assert (disarmed.status_code, disarmed.json()["status"]) == (200, "COMPLETED")

    aimed = client.post(f"{_BASE}/aim", json={"target": [5.0, 5.0, 0.0]})
    assert (aimed.status_code, aimed.json()["failure_class"]) == (409, "not_calibrated")
    assert client.post(f"{_BASE}/aim", json={}).status_code == 422
    assert client.post(f"{_BASE}/aim", json={"track_id": "ghost"}).status_code == 404

    captured = client.post(f"{_BASE}/snapshot", json={})
    assert captured.status_code == 200
    artifact_id = captured.json()["result_refs"][0]
    assert client.get(f"/api/v1/node-artifacts/{artifact_id}").content == FAKE_FULL_JPEG
    assert client.get("/api/v1/node-artifacts/ghost").status_code == 404

    live = client.get(f"{_BASE}/snapshot.jpg")
    assert (live.content, live.headers["cache-control"]) == (FAKE_REDUCED_JPEG, "no-store")
    assert len(list((tmp_path / "effector_snapshots").iterdir())) == 1, "only the captured still is on disk"

    responses += [status, armed, disarmed, aimed, captured]
    responses += [client.get(path) for path in ("/api/v1/nodes", "/api/v1/nodes/cam-1", "/api/v1/settings/pipeline")]
    responses.append(client.patch("/api/v1/nodes/cam-1", json={"transport": _node_body()["transport"]}))
    # A model-level validation error echoes the whole request body by default.
    responses.append(client.post("/api/v1/nodes", json=_node_body(id="cam-2", position_m=None)))
    assert responses[-1].status_code == 422

    camera.refused_commands.add("GetPtzCurPos")
    camera.expire_logins()
    responses.append(client.get(f"{_BASE}/status"))
    visible = caplog.text + "".join(response.text for response in responses)
    for secret in (FAKE_CAMERA_PASSWORD, *camera.issued_tokens):
        assert secret not in visible


def test_manual_control_routes(client: TestClient, camera: FakeReolinkCamera) -> None:
    client.post("/api/v1/nodes", json=_node_body())
    moved = client.post(f"{_BASE}/move", json={"direction": "Left", "speed": "slow", "hold_id": "press-1"})
    assert (moved.status_code, moved.json()["status"]) == (200, "COMPLETED")
    assert client.post(f"{_BASE}/stop", json={"hold_id": "press-1"}).status_code == 200
    late = client.post(f"{_BASE}/move", json={"direction": "Left", "speed": "slow", "hold_id": "press-1"})
    assert (late.status_code, late.json()["failure_class"]) == (409, "hold_ended")
    # The picture center is where the camera already points, so nothing moves.
    assert client.post(f"{_BASE}/center", json={"x": 0.5, "y": 0.5}).status_code == 200
    assert client.post(f"{_BASE}/center", json={"x": 1.5, "y": 0.5}).status_code == 422
    assert client.post(f"{_BASE}/move", json={"direction": "Sideways", "hold_id": "x"}).status_code == 422
    assert client.post("/api/v1/nodes/ghost/effector/stop", json={}).status_code == 409


def test_map_click_needs_a_camera_height_and_saved_changes_reach_the_camera(client: TestClient) -> None:
    client.driver_class["value"] = _MovableReolinkDriver  # type: ignore[attr-defined]
    client.post("/api/v1/nodes", json=_node_body())
    body = {"ground_target": [5.0, 5.0]}
    assert client.post(f"{_BASE}/aim", json=body).json()["failure_class"] == "camera_height_unknown"
    client.patch("/api/v1/nodes/cam-1", json={"capability_config": {"ptz_camera": {"height_above_ground_m": 2.0}}})
    client.patch("/api/v1/nodes/cam-1/safety", json={"require_arm_for_action": True})
    assert client.post(f"{_BASE}/aim", json=body).json()["failure_class"] == "interlock:disarmed"
    client.post(f"{_BASE}/arm", json={})
    assert client.post(f"{_BASE}/aim", json=body).status_code == 200


def test_completed_aim_returns_200(client: TestClient) -> None:
    client.driver_class["value"] = _MovableReolinkDriver  # type: ignore[attr-defined]
    client.post("/api/v1/nodes", json=_node_body())
    aimed = client.post(f"{_BASE}/aim", json={"target": [5.0, 5.0, 0.0]})
    assert (aimed.status_code, aimed.json()["status"]) == (200, "COMPLETED")


def test_aim_is_refused_while_the_camera_tracks_people(client: TestClient, camera: FakeReolinkCamera) -> None:
    camera.ai_config["bSmartTrack"] = 1
    client.post("/api/v1/nodes", json=_node_body())
    aimed = client.post(f"{_BASE}/aim", json={"target": [5.0, 5.0, 0.0]})
    assert aimed.json()["failure_class"] == "camera_moves_itself:person_tracking"


def test_wrong_password_shows_a_short_reason(client: TestClient) -> None:
    body = _node_body()
    body["transport"]["password"] = "wrong"
    registered = client.post("/api/v1/nodes", json=body)
    assert registered.json()["ptz_status"]["failure_reason"] == "login_rejected"
    assert client.get(f"{_BASE}/snapshot.jpg").status_code == 404
