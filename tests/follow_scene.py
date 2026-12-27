"""A fake camera that turns, a moving track and a running Follow: the scene for its endings."""

from __future__ import annotations

import functools
import math
import time
import uuid
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from minimappr.main import app
from tests.alert_action_helpers import evidence, store_alert, store_located_track
from tests.test_effector_routes import _node_body, client  # noqa: F401
from tests.turning_reolink_camera import TurningReolinkCamera

CAMERA = "/api/v1/nodes/cam-1"
EFFECTOR = f"{CAMERA}/effector"
ACTIONS = "/api/v1/alerts/alr-1/actions"
FOLLOW = {"action": "follow_with_camera"}
MANUAL_HOLD_SECONDS = 0.4
WATCHED_SECONDS = 1.2
ASSUMED_DISTANCE = {"feature_summary": {"localization_range_projection_mode": "range_bearing_projected"}}


@pytest.fixture(autouse=True)
def quick_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "MANUAL_HOLD_SECONDS": MANUAL_HOLD_SECONDS,
        "MIN_SLEW_INTERVAL_SECONDS": 0.05,
        "FOLLOW_REAIM_INTERVAL_SECONDS": 0.1,
        "FOLLOW_TIME_LIMIT_SECONDS": 60.0,
        "SLEW_DWELL_SECONDS": 0.1,
        # No track expires because the computer is slow; see `expire_tracks_after`.
        "AIM_MAX_TARGET_AGE_SECONDS": 60.0,
    }.items():
        monkeypatch.setenv(f"MINIMAPPR_EFFECTOR_{name}", str(value))


@pytest.fixture
def camera() -> TurningReolinkCamera:
    return TurningReolinkCamera()


@pytest.fixture
def server(client: TestClient, camera: TurningReolinkCamera) -> TestClient:  # noqa: F811
    assert client.post("/api/v1/nodes", json=_node_body()).status_code == 201
    pointed = client.post(f"{EFFECTOR}/calibration/pointed-at", json={"point": [0.0, 5.0]})
    assert pointed.status_code == 200, pointed.json()
    put_track(client, 0.0)
    call_storage(client, store_alert, track_id="trk-1", heard=evidence(position_m=place_at(0.0)), timestamp_ns=time.time_ns())
    camera.commands.clear()
    return client


def call_storage(server: TestClient, call, *args, **kwargs):
    return server.portal.call(functools.partial(call, app.state.storage, *args, **kwargs))


def place_at(bearing_deg: float) -> list[float]:
    return [20.0 * math.sin(math.radians(bearing_deg)), 20.0 * math.cos(math.radians(bearing_deg)), 2.0]


def put_track(server: TestClient, bearing_deg: float, *, detection: dict | None = None, **track) -> None:
    """The track is heard now, there. ``first_seen_ns`` stays, as in the tracker."""
    call_storage(
        server,
        store_located_track,
        detection={"id": f"det-{uuid.uuid4().hex}", **(detection or {})},
        **{"first_seen_ns": 1, "position_m": tuple(place_at(bearing_deg)), "label": "coyote", **track},
    )


def expire_tracks_after(seconds: float) -> None:
    """From now on. A Follow that already runs keeps its limit for updates without a measured distance."""
    config = app.state.effector_manager._config
    config.automatic_aim = replace(config.automatic_aim, max_target_age_seconds=seconds)


def movement_state():
    return app.state.effector_manager._runtimes["cam-1"].movement


def wait_until(condition, *, seconds: float = 8.0):
    deadline = time.monotonic() + seconds
    while not (found := condition()):
        assert time.monotonic() < deadline, "waited in vain"
        time.sleep(0.01)
    return found


def newest_row(server: TestClient) -> dict:
    return server.get(ACTIONS).json()["history"][0]


def ended_row(server: TestClient) -> dict:
    return wait_until(lambda: (row := newest_row(server)) and not row["running"] and row)


def effector_status(server: TestClient) -> dict:
    return server.get(f"{EFFECTOR}/status").json()["status"]


def start_following(server: TestClient, camera) -> None:
    """Following, and at rest between two aims."""
    answer = server.post(ACTIONS, json=FOLLOW)
    assert (answer.status_code, answer.json()["status"], answer.json()["running"]) == (202, "UNFINISHED", True), answer.json()
    assert movement_state().follow is not None and not movement_state().is_moving
    assert effector_status(server)["follow"]["active"] is True


def start_and_turn(server: TestClient, camera) -> None:
    """Following, and in the middle of a long turn."""
    start_following(server, camera)
    already = len(camera.starts)
    put_track(server, 120.0)
    wait_until(lambda: len(camera.starts) > already)
    assert movement_state().is_moving


def nothing_turns_any_more(server: TestClient, camera) -> None:
    wait_until(lambda: not movement_state().is_moving)
    already, until = len(camera.starts), time.monotonic() + WATCHED_SECONDS
    assert WATCHED_SECONDS > 2 * MANUAL_HOLD_SECONDS
    bearing_deg = 30.0
    while time.monotonic() < until:
        put_track(server, bearing_deg)
        bearing_deg += 30.0
        time.sleep(0.1)
    assert camera.starts[already:] == []
    assert movement_state().follow is None


def assert_ended(server: TestClient, camera, reason: str) -> None:
    row = ended_row(server)
    assert (row["status"], row["detail"], row["failure_class"]) == ("COMPLETED", reason, None)
    assert row["reason"].endswith(".")
    nothing_turns_any_more(server, camera)
    follow = effector_status(server)["follow"]
    assert (follow["active"], follow["ended_reason"], follow["ended_reason_text"]) == (False, reason, row["reason"])


def press_stop(server: TestClient) -> None:
    assert server.post(f"{EFFECTOR}/stop", json={}).status_code == 200
