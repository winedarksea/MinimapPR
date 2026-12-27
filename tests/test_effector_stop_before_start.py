"""A Stop, disarm or replaced camera between a request and its first motor command.

The real server, driver and motor loop; only the camera is a fake, with a motor that takes time.
"""

from __future__ import annotations

import asyncio
import functools
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.core.effectors.reolink_http import PtzDirection
from minimappr.main import app
from tests.alert_action_helpers import evidence, store_alert
from tests.effector_test_helpers import heard_track
from tests.test_effector_routes import _node_body, client  # noqa: F401
from tests.turning_reolink_camera import TurningReolinkCamera

_EFFECTOR = "/api/v1/nodes/cam-1/effector"
_ACTIONS = "/api/v1/alerts/alr-1/actions"
_TARGET = [10.0, 10.0, 2.0]
_PHOTO = "point_camera_and_save_photo"

_REQUESTS = {
    "point": (_ACTIONS, {"action": "point_camera"}),
    "photo": (_ACTIONS, {"action": _PHOTO}),
    "aim": (f"{_EFFECTOR}/aim", {"target": _TARGET}),
    "aim_at_track": (f"{_EFFECTOR}/aim", {"track_id": "trk-1"}),
    "center": (f"{_EFFECTOR}/center", {"x": 0.1, "y": 0.5}),
    "hold": (f"{_EFFECTOR}/move", {"direction": "Left", "hold_id": "press-1"}),
    "survey": (f"{_EFFECTOR}/calibration/survey", {}),
    "check": (f"{_EFFECTOR}/calibration/check", {}),
}


@pytest.fixture
def camera() -> TurningReolinkCamera:
    return TurningReolinkCamera()


@pytest.fixture
def server(client: TestClient, camera: TurningReolinkCamera) -> TestClient:  # noqa: F811
    assert client.post("/api/v1/nodes", json=_node_body()).status_code == 201
    pointed = client.post(f"{_EFFECTOR}/calibration/pointed-at", json={"point": [0.0, 5.0]})
    assert pointed.status_code == 200, pointed.json()
    storage = app.state.storage
    client.portal.call(functools.partial(store_alert, storage, heard=evidence(position_m=_TARGET)))
    client.portal.call(storage.upsert_track, heard_track(position_m=tuple(_TARGET), status="confirmed"))
    camera.commands.clear()
    return client


async def _stop() -> None:
    assert (await app.state.effector_manager.stop_movement("cam-1")).status == "COMPLETED"


async def _disarm() -> None:
    assert (await app.state.effector_manager.disarm("cam-1")).status == "COMPLETED"


async def _replace_camera() -> None:
    await app.state.effector_manager.register_node(await app.state.storage.get_node_by_id("cam-1"))


# Said truthfully: only a Stop reads "The camera was stopped".
_REASONS = {_stop: "stopped", _disarm: "disarmed", _replace_camera: "camera_replaced"}


def _during(monkeypatch: pytest.MonkeyPatch, owner, method: str, interruption) -> list[str]:
    """Interrupt once, while a request waits for this method."""
    real, interrupted = getattr(owner, method), []

    async def _call(*args, **kwargs):
        result = await real(*args, **kwargs)
        if not interrupted:
            interrupted.append(method)
            await interruption()
        return result

    monkeypatch.setattr(owner, method, _call)
    return interrupted


def _post(server: TestClient, request: str):
    path, body = _REQUESTS[request]
    return server.post(path, json=body)


def _until(condition) -> None:
    deadline = time.monotonic() + 5.0
    while not condition():
        assert time.monotonic() < deadline, "waited in vain"
        time.sleep(0.005)


@pytest.mark.parametrize("request_name", ["point", "photo", "aim"])
def test_without_a_stop_the_camera_turns(server: TestClient, camera, request_name: str) -> None:
    answer = _post(server, request_name)
    assert (answer.status_code, answer.json()["status"]) == (200, "COMPLETED"), answer.json()
    assert camera.starts


@pytest.mark.parametrize("interruption", [_stop, _disarm])
@pytest.mark.parametrize("request_name", ["point", "photo"])
def test_a_stop_while_the_database_is_busy_is_obeyed(
    server: TestClient, camera, tmp_path, monkeypatch, request_name: str, interruption
) -> None:
    arrived = threading.Event()
    get_alert = app.state.storage.get_alert

    async def _get_alert(alert_id: str):
        arrived.set()
        return await get_alert(alert_id)

    monkeypatch.setattr(app.state.storage, "get_alert", _get_alert)
    lock = sqlite3.connect(tmp_path / "test.db", isolation_level=None)
    lock.execute("BEGIN IMMEDIATE")
    with ThreadPoolExecutor(1) as people:
        try:
            waiting = people.submit(_post, server, request_name)
            assert arrived.wait(5.0)
            route = "stop" if interruption is _stop else "disarm"
            assert server.post(f"{_EFFECTOR}/{route}", json={}).status_code == 200
        finally:
            lock.execute("COMMIT")
            lock.close()
        answer = waiting.result()
    assert (answer.status_code, answer.json()["failure_class"]) == (409, _REASONS[interruption])
    assert (camera.starts, camera.still_count) == ([], 0)
    assert server.get(_ACTIONS).json()["history"][0]["failure_class"] == _REASONS[interruption]


@pytest.mark.parametrize("interruption", [_stop, _disarm, _replace_camera])
@pytest.mark.parametrize(
    ("request_name", "awaited"),
    [
        *[("point", method) for method in ("get_alert", "insert_alert_action", "list_nodes")],
        ("photo", "get_alert"),
        ("aim", "get_node_by_id"),
        ("aim_at_track", "list_tracks"),
        ("center", "get_node_by_id"),
        ("hold", "get_node_by_id"),
        ("survey", "get_node_by_id"),
        ("check", "get_node_by_id"),
    ],
)
def test_nothing_turns_when_it_happens_during_a_lookup(
    server: TestClient, camera, monkeypatch, request_name: str, awaited: str, interruption
) -> None:
    interrupted = _during(monkeypatch, app.state.storage, awaited, interruption)
    answer = _post(server, request_name)
    assert interrupted and (answer.status_code, answer.json()["failure_class"]) == (409, _REASONS[interruption])
    time.sleep(0.05)
    assert (camera.starts, camera.still_count) == ([], 0)


@pytest.mark.parametrize("interruption", [_stop, _disarm, _replace_camera])
@pytest.mark.parametrize("request_name", ["point", "photo", "aim"])
def test_nothing_turns_when_it_happens_during_the_zone_check(
    server: TestClient, camera, monkeypatch, request_name: str, interruption
) -> None:
    server.patch("/api/v1/nodes/cam-1/safety", json={"no_go_zone_ids": ["neighbor"]})
    interrupted = _during(monkeypatch, app.state.effector_manager, "_target_zone_resolver", interruption)
    answer = _post(server, request_name)
    assert interrupted and (answer.status_code, answer.json()["failure_class"]) == (409, _REASONS[interruption])
    assert (camera.starts, camera.still_count) == ([], 0)


def test_an_automatic_aim_obeys_a_disarm_during_the_zone_check(server: TestClient, camera, monkeypatch) -> None:
    server.patch("/api/v1/nodes/cam-1/safety", json={"no_go_zone_ids": ["neighbor"]})
    manager = app.state.effector_manager
    _during(monkeypatch, manager, "_target_zone_resolver", _disarm)
    aim = functools.partial(manager.slew_to_target, "cam-1", tuple(_TARGET), owner=MovementOwner.AUTOMATIC)
    assert server.portal.call(aim).failure_class == "disarmed"
    assert camera.starts == []


@pytest.mark.parametrize("request_name", ["point", "photo", "aim"])
def test_a_stop_before_the_first_motor_command_is_obeyed(server: TestClient, camera, request_name: str) -> None:
    camera.answer_delays["GetPtzCurPos"] = 0.3
    movement = app.state.effector_manager._runtimes["cam-1"].movement
    with ThreadPoolExecutor(1) as people:
        waiting = people.submit(_post, server, request_name)
        _until(lambda: movement.is_moving)
        assert server.post(f"{_EFFECTOR}/stop", json={}).status_code == 200
        answer = waiting.result()
    assert (answer.status_code, answer.json()["failure_class"]) == (409, "stopped")
    time.sleep(0.4)
    assert (camera.starts, camera.still_count) == ([], 0)


def test_a_withdrawn_request_leaves_a_newer_movement_alone(server: TestClient, camera, monkeypatch) -> None:
    """Refused before it takes the camera, not after."""
    manager = app.state.effector_manager

    async def _stop_and_hold_a_button() -> None:
        await _stop()
        await manager.hold_to_move("cam-1", PtzDirection.RIGHT, speed="slow", hold_id="press-2")

    _during(monkeypatch, app.state.storage, "list_nodes", _stop_and_hold_a_button)
    assert _post(server, "point").json()["failure_class"] == "stopped"
    assert manager._runtimes["cam-1"].movement.hold_id == "press-2"
    _until(lambda: camera.starts)
    assert set(camera.starts) == {"Right"}


def test_a_move_that_begins_during_a_disarm_does_not_outlast_it(server: TestClient, camera, monkeypatch) -> None:
    server.patch("/api/v1/nodes/cam-1/safety", json={"require_arm_for_action": True})
    assert server.post(f"{_EFFECTOR}/arm", json={}).status_code == 200
    manager = app.state.effector_manager
    runtime = manager._runtimes["cam-1"]
    moves: list[asyncio.Task] = []

    async def _someone_moves_it() -> None:
        moves.append(asyncio.create_task(manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")))
        while not camera.starts:
            await asyncio.sleep(0)

    _during(monkeypatch, runtime.driver, "disarm", _someone_moves_it)
    assert server.post(f"{_EFFECTOR}/disarm", json={}).status_code == 200
    assert moves and runtime.movement.task.cancelled(), "ended by the disarm, not by itself"


def test_after_the_stop_the_next_request_moves(server: TestClient, camera, monkeypatch) -> None:
    _during(monkeypatch, app.state.storage, "get_alert", _stop)
    assert _post(server, "point").json()["failure_class"] == "stopped"
    assert _post(server, "point").json()["status"] == "COMPLETED"
    assert camera.starts
