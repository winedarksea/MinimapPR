"""A request to move a camera never undoes what a person asked for after it.

The real server, driver and motor loop with a fake camera. The older request is held in each
place where it waits: its lookups, the zone check, and the driver before the first motor command.
"""

from __future__ import annotations

import functools
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi.testclient import TestClient

from minimappr.core.effectors.automatic_aim import CameraRequest, CameraRequestKind
from minimappr.main import app
from tests.alert_action_helpers import store_alert
from tests.effector_test_helpers import stored_alert
from tests.follow_scene import (  # noqa: F401
    ACTIONS,
    CAMERA,
    EFFECTOR,
    call_storage,
    camera,
    client,
    movement_state,
    place_at,
    put_track,
    quick_settings,
    server,
    wait_until,
)

# The camera looks north. Older requests turn it right, newer ones left.
_RIGHT, _LEFT = place_at(60.0), place_at(-60.0)
_NO_GO = place_at(180.0)

_OLDER = {
    "follow": (ACTIONS, {"action": "follow_with_camera"}),
    "point": (ACTIONS, {"action": "point_camera"}),
    "photo": (ACTIONS, {"action": "point_camera_and_save_photo"}),
    "aim": (f"{EFFECTOR}/aim", {"target": _RIGHT}),
    "center": (f"{EFFECTOR}/center", {"x": 0.9, "y": 0.5}),
}
_NEWER = {
    "hold": ("POST", "/move", {"direction": "Left", "hold_id": "press-1"}),
    "center": ("POST", "/center", {"x": 0.1, "y": 0.5}),
    "aim": ("POST", "/aim", {"target": _LEFT}),
    "refused aim": ("POST", "/aim", {"target": _NO_GO}),
    "aim at no track": ("POST", "/aim", {"track_id": "nobody"}),
    "survey": ("POST", "/calibration/survey", {}),
    "check": ("POST", "/calibration/check", {}),
    "pointed at": ("POST", "/calibration/pointed-at", {"point": [0.0, 5.0]}),
    "clear": ("DELETE", "/calibration", None),
}
_CALIBRATIONS = {"survey", "check", "pointed at", "clear"}


@pytest.fixture
def watched(server: TestClient, camera, monkeypatch):
    """The camera, and every place that its driver was asked to aim at."""
    put_track(server, 60.0)
    manager = app.state.effector_manager

    async def _zones(target_m) -> set[str]:
        return {"neighbor"} if tuple(target_m) == tuple(_NO_GO) else set()

    server.patch(f"{CAMERA}/safety", json={"no_go_zone_ids": ["neighbor"], "min_action_interval_seconds": 0.0})
    monkeypatch.setattr(manager, "_target_zone_resolver", _zones)
    driver, aimed_at = manager._runtimes["cam-1"].driver, []
    execute = driver.execute

    async def _execute(command):
        aimed_at.append(tuple(round(value, 3) for value in command.target_position_m))
        return await execute(command)

    monkeypatch.setattr(driver, "execute", _execute)
    return aimed_at


async def _ask(newer: str) -> None:
    method, path, body = _NEWER[newer]
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as person:
        await person.request(method, f"{EFFECTOR}{path}", json=body)


def _during(monkeypatch, owner, method: str, newer: str) -> list[str]:
    real, interrupted = getattr(owner, method), []

    async def _call(*args, **kwargs):
        result = await real(*args, **kwargs)
        if not interrupted:
            interrupted.append(method)
            await _ask(newer)
        return result

    monkeypatch.setattr(owner, method, _call)
    return interrupted


def _assert_overruled(answer, newer: str) -> None:
    assert answer.status_code == 409, answer.json()
    # Follow asks beforehand what would refuse it, and without its calibration that is the reason.
    reasons = {"calibration"} if newer in _CALIBRATIONS else {"manual_move"}
    assert answer.json()["failure_class"] in (reasons | {"not_calibrated"} if newer == "clear" else reasons)


def _assert_never_turned_right(camera, aimed_at: list) -> None:
    time.sleep(0.4)
    assert tuple(round(value, 3) for value in _RIGHT) not in aimed_at
    assert not any("Right" in start for start in camera.starts[:1])
    assert movement_state().follow is None


@pytest.mark.parametrize("newer", _NEWER)
@pytest.mark.parametrize(
    ("older", "lookup"),
    [
        ("follow", "get_alert"),
        ("follow", "insert_alert_action"),
        ("follow", "get_track"),
        ("point", "get_alert"),
        ("photo", "get_track"),
        ("aim", "get_node_by_id"),
        ("center", "get_node_by_id"),
    ],
)
def test_during_a_lookup(server: TestClient, camera, watched, monkeypatch, older: str, lookup: str, newer: str) -> None:
    interrupted = _during(monkeypatch, app.state.storage, lookup, newer)
    path, body = _OLDER[older]
    answer = server.post(path, json=body)
    assert interrupted
    _assert_overruled(answer, newer)
    _assert_never_turned_right(camera, watched)


@pytest.mark.parametrize("newer", _NEWER)
@pytest.mark.parametrize("older", ["follow", "point", "aim"])
def test_during_the_safety_check(server: TestClient, camera, watched, monkeypatch, older: str, newer: str) -> None:
    interrupted = _during(monkeypatch, app.state.effector_manager, "_target_zone_resolver", newer)
    path, body = _OLDER[older]
    answer = server.post(path, json=body)
    assert interrupted
    _assert_overruled(answer, newer)
    _assert_never_turned_right(camera, watched)


@pytest.mark.parametrize("newer", ["hold", "center", "aim", "refused aim", "aim at no track", "survey", "clear"])
@pytest.mark.parametrize("older", ["follow", "point", "aim", "cue"])
def test_before_the_first_motor_command(server: TestClient, camera, watched, older: str, newer: str) -> None:
    camera.answer_delays["GetPtzCurPos"] = 0.4
    with ThreadPoolExecutor(1) as people:
        if older == "cue":
            _queue_cue(server)
        else:
            path, body = _OLDER[older]
            waiting = people.submit(server.post, path, json=body)
        wait_until(lambda: movement_state().is_moving)
        method, path, body = _NEWER[newer]
        server.request(method, f"{EFFECTOR}{path}", json=body)
        if older != "cue":
            assert waiting.result().status_code == 409
    time.sleep(0.6)
    assert not any("Right" in start for start in camera.starts[:1])
    assert movement_state().follow is None


def _queue_cue(server: TestClient) -> None:
    call_storage(server, store_alert, "cue-1", status="sent")
    cue = CameraRequest(
        node_id="cam-1",
        kind=CameraRequestKind.CUE,
        alert_id="cue-1",
        target_position_m=tuple(_RIGHT),
        heard_ns=time.time_ns(),
    )
    assert server.portal.call(app.state.effector_manager.queue_request, cue) is None


def _cue_outcome(server: TestClient) -> tuple:
    wait_until(lambda: not app.state.effector_manager._automatic_aim.busy_node_ids)
    alert = call_storage(server, stored_alert, "cue-1")
    return alert["status"], alert["payload"]["failure_class"]


@pytest.mark.parametrize("newer", _NEWER)
def test_a_rule_cue_in_its_safety_check(server: TestClient, camera, watched, monkeypatch, newer: str) -> None:
    # So that only the order of the two can keep the cue away.
    app.state.effector_manager._movements._manual_hold_seconds = 0.0
    _during(monkeypatch, app.state.effector_manager, "_target_zone_resolver", newer)
    _queue_cue(server)
    status, reason = _cue_outcome(server)
    assert (status, reason) == ("sent", "calibration" if newer in _CALIBRATIONS else "manual_move")
    _assert_never_turned_right(camera, watched)


@pytest.mark.parametrize("newer", ["hold", "refused aim", "clear"])
def test_a_rule_cue_that_waits_for_the_rate_limit(server: TestClient, camera, watched, newer: str) -> None:
    manager = app.state.effector_manager
    manager._movements._manual_hold_seconds = 0.0
    manager._runtimes["cam-1"].spec.safety.min_action_interval_seconds = 0.5
    manager._runtimes["cam-1"].last_slew_ns = time.time_ns()
    _queue_cue(server)
    method, path, body = _NEWER[newer]
    server.request(method, f"{EFFECTOR}{path}", json=body)
    assert _cue_outcome(server)[0] == "sent"
    _assert_never_turned_right(camera, watched)


@pytest.mark.parametrize("older", ["follow", "point", "aim"])
def test_the_newer_one_is_never_refused_for_the_older_one(
    server: TestClient, camera, watched, monkeypatch, older: str
) -> None:
    """The newer request arrives second and is looked up longer: the older one moves, then it does."""
    storage, held = app.state.storage, []
    real = storage.get_node_by_id

    async def _older_one_first(node_id: str):
        if not held:
            held.append(node_id)
            path, body = _OLDER[older]
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as person:
                await person.post(path, json=body)
        return await real(node_id)

    # Here the request that arrives first is the one that waits, so it is the older one.
    monkeypatch.setattr(storage, "get_node_by_id", _older_one_first)
    waiting = server.post(f"{EFFECTOR}/aim", json={"target": _LEFT})
    assert waiting.status_code == 409
    assert waiting.json()["failure_class"] == ("replaced_by_follow" if older == "follow" else "manual_move")
    assert tuple(round(value, 3) for value in _LEFT) not in watched
    assert server.post(f"{EFFECTOR}/aim", json={"target": _LEFT}).status_code == 200, "the next request is the newest"


def test_a_late_repeat_of_an_ended_hold_takes_nothing(server: TestClient, camera, watched) -> None:
    hold = {"direction": "Left", "hold_id": "press-1"}
    assert server.post(f"{EFFECTOR}/move", json=hold).status_code == 200
    server.post(f"{EFFECTOR}/stop", json={"hold_id": "press-1"})
    path, body = _OLDER["follow"]
    put_track(server, 5.0)
    assert server.post(path, json=body).status_code == 202
    assert server.post(f"{EFFECTOR}/move", json=hold).status_code == 409
    assert movement_state().follow is not None


def test_of_two_alert_actions_the_one_asked_for_last_stays(server: TestClient, camera, watched, monkeypatch) -> None:
    storage, finished = app.state.storage, []
    get_track = storage.get_track

    async def _get_track(track_id: str):
        track = await get_track(track_id)
        if not finished:
            finished.append(track_id)
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as person:
                assert (await person.post(ACTIONS, json={"action": "point_camera"})).status_code == 200
        return track

    monkeypatch.setattr(storage, "get_track", _get_track)
    answer = server.post(ACTIONS, json={"action": "follow_with_camera"})
    assert (answer.status_code, answer.json()["failure_class"]) == (409, "manual_move")
    assert len(watched) == 1


async def _disarm() -> None:
    assert (await app.state.effector_manager.disarm("cam-1")).status == "COMPLETED"


async def _new_connection() -> None:
    node = await app.state.storage.get_node_by_id("cam-1")
    await app.state.effector_manager.register_node({**node, "transport": {**node["transport"], "port": 81}})


@pytest.mark.parametrize(("happens", "reason"), [(_disarm, "disarmed"), (_new_connection, "camera_replaced")])
@pytest.mark.parametrize("older", ["follow", "point"])
def test_the_reason_before_the_first_aim_is_the_true_one(
    server: TestClient, camera, watched, monkeypatch, older: str, happens, reason: str
) -> None:
    storage = app.state.storage
    insert, done = storage.insert_alert_action, []

    async def _insert(*args, **kwargs):
        await insert(*args, **kwargs)
        if not done:
            done.append(reason)
            await happens()

    monkeypatch.setattr(storage, "insert_alert_action", _insert)
    path, body = _OLDER[older]
    answer = server.post(path, json=body).json()
    assert (answer["status"], answer["failure_class"]) == ("REJECTED", reason)
    assert "stopped" not in answer["reason"]


@pytest.mark.parametrize("changed", [False, True])
def test_saving_the_connection_settings(server: TestClient, camera, watched, changed: bool) -> None:
    path, body = _OLDER["follow"]
    assert server.post(path, json=body).status_code == 202
    runtime = app.state.effector_manager._runtimes["cam-1"]
    transport = dict(runtime.spec.transport)
    if changed:
        transport["port"] = 81
    assert server.patch(CAMERA, json={"transport": transport}).status_code == 200
    if not changed:
        assert app.state.effector_manager._runtimes["cam-1"] is runtime
        assert movement_state().follow is not None
        return
    row = wait_until(lambda: (newest := server.get(ACTIONS).json()["history"][0]) and not newest["running"] and newest)
    assert (row["status"], row["detail"]) == ("COMPLETED", "camera_replaced")
    follow = server.get(f"{EFFECTOR}/status").json()["status"]["follow"]
    assert (follow["active"], follow["ended_reason"]) == (False, "camera_replaced")


def test_saving_the_same_settings_connects_a_camera_that_is_not_connected(server: TestClient) -> None:
    runtime = app.state.effector_manager._runtimes["cam-1"]
    transport = dict(runtime.spec.transport)
    server.portal.call(functools.partial(app.state.effector_manager._connections.shut_down, runtime, limit_seconds=1.0))
    assert server.patch(CAMERA, json={"transport": transport}).status_code == 200
    assert app.state.effector_manager._runtimes["cam-1"].driver is not None
