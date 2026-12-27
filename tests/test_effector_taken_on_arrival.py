"""A person has the camera from the moment their request arrives, not when it gets to the aim.

The real server, driver and motor loop with a fake camera. Requests are held in their lookups.
"""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from minimappr.core.effectors.automatic_aim import CameraRequest, CameraRequestKind
from minimappr.main import app
from tests.alert_action_helpers import evidence, store_alert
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
from tests.test_effector_newest_person_wins import _NO_GO, _OLDER, _RIGHT, watched  # noqa: F401

_LEFT_ALERT, _EMPTY_ALERT = "alr-left", "alr-empty"
_REASON = {"follow_with_camera": "replaced_by_follow"}
_ALERT_ACTIONS = ["point_camera", "point_camera_and_save_photo", "follow_with_camera"]


def _person() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


async def _post(path: str, body) -> httpx.Response:
    async with _person() as person:
        return await person.post(path, json=body)


async def _until(condition) -> None:
    async with asyncio.timeout(10.0):
        while not condition():
            await asyncio.sleep(0.005)


def _actions(alert_id: str) -> str:
    return f"/api/v1/alerts/{alert_id}/actions"


@pytest.fixture
def scene(server: TestClient, camera, watched):  # noqa: F811
    """Beside the alert to the right: one to the left, and one that names no place at all."""
    call_storage(server, store_alert, _LEFT_ALERT, heard=evidence(position_m=list(place_at(-60.0))))
    call_storage(server, store_alert, _EMPTY_ALERT, track_id=None, heard=None)
    return server, camera, watched


# --- Alert actions ---------------------------------------------------------------------------------


@pytest.mark.parametrize("newer", _ALERT_ACTIONS)
@pytest.mark.parametrize("newer_alert", [_LEFT_ALERT, _EMPTY_ALERT])
@pytest.mark.parametrize("older", ["follow", "point", "aim"])
def test_an_older_request_does_not_turn_the_camera_while_the_newer_one_is_looked_up(
    scene, monkeypatch, older: str, newer: str, newer_alert: str
) -> None:
    server, camera, aimed_at = scene
    storage, manager = app.state.storage, app.state.effector_manager
    get_alert, zones = storage.get_alert, manager._target_zone_resolver

    async def _both() -> tuple[httpx.Response, httpx.Response]:
        checking, newer_arrived, newer_may_go_on = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def _zones(target_m) -> set[str]:
            if not checking.is_set():
                checking.set()
                await newer_arrived.wait()
            return await zones(target_m)

        async def _get_alert(alert_id: str):
            if alert_id == newer_alert:
                newer_arrived.set()
                await newer_may_go_on.wait()
            return await get_alert(alert_id)

        monkeypatch.setattr(manager, "_target_zone_resolver", _zones)
        monkeypatch.setattr(storage, "get_alert", _get_alert)
        path, body = _OLDER[older]
        first = asyncio.create_task(_post(path, body))
        await asyncio.wait_for(checking.wait(), 5.0)
        second = asyncio.create_task(_post(_actions(newer_alert), {"action": newer, "target_id": "cam-1"}))
        # The older one gets its answer although the newer one still waits.
        async with asyncio.timeout(10.0):
            await newer_arrived.wait()
            answer = await first
        assert (camera.starts, aimed_at) == ([], [])
        newer_may_go_on.set()
        return answer, await second

    overruled, newest = server.portal.call(_both)
    assert (overruled.status_code, overruled.json()["failure_class"]) == (409, _REASON.get(newer, "manual_move"))
    if newer_alert == _EMPTY_ALERT:
        assert newest.json()["failure_class"] == ("no_track" if newer == "follow_with_camera" else "no_position")
    time.sleep(0.2)
    assert not any("Right" in start for start in camera.starts[:1])
    follow = movement_state().follow
    assert follow is None or follow.subject.alert_id == newer_alert


@pytest.mark.parametrize("names_the_camera", [True, False])
def test_without_a_named_camera_the_only_one_is_meant(scene, monkeypatch, names_the_camera: bool) -> None:
    server, camera, _ = scene
    path, body = _OLDER["follow"]
    put_track(server, 5.0)
    assert server.post(path, json=body).status_code == 202
    target = {"target_id": "cam-1"} if names_the_camera else {}
    assert server.post(_actions(_EMPTY_ALERT), json={"action": "point_camera", **target}).status_code == 409
    assert movement_state().follow is None


@pytest.mark.parametrize("action", _ALERT_ACTIONS)
def test_the_same_request_again_does_not_disturb_the_one_that_turns(scene, action: str) -> None:
    server, camera, aimed_at = scene

    async def _twice() -> tuple[httpx.Response, httpx.Response]:
        first = asyncio.create_task(_post(ACTIONS, {"action": action, "target_id": "cam-1"}))
        await _until(lambda: camera.starts)
        turning = movement_state().task
        again = await _post(ACTIONS, {"action": action, "target_id": "cam-1"})
        assert movement_state().task is turning
        return await first, again

    first, again = server.portal.call(_twice)
    assert (again.status_code, again.json()["failure_class"]) == (409, "already_running")
    assert first.status_code == (202 if action == "follow_with_camera" else 200), first.json()
    assert len(aimed_at) == 1


@pytest.mark.parametrize("action", _ALERT_ACTIONS)
def test_the_same_request_again_does_not_disturb_the_one_that_is_looked_up(scene, monkeypatch, action: str) -> None:
    server, _, aimed_at = scene
    storage = app.state.storage
    get_alert, asked = storage.get_alert, []

    async def _get_alert(alert_id: str):
        asked.append(alert_id)
        if len(asked) == 1:
            again.append(await _post(ACTIONS, {"action": action, "target_id": "cam-1"}))
        return await get_alert(alert_id)

    again: list[httpx.Response] = []
    monkeypatch.setattr(storage, "get_alert", _get_alert)
    first = server.post(ACTIONS, json={"action": action, "target_id": "cam-1"})
    assert again[0].json()["failure_class"] == "already_running"
    assert first.status_code == (202 if action == "follow_with_camera" else 200), first.json()
    assert len(aimed_at) == 1


@pytest.mark.parametrize("action", _ALERT_ACTIONS)
@pytest.mark.parametrize("overruled_by", ["stop", "aim"])
def test_the_same_request_after_a_stop_or_another_person_is_a_new_wish(
    scene, monkeypatch, action: str, overruled_by: str
) -> None:
    """The first one is still looked up then, and will not move the camera any more."""
    server, _, aimed_at = scene
    storage = app.state.storage
    get_alert, asked, again = storage.get_alert, [], []

    async def _get_alert(alert_id: str):
        asked.append(alert_id)
        if len(asked) == 1:
            path, body = ("stop", {}) if overruled_by == "stop" else ("aim", {"target": _NO_GO})
            await _post(f"{EFFECTOR}/{path}", body)
            again.append(await _post(ACTIONS, {"action": action, "target_id": "cam-1"}))
            # It is the one that runs now: a further click is no new wish.
            if action == "follow_with_camera":
                again.append(await _post(ACTIONS, {"action": action, "target_id": "cam-1"}))
        return await get_alert(alert_id)

    monkeypatch.setattr(storage, "get_alert", _get_alert)
    first = server.post(ACTIONS, json={"action": action, "target_id": "cam-1"})
    assert again[0].status_code == (202 if action == "follow_with_camera" else 200), again[0].json()
    assert [answer.json()["failure_class"] for answer in again[1:]] in ([], ["already_running"])
    assert first.status_code == 409
    assert len(aimed_at) == 1
    assert (movement_state().follow is not None) == (action == "follow_with_camera")


def test_an_overruled_request_that_ends_does_not_unlock_the_newer_one(scene, monkeypatch) -> None:
    server, camera, aimed_at = scene
    storage = app.state.storage
    get_alert, first_may_go_on, asked = storage.get_alert, asyncio.Event(), []

    async def _get_alert(alert_id: str):
        asked.append(alert_id)
        if len(asked) == 1:
            await first_may_go_on.wait()
        return await get_alert(alert_id)

    async def _all() -> list[httpx.Response]:
        same = (ACTIONS, {"action": "point_camera", "target_id": "cam-1"})
        first = asyncio.create_task(_post(*same))
        await _until(lambda: asked)
        await _post(f"{EFFECTOR}/stop", {})
        second = asyncio.create_task(_post(*same))
        await _until(lambda: camera.starts)
        first_may_go_on.set()
        answers = [await first, await _post(*same)]
        return [*answers, await second]

    monkeypatch.setattr(storage, "get_alert", _get_alert)
    first, third, second = server.portal.call(_all)
    assert first.json()["failure_class"] == "stopped"
    assert third.json()["failure_class"] == "already_running"
    assert second.status_code == 200, second.json()
    assert len(aimed_at) == 1


def test_an_alert_that_does_not_exist_does_not_block_the_next_request(scene) -> None:
    server, _, _ = scene
    for _ in range(2):
        assert server.post(_actions("nobody"), json={"action": "point_camera"}).status_code == 404


# --- "It points here" ------------------------------------------------------------------------------

_POINTED_AT = (f"{EFFECTOR}/calibration/pointed-at", {"point": [0.0, 5.0]})


@pytest.mark.parametrize("older", ["aim", "point", "follow"])
def test_pointed_at_is_refused_while_the_camera_turns_and_lets_it_turn(scene, older: str) -> None:
    server, camera, aimed_at = scene

    async def _while_it_turns() -> tuple[httpx.Response, httpx.Response]:
        path, body = _OLDER[older]
        turning = asyncio.create_task(_post(path, body))
        await _until(lambda: camera.starts)
        refused = await _post(*_POINTED_AT)
        assert movement_state().is_moving
        return await turning, refused

    turned, refused = server.portal.call(_while_it_turns)
    assert (refused.status_code, refused.json()["failure_class"]) == (409, "camera_not_at_rest")
    assert turned.status_code == (202 if older == "follow" else 200), turned.json()
    assert (movement_state().follow is not None) == (older == "follow")


def test_a_turn_that_begins_during_the_lookup_of_pointed_at_goes_on(scene, monkeypatch) -> None:
    server, camera, _ = scene
    storage = app.state.storage
    get_node, turning = storage.get_node_by_id, []

    async def _get_node(node_id: str):
        if not turning:
            turning.append(None)
            turning[0] = asyncio.create_task(_post(f"{EFFECTOR}/aim", {"target": _RIGHT}))
            await _until(lambda: camera.starts)
        return await get_node(node_id)

    monkeypatch.setattr(storage, "get_node_by_id", _get_node)

    async def _ask() -> tuple[httpx.Response, httpx.Response]:
        refused = await _post(*_POINTED_AT)
        return refused, await turning[0]

    refused, turned = server.portal.call(_ask)
    assert (refused.status_code, refused.json()["failure_class"]) == (409, "camera_not_at_rest")
    assert turned.status_code == 200, turned.json()


@pytest.mark.parametrize("who", ["person", "rule"])
def test_a_turn_that_begins_while_the_bearing_is_read_spoils_the_calibration(scene, monkeypatch, who: str) -> None:
    server, camera, _ = scene
    manager = app.state.effector_manager
    driver = manager._runtimes["cam-1"].driver
    before, position, begun = driver.calibration, driver.position, []

    async def _position():
        if not begun:
            begun.append(True)
            if who == "person":
                begun.append(asyncio.create_task(_post(f"{EFFECTOR}/aim", {"target": _RIGHT})))
            else:
                cue = CameraRequest(
                    node_id="cam-1", kind=CameraRequestKind.CUE, target_position_m=tuple(_RIGHT), heard_ns=time.time_ns()
                )
                assert await manager.queue_request(cue) is None
            await _until(lambda: camera.starts)
        return await position()

    manager._movements._manual_hold_seconds = 0.0
    movement_state().manual_until_monotonic = 0.0
    monkeypatch.setattr(driver, "position", _position)
    refused = server.post(_POINTED_AT[0], json=_POINTED_AT[1])
    assert (refused.status_code, refused.json()["failure_class"]) == (409, "camera_not_at_rest")
    assert driver.calibration == before


def test_an_older_request_does_not_turn_the_camera_after_pointed_at(scene, monkeypatch) -> None:
    """At rest it takes the camera at once, before its own lookup."""
    server, camera, aimed_at = scene
    storage = app.state.storage
    get_node = storage.get_node_by_id

    async def _both() -> tuple[httpx.Response, httpx.Response]:
        waits, gates = [], [asyncio.Event(), asyncio.Event()]

        async def _get_node(node_id: str):
            gate = gates[len(waits)] if len(waits) < 2 else None
            waits.append(node_id)
            if gate is not None:
                await gate.wait()
            return await get_node(node_id)

        monkeypatch.setattr(storage, "get_node_by_id", _get_node)
        older = asyncio.create_task(_post(f"{EFFECTOR}/aim", {"target": _RIGHT}))
        await _until(lambda: len(waits) == 1)
        pointed = asyncio.create_task(_post(*_POINTED_AT))
        await _until(lambda: len(waits) == 2)
        gates[0].set()
        refused = await older
        gates[1].set()
        return refused, await pointed

    refused, pointed = server.portal.call(_both)
    assert (refused.status_code, refused.json()["failure_class"]) == (409, "calibration")
    assert pointed.status_code == 200, pointed.json()
    assert (camera.starts, aimed_at) == ([], [])


# --- A held button ---------------------------------------------------------------------------------

_HOLD = {"direction": "Left", "speed": "slow", "hold_id": "press-1"}


def test_repeats_that_overtake_their_lookup_do_not_keep_a_hold_from_starting(scene, monkeypatch) -> None:
    server, camera, _ = scene
    storage = app.state.storage
    get_node = storage.get_node_by_id

    async def _slow(node_id: str):
        await asyncio.sleep(0.4)
        return await get_node(node_id)

    monkeypatch.setattr(storage, "get_node_by_id", _slow)

    async def _hold() -> list[int]:
        repeats = []
        for _ in range(8):
            repeats.append(asyncio.create_task(_post(f"{EFFECTOR}/move", _HOLD)))
            await asyncio.sleep(0.1)
        await _until(lambda: camera.starts or all(repeat.done() for repeat in repeats))
        return [(await repeat).status_code for repeat in repeats]

    assert server.portal.call(_hold) == [200] * 8
    assert camera.starts == ["Left"], "started once"
    server.post(f"{EFFECTOR}/stop", json={"hold_id": "press-1"})


_ENDS = {
    "let go": ("/stop", {"hold_id": "press-1"}),
    "stop": ("/stop", {}),
    "disarm": ("/disarm", {}),
    "a newer aim": ("/aim", {"target": _NO_GO}),
    "a newer hold": ("/move", {**_HOLD, "direction": "Right", "hold_id": "press-2"}),
}


@pytest.mark.parametrize("end", _ENDS)
@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 0, 2)], ids=str)
@pytest.mark.parametrize("looked_up_before", [0, 1, 2])
def test_what_ends_a_hold_wins_at_every_moment(scene, monkeypatch, end: str, order, looked_up_before: int) -> None:
    """Three repeats are looked up at once and finish in any order; the end comes between two of them."""
    server, camera, _ = scene
    storage = app.state.storage
    get_node = storage.get_node_by_id

    async def _run() -> None:
        gates, waiting = [asyncio.Event() for _ in range(3)], []

        async def _get_node(node_id: str):
            if len(waiting) < 3:
                gate = gates[len(waiting)]
                waiting.append(node_id)
                await gate.wait()
            return await get_node(node_id)

        monkeypatch.setattr(storage, "get_node_by_id", _get_node)
        repeats = []
        for count in range(3):
            repeats.append(asyncio.create_task(_post(f"{EFFECTOR}/move", _HOLD)))
            await _until(lambda: len(waiting) == count + 1)
        for number in order[:looked_up_before]:
            gates[number].set()
            assert (await repeats[number]).status_code == 200
        path, body = _ENDS[end]
        await _post(f"{EFFECTOR}{path}", body)
        started_before_the_end = camera.starts.count("Left")
        for number in order[looked_up_before:]:
            gates[number].set()
            assert (await repeats[number]).status_code == 409
        # One more, sent before the browser knew.
        assert (await _post(f"{EFFECTOR}/move", _HOLD)).status_code == 409
        await asyncio.sleep(0.1)
        assert camera.starts.count("Left") == started_before_the_end
        assert movement_state().is_moving == (end == "a newer hold")

    server.portal.call(_run)
    server.post(f"{EFFECTOR}/stop", json={})


def test_a_repeat_while_the_hold_waits_for_its_turn_does_not_end_it(scene) -> None:
    server, camera, _ = scene
    state = movement_state()

    async def _run() -> None:
        # Another request is just being let in.
        await state.start_lock.acquire()
        first = asyncio.create_task(_post(f"{EFFECTOR}/move", _HOLD))
        await _until(lambda: state.hold_id == "press-1")
        assert (await _post(f"{EFFECTOR}/move", _HOLD)).status_code == 200
        state.start_lock.release()
        assert (await first).status_code == 200
        await _until(lambda: camera.starts)

    server.portal.call(_run)
    server.post(f"{EFFECTOR}/stop", json={"hold_id": "press-1"})
