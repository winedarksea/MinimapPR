"""Follow: every way it ends, on the real server, driver and motor loop with a fake camera that turns.

After each ending the track keeps moving for longer than the manual hold: a Follow that only
paused would aim again then.
"""

from __future__ import annotations

import asyncio
import functools
import math
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.main import app
from tests.alert_action_helpers import SECOND_NS, evidence, store_alert, store_located_track
from tests.test_effector_routes import _node_body, client  # noqa: F401
from tests.turning_reolink_camera import TurningReolinkCamera

_CAMERA = "/api/v1/nodes/cam-1"
_EFFECTOR = f"{_CAMERA}/effector"
_ACTIONS = "/api/v1/alerts/alr-1/actions"
_FOLLOW = {"action": "follow_with_camera"}
_MANUAL_HOLD_SECONDS = 0.4
_WATCHED_SECONDS = 1.2
_ASSUMED = {"feature_summary": {"localization_range_projection_mode": "range_bearing_projected"}}


@pytest.fixture(autouse=True)
def quick_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in {
        "MANUAL_HOLD_SECONDS": _MANUAL_HOLD_SECONDS,
        "MIN_SLEW_INTERVAL_SECONDS": 0.05,
        "FOLLOW_REAIM_INTERVAL_SECONDS": 0.1,
        "FOLLOW_TIME_LIMIT_SECONDS": 60.0,
        "SLEW_DWELL_SECONDS": 0.1,
        "AIM_MAX_TARGET_AGE_SECONDS": 3.0,
    }.items():
        monkeypatch.setenv(f"MINIMAPPR_EFFECTOR_{name}", str(value))


@pytest.fixture
def camera() -> TurningReolinkCamera:
    return TurningReolinkCamera()


@pytest.fixture
def server(client: TestClient, camera: TurningReolinkCamera) -> TestClient:  # noqa: F811
    assert client.post("/api/v1/nodes", json=_node_body()).status_code == 201
    pointed = client.post(f"{_EFFECTOR}/calibration/pointed-at", json={"point": [0.0, 5.0]})
    assert pointed.status_code == 200, pointed.json()
    _put_track(client, 0.0)
    _stored(client, store_alert, track_id="trk-1", heard=evidence(position_m=_at(0.0)), timestamp_ns=time.time_ns())
    camera.commands.clear()
    return client


def _stored(server: TestClient, call, *args, **kwargs):
    return server.portal.call(functools.partial(call, app.state.storage, *args, **kwargs))


def _at(bearing_deg: float) -> list[float]:
    return [20.0 * math.sin(math.radians(bearing_deg)), 20.0 * math.cos(math.radians(bearing_deg)), 2.0]


def _put_track(server: TestClient, bearing_deg: float, *, detection: dict | None = None, **track) -> None:
    """The track is heard now, there. ``first_seen_ns`` stays, as in the tracker."""
    _stored(
        server,
        store_located_track,
        detection={"id": f"det-{uuid.uuid4().hex}", **(detection or {})},
        **{"first_seen_ns": 1, "position_m": tuple(_at(bearing_deg)), "label": "coyote", **track},
    )


def _movement():
    return app.state.effector_manager._runtimes["cam-1"].movement


def _until(condition, *, seconds: float = 8.0):
    deadline = time.monotonic() + seconds
    while not (found := condition()):
        assert time.monotonic() < deadline, "waited in vain"
        time.sleep(0.01)
    return found


def _row(server: TestClient) -> dict:
    return server.get(_ACTIONS).json()["history"][0]


def _ended_row(server: TestClient) -> dict:
    return _until(lambda: (row := _row(server)) and not row["running"] and row)


def _status(server: TestClient) -> dict:
    return server.get(f"{_EFFECTOR}/status").json()["status"]


def _start(server: TestClient, camera) -> None:
    """Following, and at rest between two aims."""
    answer = server.post(_ACTIONS, json=_FOLLOW)
    assert (answer.status_code, answer.json()["status"], answer.json()["running"]) == (202, "UNFINISHED", True), answer.json()
    assert _movement().follow is not None and not _movement().is_moving
    assert _status(server)["follow"]["active"] is True


def _turning(server: TestClient, camera) -> None:
    """Following, and in the middle of a long turn."""
    _start(server, camera)
    already = len(camera.starts)
    _put_track(server, 120.0)
    _until(lambda: len(camera.starts) > already)
    assert _movement().is_moving


def _nothing_turns_any_more(server: TestClient, camera) -> None:
    _until(lambda: not _movement().is_moving)
    already, until = len(camera.starts), time.monotonic() + _WATCHED_SECONDS
    assert _WATCHED_SECONDS > 2 * _MANUAL_HOLD_SECONDS
    bearing_deg = 30.0
    while time.monotonic() < until:
        _put_track(server, bearing_deg)
        bearing_deg += 30.0
        time.sleep(0.1)
    assert camera.starts[already:] == []
    assert _movement().follow is None


def _assert_ended(server: TestClient, camera, reason: str) -> None:
    row = _ended_row(server)
    assert (row["status"], row["detail"], row["failure_class"]) == ("COMPLETED", reason, None)
    assert row["reason"].endswith(".")
    _nothing_turns_any_more(server, camera)
    follow = _status(server)["follow"]
    assert (follow["active"], follow["ended_reason"], follow["ended_reason_text"]) == (False, reason, row["reason"])


def _stop(server: TestClient) -> None:
    assert server.post(f"{_EFFECTOR}/stop", json={}).status_code == 200


def test_it_aims_again_as_the_track_moves(server: TestClient, camera) -> None:
    offer = next(offer for offer in server.get(_ACTIONS).json()["actions"] if offer["action"] == _FOLLOW["action"])
    assert (offer["available"], offer["label"], offer["aimed_at"]["basis"]) == (True, "Follow for up to 1 min", "live_track")
    _start(server, camera)
    for bearing_deg in (40.0, 80.0):
        _put_track(server, bearing_deg)
        _until(lambda: _status(server)["bearing_deg"] == pytest.approx(bearing_deg, abs=1.5))
    assert _row(server)["running"] is True
    _stop(server)
    row = _ended_row(server)
    assert row["aimed_at"]["position_m"] == pytest.approx(_at(80.0)), "the last place, not the first"


# --- Stop ------------------------------------------------------------------------------------------


def test_stop_between_two_aims(server: TestClient, camera) -> None:
    _start(server, camera)
    _stop(server)
    _assert_ended(server, camera, "stopped")


def test_stop_during_a_movement(server: TestClient, camera) -> None:
    _turning(server, camera)
    _stop(server)
    assert not _movement().is_moving
    _assert_ended(server, camera, "stopped")


@pytest.fixture
def held_zone_check(server: TestClient):
    """The zone check waits while ``release`` is not set, as it does for a slow database."""
    server.patch(f"{_CAMERA}/safety", json={"no_go_zone_ids": ["neighbor"]})
    manager = app.state.effector_manager
    reached, release = threading.Event(), threading.Event()
    release.set()

    async def _zones(target_m) -> set[str]:
        if not release.is_set():
            reached.set()
            while not release.is_set():
                await asyncio.sleep(0.005)
        return set()

    manager._target_zone_resolver = _zones
    yield reached, release
    release.set()


def test_stop_during_the_safety_check(server: TestClient, camera, held_zone_check) -> None:
    reached, release = held_zone_check
    _start(server, camera)
    release.clear()
    already = len(camera.starts)
    _put_track(server, 120.0)
    assert reached.wait(5.0)
    _stop(server)
    release.set()
    _assert_ended(server, camera, "stopped")
    assert len(camera.starts) == already


def test_stop_before_the_first_aim(server: TestClient, camera, monkeypatch) -> None:
    storage = app.state.storage
    get_track = storage.get_track

    async def _get_track_as_someone_stops(track_id: str):
        await app.state.effector_manager.stop_movement("cam-1")
        return await get_track(track_id)

    monkeypatch.setattr(storage, "get_track", _get_track_as_someone_stops)
    answer = server.post(_ACTIONS, json=_FOLLOW)
    monkeypatch.undo()
    assert (answer.status_code, answer.json()["failure_class"]) == (409, "stopped")
    _nothing_turns_any_more(server, camera)
    assert camera.starts == []


def test_stop_while_it_waits_for_the_rate_limit_before_the_first_aim(server: TestClient, camera) -> None:
    server.patch(f"{_CAMERA}/safety", json={"min_action_interval_seconds": 1.0})
    assert server.post(f"{_EFFECTOR}/aim", json={"target": _at(20.0)}).status_code == 200
    _put_track(server, 60.0)
    already = len(camera.starts)
    with ThreadPoolExecutor(1) as people:
        waiting = people.submit(server.post, _ACTIONS, json=_FOLLOW)
        _until(lambda: _movement().follow is not None)
        _stop(server)
        answer = waiting.result()
    assert (answer.status_code, answer.json()["failure_class"]) == (409, "stopped")
    _nothing_turns_any_more(server, camera)
    assert len(camera.starts) == already


def test_two_stops(server: TestClient, camera) -> None:
    _turning(server, camera)
    with ThreadPoolExecutor(2) as people:
        stops = [people.submit(server.post, f"{_EFFECTOR}/stop", json={}) for _ in range(2)]
        assert [stop.result().status_code for stop in stops] == [200, 200]
    _assert_ended(server, camera, "stopped")


def test_stop_while_the_camera_does_not_answer(server: TestClient, camera) -> None:
    """Follow is over when the request arrives, whatever becomes of the camera's answer."""
    _start(server, camera)
    already = len(camera.starts)
    camera.answer_delays["Stop"] = 1.0
    with ThreadPoolExecutor(1) as people:
        stopping = people.submit(server.post, f"{_EFFECTOR}/stop", json={})
        _until(lambda: _movement().follow is None, seconds=0.5)
        assert not stopping.done()
        assert stopping.result().status_code == 200
    camera.answer_delays.clear()
    _assert_ended(server, camera, "stopped")
    assert len(camera.starts) == already


# --- Other commands --------------------------------------------------------------------------------


@pytest.mark.parametrize("begin", [_start, _turning])
def test_holding_a_direction(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    moved = server.post(f"{_EFFECTOR}/move", json={"direction": "Left", "speed": "slow", "hold_id": "press-1"})
    assert moved.status_code == 200, moved.json()
    server.post(f"{_EFFECTOR}/stop", json={"hold_id": "press-1"})
    _assert_ended(server, camera, "manual_move")


@pytest.mark.parametrize("begin", [_start, _turning])
def test_centering(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    assert server.post(f"{_EFFECTOR}/center", json={"x": 0.3, "y": 0.5}).status_code == 200
    _assert_ended(server, camera, "manual_move")


@pytest.mark.parametrize("begin", [_start, _turning])
def test_aiming(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    time.sleep(0.1)
    assert server.post(f"{_EFFECTOR}/aim", json={"target": _at(-30.0)}).status_code in (200, 409)
    _assert_ended(server, camera, "manual_move")


def test_an_aim_that_is_refused_ends_it_too(server: TestClient, camera) -> None:
    """The person wants the camera; that this aim is not possible does not change that."""
    _start(server, camera)
    server.patch(f"{_CAMERA}/safety", json={"require_arm_for_action": True})
    aim = server.post(f"{_EFFECTOR}/aim", json={"target": _at(-30.0)})
    assert aim.json()["failure_class"] == "interlock:disarmed"
    _assert_ended(server, camera, "manual_move")


def test_an_aim_at_a_track_that_does_not_exist_ends_it_too(server: TestClient, camera) -> None:
    """It ends when the request arrives, not when the lookups are done."""
    _start(server, camera)
    assert server.post(f"{_EFFECTOR}/aim", json={"track_id": "nobody"}).status_code != 200
    _assert_ended(server, camera, "manual_move")


def test_pointing_from_an_alert_that_is_refused(server: TestClient, camera) -> None:
    _start(server, camera)
    server.patch(f"{_CAMERA}/safety", json={"require_arm_for_action": True})
    assert server.post(_ACTIONS, json={"action": "point_camera"}).json()["failure_class"] == "interlock:disarmed"
    history = server.get(_ACTIONS).json()["history"]
    assert (history[1]["action"], history[1]["detail"]) == (_FOLLOW["action"], "manual_move")
    _nothing_turns_any_more(server, camera)


def test_pointing_from_an_alert(server: TestClient, camera) -> None:
    _start(server, camera)
    time.sleep(0.1)
    server.post(_ACTIONS, json={"action": "point_camera"})
    history = server.get(_ACTIONS).json()["history"]
    assert (history[1]["action"], history[1]["detail"]) == (_FOLLOW["action"], "manual_move")
    _nothing_turns_any_more(server, camera)


def test_a_preset(server: TestClient, camera) -> None:
    """There is no preset command yet. Any kind of manual move goes through this call."""
    _start(server, camera)

    async def _go_to_preset() -> ExecutionResult:
        return ExecutionResult(status="COMPLETED")

    run = app.state.effector_manager._movements.run
    assert server.portal.call(run, _movement(), MovementOwner.MANUAL, _go_to_preset).status == "COMPLETED"
    _assert_ended(server, camera, "manual_move")


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/survey", {}),
        ("POST", "/check", {}),
        ("POST", "/pointed-at", {"point": [0.0, 5.0]}),
        ("DELETE", "", None),
    ],
    ids=["survey", "check", "pointed-at", "clear"],
)
def test_calibration(server: TestClient, camera, method: str, path: str, body) -> None:
    _start(server, camera)
    server.request(method, f"{_EFFECTOR}/calibration{path}", json=body)
    _assert_ended(server, camera, "calibration")


# --- The camera ------------------------------------------------------------------------------------


@pytest.mark.parametrize("begin", [_start, _turning])
def test_disarming(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    assert server.post(f"{_EFFECTOR}/disarm", json={}).status_code == 200
    _assert_ended(server, camera, "disarmed")


def test_arming_again_does_not_restart_it(server: TestClient, camera) -> None:
    server.patch(f"{_CAMERA}/safety", json={"require_arm_for_action": True})
    server.post(f"{_EFFECTOR}/arm", json={})
    _start(server, camera)
    server.post(f"{_EFFECTOR}/disarm", json={})
    assert server.post(f"{_EFFECTOR}/arm", json={}).status_code == 200
    _assert_ended(server, camera, "disarmed")


@pytest.mark.parametrize("begin", [_start, _turning])
def test_registering_the_camera_again(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    node = _stored(server, lambda storage: storage.get_node_by_id("cam-1"))
    server.portal.call(app.state.effector_manager.register_node, node)
    _assert_ended(server, camera, "camera_replaced")


@pytest.mark.parametrize("begin", [_start, _turning])
def test_reconnecting_the_camera(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    manager = app.state.effector_manager
    server.portal.call(manager._connections.try_connect, manager._runtimes["cam-1"])
    _assert_ended(server, camera, "camera_reconnected")


def test_deleting_the_camera(server: TestClient, camera) -> None:
    _start(server, camera)
    assert server.delete(_CAMERA).status_code == 200
    already = len(camera.starts)
    assert _ended_row(server)["detail"] == "camera_removed"
    _put_track(server, 90.0)
    time.sleep(_WATCHED_SECONDS)
    assert len(camera.starts) == already


# --- The track -------------------------------------------------------------------------------------


@pytest.mark.parametrize("track", [{"status": "dropped"}, None], ids=["dropped", "silent"])
def test_the_track_is_lost(server: TestClient, camera, track) -> None:
    _start(server, camera)
    if track is not None:
        _put_track(server, 60.0, **track)
    _assert_ended(server, camera, "track_lost")


@pytest.mark.parametrize(
    "heard",
    [{"capability_tier": "classification_only"}, {"detection": {"reporting_modality": "omni"}}],
    ids=["track says so", "call says so"],
)
def test_the_track_becomes_heard_only(server: TestClient, camera, heard) -> None:
    _start(server, camera)
    already = len(camera.starts)
    _put_track(server, 60.0, **heard)
    assert _ended_row(server)["detail"] == "track_heard_only"
    assert len(camera.starts) == already
    _assert_ended(server, camera, "track_heard_only")


def test_the_track_becomes_direction_only(server: TestClient, camera) -> None:
    _start(server, camera)
    already = len(camera.starts)
    _put_track(server, 60.0, detection=_ASSUMED)
    assert _ended_row(server)["detail"] == "track_direction_only"
    assert len(camera.starts) == already
    _assert_ended(server, camera, "track_direction_only")


def test_an_update_that_does_not_say_how_it_was_measured_is_not_aimed_at(server: TestClient, camera) -> None:
    _start(server, camera)
    already = len(camera.starts)
    _put_track(server, 60.0, range_mode=None)
    time.sleep(0.4)
    assert (_row(server)["running"], len(camera.starts)) == (True, already)
    while _row(server)["running"]:
        _put_track(server, 60.0, range_mode=None)
        time.sleep(0.1)
    assert len(camera.starts) == already
    _assert_ended(server, camera, "track_lost")


def test_another_track_of_the_same_species_does_not_take_over(server: TestClient, camera) -> None:
    _start(server, camera)
    already = len(camera.starts)
    while _row(server)["running"]:
        _put_track(server, 60.0, id="trk-2")
        time.sleep(0.1)
    assert (_row(server)["detail"], len(camera.starts)) == ("track_lost", already)
    _nothing_turns_any_more(server, camera)


def test_the_same_number_for_a_new_track_does_not_take_over(server: TestClient, camera) -> None:
    _start(server, camera)
    already = len(camera.starts)
    _put_track(server, 60.0, first_seen_ns=time.time_ns())
    assert _ended_row(server)["detail"] == "track_lost"
    assert len(camera.starts) == already


# --- Refusals --------------------------------------------------------------------------------------


def test_a_no_go_zone_ends_it_at_the_first_refusal(server: TestClient, camera, monkeypatch) -> None:
    _start(server, camera)
    already, asked = len(camera.starts), []
    manager = app.state.effector_manager
    slew_to_target = manager.slew_to_target

    async def _slew(node_id: str, target_m, **options) -> ExecutionResult:
        asked.append(target_m)
        return await slew_to_target(node_id, target_m, **options)

    async def _zones(target_m) -> set[str]:
        return {"neighbor"}

    monkeypatch.setattr(manager, "slew_to_target", _slew)
    manager._target_zone_resolver = _zones
    server.patch(f"{_CAMERA}/safety", json={"no_go_zone_ids": ["neighbor"]})
    _put_track(server, 60.0)
    row = _ended_row(server)
    assert (row["status"], row["failure_class"], row["detail"]) == ("REJECTED", "interlock:no_go_zone", "followed_until_refused")
    _nothing_turns_any_more(server, camera)
    assert (len(camera.starts), len(asked)) == (already, 1), "asked once, never again"
    assert _status(server)["follow"]["ended_reason"] == "interlock:no_go_zone"


def test_a_camera_that_refuses_to_move_is_not_asked_again(server: TestClient, camera) -> None:
    _start(server, camera)
    camera.refused_commands.add("PtzCtrl")
    _put_track(server, 60.0)
    row = _ended_row(server)
    assert (row["status"], row["failure_class"], row["detail"]) == ("FAILED", "command_refused", "followed_until_refused")
    camera.refused_commands.clear()
    _nothing_turns_any_more(server, camera)


# --- Time and the server ---------------------------------------------------------------------------


@pytest.mark.parametrize("begin", [_start, _turning])
def test_the_time_limit(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    follow = _movement().follow
    server.portal.call(follow._time_limit._callback, *follow._time_limit._args)
    _assert_ended(server, camera, "follow_time_limit")


def test_the_time_limit_comes_by_itself(server: TestClient, camera) -> None:
    config = app.state.effector_manager._config
    config.follow = replace(config.follow, time_limit_seconds=4.0)
    _start(server, camera)
    bearing_deg, give_up = 0.0, time.monotonic() + 10.0
    while _row(server)["running"]:
        assert time.monotonic() < give_up, "nothing ended it"
        bearing_deg += 5.0
        _put_track(server, bearing_deg)
        time.sleep(0.1)
    row = _row(server)
    assert 4.0 <= (row["finished_ns"] - row["requested_ns"]) / SECOND_NS < 7.0
    _assert_ended(server, camera, "follow_time_limit")


def _raw_rows(tmp_path) -> list[tuple]:
    with sqlite3.connect(tmp_path / "test.db") as database:
        return database.execute("SELECT status, detail FROM alert_actions").fetchall()


@pytest.mark.parametrize("begin", [_start, _turning])
def test_shutting_the_server_down(server: TestClient, camera, tmp_path, begin) -> None:
    begin(server, camera)
    server.exit_stack.close()
    assert _raw_rows(tmp_path) == [("COMPLETED", "server_shutdown")]
    already = len(camera.starts)
    time.sleep(_WATCHED_SECONDS)
    assert len(camera.starts) == already


def test_a_server_that_starts_again_after_a_crash_does_not_resume_it(server: TestClient, camera, tmp_path) -> None:
    _start(server, camera)
    crashed = tmp_path / "crashed.db"
    with sqlite3.connect(tmp_path / "test.db") as database, sqlite3.connect(crashed) as copy:
        database.backup(copy)
    server.exit_stack.close()
    with sqlite3.connect(crashed) as copy, sqlite3.connect(tmp_path / "test.db") as database:
        copy.backup(database)
    camera.commands.clear()
    with TestClient(app) as again:
        row = _row(again)
        assert (row["status"], row["running"]) == ("UNFINISHED", False)
        _until(lambda: _status(again)["state"] == "idle")
        _nothing_turns_any_more(again, camera)
        assert _status(again)["follow"] is None
    assert camera.starts == []
