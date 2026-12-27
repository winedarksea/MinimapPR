"""Follow: every way it ends, on the real server, driver and motor loop with a fake camera that turns.

After each ending the track keeps moving for longer than the manual hold: a Follow that only
paused would aim again then.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from minimappr.core.effectors.base import ExecutionResult
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.main import app
from tests.alert_action_helpers import SECOND_NS
from tests.follow_scene import (  # noqa: F401
    ACTIONS,
    assert_ended,
    ASSUMED_DISTANCE,
    call_storage,
    CAMERA,
    camera,
    client,
    EFFECTOR,
    effector_status,
    ended_row,
    expire_tracks_after,
    FOLLOW,
    movement_state,
    newest_row,
    nothing_turns_any_more,
    place_at,
    press_stop,
    put_track,
    quick_settings,
    server,
    start_and_turn,
    start_following,
    wait_until,
    WATCHED_SECONDS,
)


def test_it_aims_again_as_the_track_moves(server: TestClient, camera) -> None:
    offer = next(offer for offer in server.get(ACTIONS).json()["actions"] if offer["action"] == FOLLOW["action"])
    assert (offer["available"], offer["label"], offer["aimed_at"]["basis"]) == (True, "Follow for up to 1 min", "live_track")
    start_following(server, camera)
    for bearing_deg in (40.0, 80.0):
        put_track(server, bearing_deg)
        wait_until(lambda: effector_status(server)["bearing_deg"] == pytest.approx(bearing_deg, abs=1.5))
    assert newest_row(server)["running"] is True
    press_stop(server)
    row = ended_row(server)
    assert row["aimed_at"]["position_m"] == pytest.approx(place_at(80.0)), "the last place, not the first"


# --- Stop ------------------------------------------------------------------------------------------


def test_stop_between_two_aims(server: TestClient, camera) -> None:
    start_following(server, camera)
    press_stop(server)
    assert_ended(server, camera, "stopped")


def test_stop_during_a_movement(server: TestClient, camera) -> None:
    start_and_turn(server, camera)
    press_stop(server)
    assert not movement_state().is_moving
    assert_ended(server, camera, "stopped")


@pytest.fixture
def held_zone_check(server: TestClient):
    """The zone check waits while ``release`` is not set, as it does for a slow database."""
    server.patch(f"{CAMERA}/safety", json={"no_go_zone_ids": ["neighbor"]})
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
    start_following(server, camera)
    release.clear()
    already = len(camera.starts)
    put_track(server, 120.0)
    assert reached.wait(5.0)
    press_stop(server)
    release.set()
    assert_ended(server, camera, "stopped")
    assert len(camera.starts) == already


def test_stop_before_the_first_aim(server: TestClient, camera, monkeypatch) -> None:
    storage = app.state.storage
    get_track = storage.get_track

    async def _get_track_as_someone_stops(track_id: str):
        await app.state.effector_manager.stop_movement("cam-1")
        return await get_track(track_id)

    monkeypatch.setattr(storage, "get_track", _get_track_as_someone_stops)
    answer = server.post(ACTIONS, json=FOLLOW)
    monkeypatch.undo()
    assert (answer.status_code, answer.json()["failure_class"]) == (409, "stopped")
    nothing_turns_any_more(server, camera)
    assert camera.starts == []


def test_stop_while_it_waits_for_the_rate_limit_before_the_first_aim(server: TestClient, camera) -> None:
    server.patch(f"{CAMERA}/safety", json={"min_action_interval_seconds": 1.0})
    assert server.post(f"{EFFECTOR}/aim", json={"target": place_at(20.0)}).status_code == 200
    put_track(server, 60.0)
    already = len(camera.starts)
    with ThreadPoolExecutor(1) as people:
        waiting = people.submit(server.post, ACTIONS, json=FOLLOW)
        wait_until(lambda: movement_state().follow is not None)
        press_stop(server)
        answer = waiting.result()
    assert (answer.status_code, answer.json()["failure_class"]) == (409, "stopped")
    nothing_turns_any_more(server, camera)
    assert len(camera.starts) == already


def test_two_stops(server: TestClient, camera) -> None:
    start_and_turn(server, camera)
    with ThreadPoolExecutor(2) as people:
        stops = [people.submit(server.post, f"{EFFECTOR}/stop", json={}) for _ in range(2)]
        assert [stop.result().status_code for stop in stops] == [200, 200]
    assert_ended(server, camera, "stopped")


def test_stop_while_the_camera_does_not_answer(server: TestClient, camera) -> None:
    """Follow is over when the request arrives, whatever becomes of the camera's answer."""
    start_following(server, camera)
    already = len(camera.starts)
    camera.answer_delays["Stop"] = 1.0
    with ThreadPoolExecutor(1) as people:
        stopping = people.submit(server.post, f"{EFFECTOR}/stop", json={})
        wait_until(lambda: movement_state().follow is None, seconds=0.5)
        assert not stopping.done()
        assert stopping.result().status_code == 200
    camera.answer_delays.clear()
    assert_ended(server, camera, "stopped")
    assert len(camera.starts) == already


# --- Other commands --------------------------------------------------------------------------------


@pytest.mark.parametrize("begin", [start_following, start_and_turn])
def test_holding_a_direction(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    moved = server.post(f"{EFFECTOR}/move", json={"direction": "Left", "speed": "slow", "hold_id": "press-1"})
    assert moved.status_code == 200, moved.json()
    server.post(f"{EFFECTOR}/stop", json={"hold_id": "press-1"})
    assert_ended(server, camera, "manual_move")


@pytest.mark.parametrize("begin", [start_following, start_and_turn])
def test_centering(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    assert server.post(f"{EFFECTOR}/center", json={"x": 0.3, "y": 0.5}).status_code == 200
    assert_ended(server, camera, "manual_move")


@pytest.mark.parametrize("begin", [start_following, start_and_turn])
def test_aiming(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    time.sleep(0.1)
    assert server.post(f"{EFFECTOR}/aim", json={"target": place_at(-30.0)}).status_code in (200, 409)
    assert_ended(server, camera, "manual_move")


def test_an_aim_that_is_refused_ends_it_too(server: TestClient, camera) -> None:
    """The person wants the camera; that this aim is not possible does not change that."""
    start_following(server, camera)
    server.patch(f"{CAMERA}/safety", json={"require_arm_for_action": True})
    aim = server.post(f"{EFFECTOR}/aim", json={"target": place_at(-30.0)})
    assert aim.json()["failure_class"] == "interlock:disarmed"
    assert_ended(server, camera, "manual_move")


def test_a_map_point_that_the_camera_cannot_know_leaves_it_running(server: TestClient, camera) -> None:
    """The scene sets no height above ground. That is known before anything is asked of the camera."""
    start_following(server, camera)
    aim = server.post(f"{EFFECTOR}/aim", json={"ground_target": [5.0, 5.0]})
    assert (aim.status_code, aim.json()["failure_class"]) == (409, "camera_height_unknown")
    put_track(server, 60.0)
    wait_until(lambda: effector_status(server)["bearing_deg"] == pytest.approx(60.0, abs=1.5))
    assert newest_row(server)["running"] is True


def test_an_aim_at_a_track_that_does_not_exist_ends_it_too(server: TestClient, camera) -> None:
    """It ends when the request arrives, not when the lookups are done."""
    start_following(server, camera)
    assert server.post(f"{EFFECTOR}/aim", json={"track_id": "nobody"}).status_code != 200
    assert_ended(server, camera, "manual_move")


def test_pointing_from_an_alert_that_is_refused(server: TestClient, camera) -> None:
    start_following(server, camera)
    server.patch(f"{CAMERA}/safety", json={"require_arm_for_action": True})
    assert server.post(ACTIONS, json={"action": "point_camera"}).json()["failure_class"] == "interlock:disarmed"
    history = server.get(ACTIONS).json()["history"]
    assert (history[1]["action"], history[1]["detail"]) == (FOLLOW["action"], "manual_move")
    nothing_turns_any_more(server, camera)


def test_pointing_from_an_alert(server: TestClient, camera) -> None:
    start_following(server, camera)
    time.sleep(0.1)
    server.post(ACTIONS, json={"action": "point_camera"})
    history = server.get(ACTIONS).json()["history"]
    assert (history[1]["action"], history[1]["detail"]) == (FOLLOW["action"], "manual_move")
    nothing_turns_any_more(server, camera)


def test_a_preset(server: TestClient, camera) -> None:
    """There is no preset command yet. Any kind of manual move goes through this call."""
    start_following(server, camera)

    async def _go_to_preset() -> ExecutionResult:
        return ExecutionResult(status="COMPLETED")

    run = app.state.effector_manager._movements.run
    assert server.portal.call(run, movement_state(), MovementOwner.MANUAL, _go_to_preset).status == "COMPLETED"
    assert_ended(server, camera, "manual_move")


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
    start_following(server, camera)
    server.request(method, f"{EFFECTOR}/calibration{path}", json=body)
    assert_ended(server, camera, "calibration")


# --- The camera ------------------------------------------------------------------------------------


@pytest.mark.parametrize("begin", [start_following, start_and_turn])
def test_disarming(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    assert server.post(f"{EFFECTOR}/disarm", json={}).status_code == 200
    assert_ended(server, camera, "disarmed")


def test_arming_again_does_not_restart_it(server: TestClient, camera) -> None:
    server.patch(f"{CAMERA}/safety", json={"require_arm_for_action": True})
    server.post(f"{EFFECTOR}/arm", json={})
    start_following(server, camera)
    server.post(f"{EFFECTOR}/disarm", json={})
    assert server.post(f"{EFFECTOR}/arm", json={}).status_code == 200
    assert_ended(server, camera, "disarmed")


@pytest.mark.parametrize("begin", [start_following, start_and_turn])
def test_registering_the_camera_again(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    node = call_storage(server, lambda storage: storage.get_node_by_id("cam-1"))
    server.portal.call(app.state.effector_manager.register_node, node)
    assert_ended(server, camera, "camera_replaced")


@pytest.mark.parametrize("begin", [start_following, start_and_turn])
def test_reconnecting_the_camera(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    manager = app.state.effector_manager
    server.portal.call(manager._connections.try_connect, manager._runtimes["cam-1"])
    assert_ended(server, camera, "camera_reconnected")


def test_deleting_the_camera(server: TestClient, camera) -> None:
    start_following(server, camera)
    assert server.delete(CAMERA).status_code == 409, "a camera that answers is in contact"
    assert server.portal.call(app.state.effector_manager.detach, "cam-1")
    already = len(camera.starts)
    assert ended_row(server)["detail"] == "camera_removed"
    put_track(server, 90.0)
    time.sleep(WATCHED_SECONDS)
    assert len(camera.starts) == already


# --- The track -------------------------------------------------------------------------------------


@pytest.mark.parametrize("track", [{"status": "dropped"}, None], ids=["dropped", "silent"])
def test_the_track_is_lost(server: TestClient, camera, track) -> None:
    start_following(server, camera)
    if track is not None:
        put_track(server, 60.0, **track)
    else:
        expire_tracks_after(1.0)
    assert_ended(server, camera, "track_lost")


@pytest.mark.parametrize(
    "heard",
    [{"capability_tier": "classification_only"}, {"detection": {"reporting_modality": "omni"}}],
    ids=["track says so", "call says so"],
)
def test_the_track_becomes_heard_only(server: TestClient, camera, heard) -> None:
    start_following(server, camera)
    already = len(camera.starts)
    put_track(server, 60.0, **heard)
    assert ended_row(server)["detail"] == "track_heard_only"
    assert len(camera.starts) == already
    assert_ended(server, camera, "track_heard_only")


def test_the_track_becomes_direction_only(server: TestClient, camera) -> None:
    start_following(server, camera)
    already = len(camera.starts)
    put_track(server, 60.0, detection=ASSUMED_DISTANCE)
    assert ended_row(server)["detail"] == "track_direction_only"
    assert len(camera.starts) == already
    assert_ended(server, camera, "track_direction_only")


def test_an_update_that_does_not_say_how_it_was_measured_is_not_aimed_at(server: TestClient, camera) -> None:
    # Read by the session when it starts, so it has to leave a slow computer time for that.
    expire_tracks_after(8.0)
    start_following(server, camera)
    already = len(camera.starts)
    put_track(server, 60.0, range_mode=None)
    time.sleep(0.4)
    assert (newest_row(server)["running"], len(camera.starts)) == (True, already)
    while newest_row(server)["running"]:
        put_track(server, 60.0, range_mode=None)
        time.sleep(0.1)
    assert len(camera.starts) == already
    assert "distance is not measured" in newest_row(server)["reason"], "the track itself is not lost"
    assert_ended(server, camera, "track_not_measured")


def test_another_track_of_the_same_species_does_not_take_over(server: TestClient, camera) -> None:
    start_following(server, camera)
    already = len(camera.starts)
    expire_tracks_after(1.0)
    while newest_row(server)["running"]:
        put_track(server, 60.0, id="trk-2")
        time.sleep(0.1)
    assert (newest_row(server)["detail"], len(camera.starts)) == ("track_lost", already)
    nothing_turns_any_more(server, camera)


def test_the_same_number_for_a_new_track_does_not_take_over(server: TestClient, camera) -> None:
    start_following(server, camera)
    already = len(camera.starts)
    put_track(server, 60.0, first_seen_ns=time.time_ns())
    assert ended_row(server)["detail"] == "track_lost"
    assert len(camera.starts) == already


# --- Refusals --------------------------------------------------------------------------------------


def test_a_no_go_zone_ends_it_at_the_first_refusal(server: TestClient, camera, monkeypatch) -> None:
    start_following(server, camera)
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
    server.patch(f"{CAMERA}/safety", json={"no_go_zone_ids": ["neighbor"]})
    put_track(server, 60.0)
    row = ended_row(server)
    assert (row["status"], row["failure_class"], row["detail"]) == ("REJECTED", "interlock:no_go_zone", "followed_until_refused")
    nothing_turns_any_more(server, camera)
    assert (len(camera.starts), len(asked)) == (already, 1), "asked once, never again"
    assert effector_status(server)["follow"]["ended_reason"] == "interlock:no_go_zone"


def test_a_camera_that_refuses_to_move_is_not_asked_again(server: TestClient, camera) -> None:
    start_following(server, camera)
    camera.refused_commands.add("PtzCtrl")
    put_track(server, 60.0)
    row = ended_row(server)
    assert (row["status"], row["failure_class"], row["detail"]) == ("FAILED", "command_refused", "followed_until_refused")
    camera.refused_commands.clear()
    nothing_turns_any_more(server, camera)


# --- Time and the server ---------------------------------------------------------------------------


@pytest.mark.parametrize("begin", [start_following, start_and_turn])
def test_the_time_limit(server: TestClient, camera, begin) -> None:
    begin(server, camera)
    follow = movement_state().follow
    server.portal.call(follow._time_limit._callback, *follow._time_limit._args)
    assert_ended(server, camera, "follow_time_limit")


def test_the_time_limit_comes_by_itself(server: TestClient, camera) -> None:
    config = app.state.effector_manager._config
    config.follow = replace(config.follow, time_limit_seconds=4.0)
    start_following(server, camera)
    bearing_deg, give_up = 0.0, time.monotonic() + 10.0
    while newest_row(server)["running"]:
        assert time.monotonic() < give_up, "nothing ended it"
        bearing_deg += 5.0
        put_track(server, bearing_deg)
        time.sleep(0.1)
    row = newest_row(server)
    assert 4.0 <= (row["finished_ns"] - row["requested_ns"]) / SECOND_NS < 7.0
    assert_ended(server, camera, "follow_time_limit")


def _raw_rows(tmp_path) -> list[tuple]:
    with sqlite3.connect(tmp_path / "test.db") as database:
        return database.execute("SELECT status, detail FROM alert_actions").fetchall()


@pytest.mark.parametrize("begin", [start_following, start_and_turn])
def test_shutting_the_server_down(server: TestClient, camera, tmp_path, begin) -> None:
    begin(server, camera)
    server.exit_stack.close()
    assert _raw_rows(tmp_path) == [("COMPLETED", "server_shutdown")]
    already = len(camera.starts)
    time.sleep(WATCHED_SECONDS)
    assert len(camera.starts) == already


def test_a_server_that_starts_again_after_a_crash_does_not_resume_it(server: TestClient, camera, tmp_path) -> None:
    start_following(server, camera)
    crashed = tmp_path / "crashed.db"
    with sqlite3.connect(tmp_path / "test.db") as database, sqlite3.connect(crashed) as copy:
        database.backup(copy)
    server.exit_stack.close()
    with sqlite3.connect(crashed) as copy, sqlite3.connect(tmp_path / "test.db") as database:
        copy.backup(database)
    camera.commands.clear()
    with TestClient(app) as again:
        row = newest_row(again)
        assert (row["status"], row["running"]) == ("UNFINISHED", False)
        wait_until(lambda: effector_status(again)["state"] == "idle")
        nothing_turns_any_more(again, camera)
        assert effector_status(again)["follow"] is None
    assert camera.starts == []
