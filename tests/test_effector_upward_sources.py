"""Whatever asks for an aim above the safe top: the camera goes as far as is safe, and the answer says so."""

from __future__ import annotations

import functools
import time

import pytest

from minimappr.main import app
from tests.follow_scene import (  # noqa: F401
    ACTIONS,
    EFFECTOR,
    client,
    movement_state,
    newest_row,
    put_track,
    quick_settings,
    server,
    start_following,
    wait_until,
)
from tests.turning_reolink_camera import TurningReolinkCamera

_ABOVE = [0.0, 1.0, 30.0]
_REASON = "target_above_safe_top"


@pytest.fixture
def camera() -> TurningReolinkCamera:
    camera = TurningReolinkCamera(1)
    camera.start_seconds, camera.stop_seconds, camera.halt_seconds = (0.37, 0.77), (0.2, 0.6), 0.25
    camera.put_at(tilt=330)
    return camera


def _aim(server) -> dict:  # noqa: F811
    return server.post(f"{EFFECTOR}/aim", json={"target": _ABOVE}).json()


def _cue(server) -> dict:  # noqa: F811
    aim = functools.partial(app.state.effector_manager.aim_and_capture, "cam-1", tuple(_ABOVE))
    result = server.portal.call(aim)
    return {"status": result.status, "failure_class": result.failure_class}


def _point(server) -> dict:  # noqa: F811
    put_track(server, 0.0, position_m=tuple(_ABOVE))
    server.post(ACTIONS, json={"action": "point_camera"})
    row = wait_until(lambda: (row := newest_row(server)) and not row["running"] and row, seconds=40.0)
    assert row["reason"].startswith("The target is higher than the camera can safely turn.")
    return row


@pytest.mark.parametrize("ask", [_aim, _cue, _point])
def test_an_aim_above_the_safe_top(server, camera, ask) -> None:  # noqa: F811
    answer = ask(server)
    assert not camera.flipped
    assert camera.highest_tilt < 440
    assert (answer["status"], answer["failure_class"]) == ("FAILED", _REASON)
    assert 406 <= camera.tilt < 440


def test_follow_ends_at_the_safe_top_and_does_not_chatter(server, camera) -> None:  # noqa: F811
    start_following(server, camera)
    put_track(server, 0.0, position_m=tuple(_ABOVE))
    row = wait_until(lambda: (row := newest_row(server)) and not row["running"] and row, seconds=40.0)
    assert (row["status"], row["failure_class"]) == ("FAILED", _REASON)
    wait_until(lambda: not movement_state().is_moving)
    starts = len(camera.starts)
    for _ in range(10):
        put_track(server, 0.0, position_m=tuple(_ABOVE))
        time.sleep(0.2)
    assert len(camera.starts) == starts
    assert not camera.flipped
    assert camera.highest_tilt < 440
