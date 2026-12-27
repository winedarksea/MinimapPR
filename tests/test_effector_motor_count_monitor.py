"""A motor count that shifts by itself is noticed; ordinary moves are not mistaken for one."""

from __future__ import annotations

import time

import pytest

from minimappr.core.effectors.closed_loop_slew import SlewError
from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkHttpClient, ReolinkPosition
from minimappr.core.effectors.reolink_ptz import ReolinkPtzDriver
from tests.fake_reolink_camera import FAKE_CAMERA_PASSWORD, FakeReolinkCamera


def _at(pan: float, tilt: float = 120) -> ReolinkPosition:
    return ReolinkPosition(round(pan) % 1600, round(tilt), 26)


_MEASURED_PAN_RATES = [(1, 13), (6, 49), (20, 175), (32, 306), (48, 501), (64, 704)]


@pytest.mark.parametrize(("speed", "counts_per_second"), _MEASURED_PAN_RATES)
def test_ordinary_turns_are_plausible(speed: int, counts_per_second: float) -> None:
    monitor = MotorCountMonitor()
    now, pan = 100.0, 1500.0
    monitor.observe(_at(pan), asked=now, answered=now)
    for read_seconds in (0.2, 0.3, 0.5, 1.2, 0.3):
        monitor.movement_started(speed)
        now, pan = now + read_seconds, pan + counts_per_second * read_seconds
        assert not monitor.observe(_at(pan), asked=now, answered=now)
    # It still coasts while Stop is on its way.
    monitor.movement_stopped(now + 0.1)
    assert not monitor.observe(_at(pan + 0.3 * counts_per_second), asked=now + 0.4, answered=now + 0.4)
    assert not monitor.observe(_at(pan + 0.3 * counts_per_second), asked=now + 5.0, answered=now + 5.0)
    assert not monitor.jumped


@pytest.mark.parametrize(("speed", "counts_per_second"), _MEASURED_PAN_RATES)
def test_a_late_answer_right_before_a_prompt_one_is_no_jump(speed: int, counts_per_second: float) -> None:
    """Stopped a real move at speed 48: two counts 0.3 s apart, answered almost together."""
    monitor = MotorCountMonitor()
    monitor.movement_started(speed)
    monitor.observe(_at(700), asked=9.65, answered=10.0)
    assert not monitor.observe(_at(700 + counts_per_second * 0.35), asked=10.0, answered=10.05)


@pytest.mark.parametrize("speed", [20, 32, 48])
def test_the_jump_seen_on_the_camera_is_noticed_during_a_turn(speed: int) -> None:
    monitor = MotorCountMonitor()
    monitor.observe(_at(990), asked=10.0, answered=10.0)
    monitor.movement_started(speed)
    assert not monitor.observe(_at(1020), asked=10.4, answered=10.4)
    assert monitor.observe(_at(1050 + 476), asked=10.8, answered=10.8)
    # Later readings follow the new count, but the shift stays known until it is cleared.
    assert not monitor.observe(_at(1050 + 520), asked=11.2, answered=11.2)
    assert monitor.jumped
    monitor.trust_again()
    assert not monitor.jumped


def test_a_count_that_changes_at_rest_is_noticed() -> None:
    monitor = MotorCountMonitor()
    monitor.observe(_at(200), asked=10.0, answered=10.0)
    assert not monitor.observe(_at(202), asked=15.0, answered=15.0)
    assert monitor.observe(_at(230), asked=20.0, answered=20.0)


@pytest.mark.asyncio
async def test_the_driver_stops_steering_by_a_shifted_count() -> None:
    camera = FakeReolinkCamera()
    driver = ReolinkPtzDriver(
        effector_id="cam-1",
        client=ReolinkHttpClient(
            host="192.0.2.1", port=80, username="admin", password=FAKE_CAMERA_PASSWORD, transport=camera.transport()
        ),
    )
    await driver.connect()
    epoch = driver.count_epoch
    await driver.position()
    camera.position["Ppos"] += 476
    started = time.monotonic()
    with pytest.raises(SlewError, match="position_jumped"):
        await driver.turn_to_counts(100, 120)
    assert time.monotonic() - started < 2.0
    assert driver.count_epoch is not epoch
    operations = [parameters["op"] for command, parameters in camera.commands if command == "PtzCtrl"]
    assert PtzDirection.LEFT.value not in operations and operations[-1] == "Stop"
    await driver.close()
