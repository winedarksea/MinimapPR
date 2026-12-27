"""The highest place where the camera can point, from what it told and what was ordered."""

from __future__ import annotations

import pytest

from minimappr.core.effectors.closed_loop_slew import TILT_AXIS
from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkPosition

_RATE = 1.15 * TILT_AXIS.rate(10)


def _tell(monitor: MotorCountMonitor, tilt: int, asked: float, *, pan: int = 25) -> None:
    monitor.observe(ReolinkPosition(pan, tilt, 26), asked=asked, answered=asked + 0.3)


def _move(monitor: MotorCountMonitor, direction: PtzDirection, began: float, stopped: float) -> None:
    monitor.movement_started(10, direction, now=began)
    monitor.start_accepted()
    monitor.stop_answered(sent=stopped)
    monitor.movement_stopped(stopped)


@pytest.fixture
def monitor() -> MotorCountMonitor:
    monitor = MotorCountMonitor()
    _tell(monitor, 200, 0.0)
    _move(monitor, PtzDirection.UP, 10.0, 12.0)
    return monitor


def test_a_position_that_followed_soon_is_believed_soon(monitor) -> None:
    assert monitor.highest_possible_tilt(12.2) == pytest.approx(200 + 2.15 * _RATE, abs=2)
    _tell(monitor, 220, 11.0)
    _tell(monitor, 280, 12.1)
    _tell(monitor, 280, 13.5)
    assert monitor.highest_possible_tilt(13.8) == 280


def test_the_same_place_for_ever_does_not_lower_it_and_neither_does_another_order(monitor) -> None:
    highest = monitor.highest_possible_tilt(13.0)
    for second in range(14, 60, 5):
        _tell(monitor, 200, float(second))
    _move(monitor, PtzDirection.LEFT, 60.0, 61.0)
    _move(monitor, PtzDirection.DOWN, 62.0, 63.0)
    # Only the tilt stands still.
    _tell(monitor, 200, 64.0, pan=1590)
    assert monitor.highest_possible_tilt(70.0) == pytest.approx(highest)
    _move(monitor, PtzDirection.UP, 80.0, 81.0)
    assert monitor.highest_possible_tilt(90.0) > highest + _RATE
    _tell(monitor, 200, 91.0, pan=1590)
    assert monitor.unseen_upward_moves == 2


def test_a_position_from_seconds_ago_does_not_lower_it() -> None:
    """Told 4 s late: on the way up of the first move, while the second is long over."""
    monitor = MotorCountMonitor()
    _tell(monitor, 200, 0.0)
    _move(monitor, PtzDirection.UP, 10.0, 11.0)
    _move(monitor, PtzDirection.LEFT, 11.5, 12.0)
    _move(monitor, PtzDirection.UP, 12.5, 13.5)
    _tell(monitor, 220, 14.5)
    assert monitor.highest_possible_tilt(14.8) >= 200 + 2 * 46


def test_somebody_else_moved_it_higher(monitor) -> None:
    _tell(monitor, 400, 13.0)
    assert monitor.highest_possible_tilt(13.3) >= 400


def test_an_unanswered_start_that_nothing_shows_is_forgotten_after_a_while() -> None:
    monitor = MotorCountMonitor()
    _tell(monitor, 200, 0.0)
    monitor.movement_started(10, PtzDirection.UP, now=10.0)
    monitor.movement_stopped(11.0)
    _tell(monitor, 200, 17.0)
    assert monitor.highest_possible_tilt(17.3) > 200
    _tell(monitor, 200, 40.0)
    assert monitor.highest_possible_tilt(40.3) == 200


def _stop(monitor: MotorCountMonitor, sent: float, answered: float) -> None:
    monitor.stop_answered(sent=sent)
    monitor.movement_stopped(answered)


def test_a_place_told_while_the_stop_was_under_way_can_be_the_last_one(monitor) -> None:
    """The reading was asked before the Stop was answered, and took its count when the motor rested already."""
    monitor.movement_started(10, PtzDirection.UP, now=20.0)
    monitor.start_accepted()
    _tell(monitor, 280, 19.0)
    # Told by 21.3, and the Stop left at 21.0.
    _tell(monitor, 310, 21.0)
    _stop(monitor, 21.0, 21.6)
    _tell(monitor, 310, 23.0)
    _tell(monitor, 310, 30.0)
    assert monitor.highest_possible_tilt(30.3) == 310


def test_a_stop_that_a_start_may_have_overtaken_ends_it_when_the_position_stands_still(monitor) -> None:
    _tell(monitor, 280, 19.0)
    monitor.movement_started(10, PtzDirection.UP, now=20.0)
    monitor.start_accepted()
    monitor.stop_answered(sent=20.6)
    _tell(monitor, 300, 21.0)
    # Only this one is beyond doubt.
    _stop(monitor, 22.0, 22.5)
    _tell(monitor, 300, 23.0)
    _tell(monitor, 300, 30.0)
    assert monitor.highest_possible_tilt(30.3) == 300


def test_a_place_that_stood_still_before_the_stop_left_does_not_count_as_the_last_one(monitor) -> None:
    _tell(monitor, 280, 19.0)
    monitor.movement_started(10, PtzDirection.UP, now=20.0)
    monitor.start_accepted()
    _tell(monitor, 290, 20.5)
    _stop(monitor, 22.0, 22.5)
    _tell(monitor, 290, 23.0)
    _tell(monitor, 290, 30.0)
    assert monitor.highest_possible_tilt(30.3) >= 290 + 1.9 * _RATE
