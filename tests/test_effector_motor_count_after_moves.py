"""A shift of the motor count is found by the first reading at rest after a move, or during it."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkHttpClient, ReolinkPosition
from minimappr.core.effectors.reolink_ptz import ReolinkPtzDriver
from tests.fake_reolink_camera import FAKE_CAMERA_PASSWORD
from tests.turning_reolink_camera import TurningReolinkCamera


def _at(pan: float) -> ReolinkPosition:
    return ReolinkPosition(round(pan) % 1600, 120, 26)


class _LateReadings(TurningReolinkCamera):
    late_seconds = 0.0

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        response = await super()._handle(request)
        if request.url.params["cmd"] == "GetPtzCurPos":
            await asyncio.sleep(self.late_seconds)
        return response

    def shift(self, counts: int) -> None:
        self._advance()
        self._pan = (self._pan + counts) % 1600


async def _connected(camera: TurningReolinkCamera) -> ReolinkPtzDriver:
    driver = ReolinkPtzDriver(
        effector_id="cam-1",
        client=ReolinkHttpClient(
            host="192.0.2.1", port=80, username="admin", password=FAKE_CAMERA_PASSWORD, transport=camera.transport()
        ),
    )
    await driver.connect()
    return driver


@pytest.mark.parametrize("shift", [30, 100, 476, -476])
def test_a_shift_at_rest_seconds_after_a_fast_move(shift: int) -> None:
    monitor = MotorCountMonitor()
    monitor.observe(_at(200), asked=9.0, answered=9.2)
    monitor.movement_started(48, PtzDirection.RIGHT, now=10.0)
    monitor.observe(_at(700), asked=11.0, answered=11.2)
    monitor.movement_stopped(11.3)
    assert not monitor.observe(_at(1000), asked=13.0, answered=13.2)
    assert monitor.observe(_at(1000 + shift), asked=20.0, answered=20.2)


def test_the_time_without_a_reading_does_not_count_as_turning() -> None:
    monitor = MotorCountMonitor()
    monitor.observe(_at(200), asked=9.0, answered=9.2)
    monitor.movement_started(6, PtzDirection.RIGHT, now=10.0)
    monitor.movement_stopped(11.0)
    assert monitor.observe(_at(249 + 100), asked=30.0, answered=30.2)


@pytest.mark.parametrize(("direction", "sign"), [(PtzDirection.LEFT, -1), (PtzDirection.RIGHT, 1)])
def test_a_count_that_runs_the_wrong_way(direction: PtzDirection, sign: int) -> None:
    monitor = MotorCountMonitor()
    monitor.observe(_at(800), asked=10.0, answered=10.2)
    monitor.movement_started(48, direction, now=10.3)
    assert not monitor.observe(_at(800 + sign * 300), asked=11.0, answered=11.2)
    assert monitor.observe(_at(800 + sign * (300 + 250) - sign * 476), asked=11.5, answered=12.5)


def test_a_shift_split_over_readings_is_found_against_the_last_rest() -> None:
    """Each reading alone allows for its own delay; together they cannot."""
    monitor = MotorCountMonitor()
    pan = 200.0
    monitor.observe(_at(pan), asked=10.0, answered=10.1)
    monitor.movement_started(20, PtzDirection.RIGHT, now=10.1)
    asked = 10.1
    for _ in range(8):
        # 100 counts more than the motor turned in half a second, answered half a second late.
        asked, pan = asked + 0.5, pan + 0.5 * 175 + 60
        monitor.observe(_at(pan), asked=asked, answered=asked + 0.5)
    assert monitor.jumped


@pytest.mark.asyncio
@pytest.mark.parametrize("shift", [30, 476])
async def test_a_shift_at_rest_after_an_aim(shift: int) -> None:
    camera = _LateReadings()
    driver = await _connected(camera)
    position = await driver.position()
    await driver.turn_to_counts((position.pan_counts + 300) % 1600, 200)
    await asyncio.sleep(1.5)
    assert not driver.motor_count_shifted
    camera.shift(shift)
    await driver._read_position()
    assert driver.motor_count_shifted
    await driver.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("late_seconds", [0.0, 0.2, 0.3])
@pytest.mark.parametrize("shift", [476, -476])
async def test_a_shift_during_an_aim(late_seconds: float, shift: int) -> None:
    camera = _LateReadings()
    driver = await _connected(camera)
    # The motor may have turned when it was connected, so the first reading at rest comes later.
    await asyncio.sleep(1.0)
    await driver.position()
    camera.late_seconds = late_seconds

    async def _shift_while_turning() -> None:
        while not camera.starts:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.6)
        camera.shift(shift)

    shifting = asyncio.create_task(_shift_while_turning())
    await asyncio.gather(driver.turn_to_counts(1000, 200), return_exceptions=True)
    await shifting
    await asyncio.sleep(1.2)
    await driver._read_position()
    assert driver.motor_count_shifted
    await driver.close()


def test_readings_asked_at_the_same_time_can_be_taken_in_the_other_order() -> None:
    monitor = MotorCountMonitor()
    monitor.movement_started(48, PtzDirection.RIGHT, now=9.0)
    # The first was taken at 10.4, the second at 10.1.
    assert not monitor.observe(_at(700), asked=10.0, answered=10.5)
    assert not monitor.observe(_at(550), asked=10.1, answered=10.6)
    assert not monitor.jumped


@pytest.mark.asyncio
async def test_a_camera_that_still_turns_when_it_is_connected_has_not_shifted() -> None:
    """A server that was killed left it turning. The Stop of the new connection takes a moment."""
    camera = _LateReadings()
    first = await _connected(camera)
    await first.start_moving(PtzDirection.LEFT, speed=64)
    second = await _connected(camera)
    for _ in range(12):
        await second._read_position()
        await asyncio.sleep(0.1)
    assert not second.motor_count_shifted
    await second.close()
    await first.close()
