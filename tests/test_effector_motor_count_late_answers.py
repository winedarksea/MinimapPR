"""A slow camera or server is no shifted motor count: that would refuse every aim until a recalibration."""

from __future__ import annotations

import asyncio
import random

import httpx
import pytest

from minimappr.core.effectors.motor_count_monitor import MotorCountMonitor
from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkHttpClient, ReolinkPosition
from minimappr.core.effectors.reolink_ptz import ReolinkMovementConfig, ReolinkPtzDriver
from tests.fake_reolink_camera import FAKE_CAMERA_PASSWORD
from tests.turning_reolink_camera import TurningReolinkCamera

_COUNTS_PER_SECOND_AT_48 = 501


def _at(pan: float) -> ReolinkPosition:
    return ReolinkPosition(round(pan) % 1600, 120, 26)


# --- The monitor -----------------------------------------------------------------------------------


def test_a_reading_from_the_turn_that_is_answered_long_after_it() -> None:
    monitor = MotorCountMonitor()
    monitor.movement_started(48)
    monitor.movement_stopped(11.0)
    # Read by the camera in the middle of the turn.
    assert not monitor.observe(_at(200), asked=10.0, answered=13.0)
    assert not monitor.observe(_at(200 + _COUNTS_PER_SECOND_AT_48), asked=13.0, answered=13.2)
    assert not monitor.observe(_at(200 + _COUNTS_PER_SECOND_AT_48), asked=14.0, answered=14.2)
    assert not monitor.jumped


def test_a_reading_that_is_answered_seconds_late_during_a_turn() -> None:
    monitor = MotorCountMonitor()
    monitor.movement_started(48)
    assert not monitor.observe(_at(200), asked=10.0, answered=12.0)
    assert not monitor.observe(_at(200 + 2 * _COUNTS_PER_SECOND_AT_48), asked=12.0, answered=12.1)


def test_answers_that_overtake_each_other() -> None:
    """A status read and the aiming loop ask at the same time."""
    monitor = MotorCountMonitor()
    monitor.movement_started(48)
    monitor.movement_stopped(10.5)
    assert not monitor.observe(_at(500), asked=12.0, answered=12.2)
    assert not monitor.observe(_at(200), asked=9.9, answered=12.5)
    assert not monitor.observe(_at(500), asked=13.0, answered=13.2)
    assert not monitor.jumped


@pytest.mark.parametrize("answer_seconds", [0.2, 1.0, 4.0])
def test_a_shift_at_rest_is_noticed_however_slow_the_camera_is(answer_seconds: float) -> None:
    monitor = MotorCountMonitor()
    monitor.observe(_at(200), asked=10.0, answered=10.0 + answer_seconds)
    assert monitor.observe(_at(230), asked=20.0, answered=20.0 + answer_seconds)
    assert monitor.jumped


@pytest.mark.parametrize("shift_is_in", ["the overtaken reading", "both readings"])
def test_a_shift_is_noticed_although_answers_overtake_each_other(shift_is_in: str) -> None:
    """The count stays shifted, so a later reading shows it at the latest."""
    monitor = MotorCountMonitor()
    monitor.observe(_at(200), asked=10.0, answered=10.2)
    monitor.observe(_at(676 if shift_is_in == "both readings" else 200), asked=20.5, answered=20.6)
    monitor.observe(_at(676), asked=20.0, answered=21.0)
    monitor.observe(_at(676), asked=22.0, answered=22.2)
    assert monitor.jumped


def test_the_seen_jump_is_noticed_during_a_turn_with_ordinary_answers() -> None:
    monitor = MotorCountMonitor()
    monitor.movement_started(32)
    assert not monitor.observe(_at(1020), asked=10.0, answered=10.4)
    assert monitor.observe(_at(1050 + 476), asked=10.4, answered=10.8)


# --- The driver with a camera that turns -----------------------------------------------------------


class _LateCamera(TurningReolinkCamera):
    """Reads its count at once and answers it late, as over a poor link."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self._random = random.Random(seed)
        self.late_seconds = 0.0

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        response = await super()._handle(request)
        if request.url.params["cmd"] == "GetPtzCurPos":
            await asyncio.sleep(self._random.choice([0.0, 0.0, self.late_seconds]))
        return response


async def _connected(camera: TurningReolinkCamera) -> ReolinkPtzDriver:
    client = ReolinkHttpClient(
        host="192.0.2.1", port=80, username="admin", password=FAKE_CAMERA_PASSWORD, transport=camera.transport()
    )
    driver = ReolinkPtzDriver(effector_id="cam-1", client=client)
    await driver.connect()
    return driver


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", [1, 2, 3])
async def test_holds_beside_status_reads_with_late_answers(seed: int) -> None:
    camera = _LateCamera(seed)
    driver = await _connected(camera)
    camera.late_seconds = 1.5

    async def _read_status() -> None:
        while True:
            await driver._read_position()
            await asyncio.sleep(0.05)

    readers = [asyncio.create_task(_read_status()) for _ in range(3)]
    loop = asyncio.get_running_loop()
    for direction in (PtzDirection.LEFT, PtzDirection.RIGHT, PtzDirection.LEFT):
        until = loop.time() + 0.8
        await driver.move_until(direction, 64, lambda: loop.time() > until)
        await asyncio.sleep(1.2)
    for reader in readers:
        reader.cancel()
    await asyncio.gather(*readers, return_exceptions=True)
    assert not driver.motor_count_shifted
    # A real shift is still found.
    await asyncio.sleep(1.0)
    await driver._read_position()
    camera._pan += 476
    await driver._read_position()
    assert driver.motor_count_shifted
    await driver.close()


class _LateStartCamera(TurningReolinkCamera):
    """Obeys a start whose request was given up, after the Stop that followed it."""

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        if b'"op":"Left"' in request.content.replace(b" ", b""):
            return await asyncio.shield(asyncio.create_task(self._obey_late(request)))
        return await super()._handle(request)

    async def _obey_late(self, request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(1.3)
        return await super()._handle(request)


@pytest.mark.asyncio
async def test_a_start_that_lands_after_its_stop_is_no_shift() -> None:
    camera = _LateStartCamera()
    driver = await _connected(camera)
    driver._movement = ReolinkMovementConfig(hold_start_limit_seconds=0.2, late_start_seconds=1.5)
    with pytest.raises(Exception, match="timeout"):
        await driver.move_until(PtzDirection.LEFT, 64, lambda: False)
    for _ in range(30):
        await driver._read_position()
        await asyncio.sleep(0.1)
    assert camera.starts == ["Left"]
    assert not driver.motor_count_shifted
    await driver.close()
