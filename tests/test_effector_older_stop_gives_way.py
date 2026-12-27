"""An older Stop that the camera has not confirmed gives way to a newer move, and to nothing else.

The camera obeys at once but answers a Stop later than the driver waits for it, so the driver repeats it.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import httpx
import pytest

from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkCameraError, ReolinkHttpConfig
from minimappr.core.effectors.reolink_ptz import ReolinkMovementConfig
from tests.effector_test_helpers import motor_operations, reolink_camera_manager

_STOP_REPEAT_SECONDS = 0.2
_ALL_ATTEMPTS_SECONDS = 3 * _STOP_REPEAT_SECONDS + 0.2


def _with_time_limit(camera):
    async def _handle(request: httpx.Request) -> httpx.Response:
        try:
            return await asyncio.wait_for(camera._handle(request), request.extensions["timeout"]["read"])
        except TimeoutError:
            raise httpx.ReadTimeout("no answer", request=request) from None

    return _handle


@pytest.fixture
async def slow_stops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver
    # The fake transport itself knows no time limits.
    driver._client._http = httpx.AsyncClient(transport=httpx.MockTransport(_with_time_limit(camera)))
    driver._client._config = ReolinkHttpConfig(
        stop_repeat_after_seconds=_STOP_REPEAT_SECONDS, stop_answer_limit_seconds=3 * _STOP_REPEAT_SECONDS
    )
    # Never heard in time, although the camera obeys.
    camera.answer_delays["Stop"] = 5 * _STOP_REPEAT_SECONDS
    camera.commands.clear()
    yield manager, camera, driver
    camera.answer_delays.clear()
    await manager.stop()


async def _hold(manager, hold_id: str = "new", direction: PtzDirection = PtzDirection.LEFT):
    return await manager.hold_to_move("cam-1", direction, speed="slow", hold_id=hold_id)


async def _keep_holding(manager, seconds: float, hold_id: str = "new", direction: PtzDirection = PtzDirection.LEFT) -> set[str]:
    answers = set()
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        answers.add((await _hold(manager, hold_id, direction)).status)
        await asyncio.sleep(0.05)
    return answers


async def _until_ordered(camera, operation: str, count: int = 1) -> None:
    async with asyncio.timeout(5.0):
        while motor_operations(camera).count(operation) < count:
            await asyncio.sleep(0.005)


def _after(camera, operation: str) -> list[str]:
    operations = motor_operations(camera)
    return operations[operations.index(operation) + 1:]


@pytest.mark.asyncio
async def test_a_new_hold_is_not_halted_by_the_retries_of_an_older_stop(slow_stops) -> None:
    manager, camera, _ = slow_stops
    stop = asyncio.create_task(manager.stop_movement("cam-1"))
    await _until_ordered(camera, "Stop")
    assert await _keep_holding(manager, _ALL_ATTEMPTS_SECONDS) == {"COMPLETED"}
    assert _after(camera, "Left") == []
    # Nobody knows whether that Stop worked, so it does not count as confirmed.
    assert (await stop).status == "FAILED"
    # The dead-man: no further renewal.
    await _until_ordered(camera, "Stop", 2)


@pytest.mark.asyncio
async def test_a_status_read_does_not_send_an_older_failed_stop_into_a_new_hold(slow_stops) -> None:
    manager, camera, driver = slow_stops
    stop = asyncio.create_task(manager.stop_movement("cam-1"))
    # The last attempt is on its way when the hold begins.
    await _until_ordered(camera, "Stop", 3)
    holding = asyncio.create_task(_keep_holding(manager, 2 * _STOP_REPEAT_SECONDS))
    assert (await stop).status == "FAILED"
    assert not holding.done()
    await driver.get_status()
    assert await holding == {"COMPLETED"}
    assert _after(camera, "Left") == []


@pytest.mark.asyncio
async def test_a_status_read_repeats_a_failed_stop_when_nothing_newer_moved(slow_stops) -> None:
    _, camera, driver = slow_stops
    with pytest.raises(ReolinkCameraError, match="timeout"):
        await driver.stop()
    camera.answer_delays.clear()
    sent = len(motor_operations(camera))
    await driver.get_status()
    await driver.get_status()
    assert motor_operations(camera)[sent:] == ["Stop"]


@pytest.mark.asyncio
@pytest.mark.parametrize("start_answer_seconds", [0.0, 0.15])
async def test_a_stop_after_the_start_is_repeated_and_wins(slow_stops, start_answer_seconds: float) -> None:
    """Also while the start is not answered yet."""
    manager, camera, driver = slow_stops
    camera.answer_delays["Left"] = start_answer_seconds
    await _hold(manager)
    await _until_ordered(camera, "Left")
    assert (await manager.stop_movement("cam-1")).status == "FAILED"
    assert _after(camera, "Left").count("Stop") >= 3
    assert driver._stop_is_due
    assert (await _hold(manager)).failure_class == "hold_ended"
    assert motor_operations(camera).count("Left") == 1


@pytest.mark.asyncio
async def test_letting_go_is_repeated_until_the_camera_answers(slow_stops) -> None:
    manager, camera, _ = slow_stops
    await _hold(manager)
    await _until_ordered(camera, "Left")
    await _until_ordered(camera, "Stop", 3)
    assert _after(camera, "Left")[:3] == ["Stop"] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("is_answered", [True, False])
async def test_a_failed_start_leaves_the_older_stop_running(
    slow_stops, monkeypatch: pytest.MonkeyPatch, is_answered: bool
) -> None:
    _, camera, driver = slow_stops

    async def _refuse(direction: PtzDirection, *, speed: int, send) -> None:
        await asyncio.sleep(0.3)
        raise ReolinkCameraError("command_refused")

    monkeypatch.setattr(driver._client, "start_moving", _refuse)
    stop = asyncio.create_task(driver.stop())
    await _until_ordered(camera, "Stop")
    with pytest.raises(ReolinkCameraError if is_answered else TimeoutError):
        async with asyncio.timeout(None if is_answered else 0.25):
            await driver.start_moving(PtzDirection.LEFT, speed=1)
    with pytest.raises(ReolinkCameraError, match="timeout"):
        await stop
    assert motor_operations(camera) == ["Stop"] * 3
    assert driver._stop_is_due


@pytest.mark.asyncio
async def test_a_start_without_an_answer_does_not_hold_the_older_stop_back_for_long(slow_stops) -> None:
    _, camera, driver = slow_stops
    driver._movement = ReolinkMovementConfig(hold_start_limit_seconds=0.3)
    camera.answer_delays["Left"] = 3.0
    stop = asyncio.create_task(driver.stop())
    await _until_ordered(camera, "Stop")
    start = asyncio.create_task(driver.start_moving(PtzDirection.LEFT, speed=1))
    await _until_ordered(camera, "Left")
    started = time.monotonic()
    await _until_ordered(camera, "Stop", 2)
    assert time.monotonic() - started < 1.0
    start.cancel()
    await asyncio.gather(start, stop, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_stop_that_is_confirmed_during_a_newer_hold_does_not_wait_for_it(slow_stops) -> None:
    manager, camera, driver = slow_stops
    camera.answer_delays["Stop"] = _STOP_REPEAT_SECONDS / 2
    stop = asyncio.create_task(manager.stop_movement("cam-1"))
    await _until_ordered(camera, "Stop")
    await _keep_holding(manager, 0.4)
    assert stop.done() and stop.result().failure_class == "superseded"
    assert _after(camera, "Left") == []
    # The count goes on changing: that is the hold, not a shift.
    assert driver._motor_count.is_moving


@pytest.mark.asyncio
async def test_the_second_order_of_a_stop_does_not_reach_a_newer_hold(slow_stops) -> None:
    """Stop during an unanswered start sends another one after it; by then somebody may hold a button again."""
    manager, camera, _ = slow_stops
    camera.answer_delays.update(Stop=0.02, Left=0.3)
    await _hold(manager, "old")
    await _until_ordered(camera, "Left")
    stop = asyncio.create_task(manager.stop_movement("cam-1"))
    await _until_ordered(camera, "Stop")
    await _keep_holding(manager, 0.5, "new", PtzDirection.RIGHT)
    assert _after(camera, "Right") == []
    await stop
