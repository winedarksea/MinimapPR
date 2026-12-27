"""A Stop after a start without a usable answer says what is known, and a closed driver sends nothing more."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest

from minimappr.core.effectors.reolink_http import PtzDirection
from minimappr.core.effectors.reolink_ptz import ReolinkMovementConfig
from tests.effector_test_helpers import motor_operations, reolink_camera_manager
from tests.reolink_order_link import wait_until


async def _camera_whose_first_start(tmp_path, monkeypatch, fate: str):
    """Everything else is obeyed and answered at once. Real limits, except for a shorter first wait."""
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver
    driver._movement = ReolinkMovementConfig(hold_start_limit_seconds=0.2)
    starts: list[str] = []

    async def _handle(request: httpx.Request) -> httpx.Response:
        operation = json.loads(request.content)[0]["param"].get("op") if request.content else None
        if operation not in (None, "Stop"):
            starts.append(operation)
            if len(starts) == 1:
                if fate == "server error":
                    return httpx.Response(500)
                if fate == "late server error":
                    await asyncio.sleep(0.5)
                    return httpx.Response(500)
                if fate == "refused connection":
                    raise httpx.ConnectError("refused", request=request)
                if fate == "no connection in time":
                    raise httpx.ConnectTimeout("late", request=request)
                if fate == "broken connection":
                    raise httpx.ReadError("reset", request=request)
                if fate == "lost":
                    await asyncio.sleep(6.0)
                    raise httpx.ReadTimeout("no answer", request=request)
        return await camera._handle(request)

    driver._client._http = httpx.AsyncClient(transport=httpx.MockTransport(_handle), timeout=6.0)
    camera.commands.clear()
    return manager, camera, driver, starts


def _hold(manager, hold_id: str, direction: PtzDirection = PtzDirection.LEFT):
    return manager.hold_to_move("cam-1", direction, speed="slow", hold_id=hold_id)


_CANNOT_LAND = ["server error", "late server error", "refused connection", "no connection in time"]


@pytest.mark.asyncio
@pytest.mark.parametrize("fate", [*_CANNOT_LAND, "broken connection", "lost"])
async def test_stops_and_releases_after_it_are_done_soon(tmp_path, monkeypatch, fate: str) -> None:
    manager, camera, _, starts = await _camera_whose_first_start(tmp_path, monkeypatch, fate)
    await _hold(manager, "press-1")
    await wait_until(lambda: starts and "Stop" in motor_operations(camera))
    for hold_id in ("press-1", None):
        started = time.monotonic()
        result = await manager.stop_movement("cam-1", hold_id=hold_id)
        assert (result.status, result.failure_class) == ("COMPLETED", None)
        assert time.monotonic() - started < 1.0
    # A healthy hold after it, and its release.
    assert (await _hold(manager, "press-2", PtzDirection.RIGHT)).status == "COMPLETED"
    await wait_until(lambda: "Right" in motor_operations(camera))
    started = time.monotonic()
    assert (await manager.stop_movement("cam-1", hold_id="press-2")).status == "COMPLETED"
    assert time.monotonic() - started < 1.0
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("fate", _CANNOT_LAND)
async def test_a_start_that_cannot_land_is_not_watched_for(tmp_path, monkeypatch, fate: str) -> None:
    manager, camera, driver, starts = await _camera_whose_first_start(tmp_path, monkeypatch, fate)
    await _hold(manager, "press-1")
    await wait_until(lambda: starts and "Stop" in motor_operations(camera))
    await asyncio.sleep(1.0)
    assert not driver._given_up_starts.may_land
    sent = len(motor_operations(camera))
    await asyncio.sleep(1.5)
    assert len(motor_operations(camera)) == sent
    assert not driver._motor_count.is_moving
    await manager.stop()


@pytest.mark.asyncio
async def test_a_lost_start_is_still_watched_for_after_a_stop_that_is_done(tmp_path, monkeypatch) -> None:
    manager, camera, driver, starts = await _camera_whose_first_start(tmp_path, monkeypatch, "lost")
    await _hold(manager, "press-1")
    await wait_until(lambda: starts and "Stop" in motor_operations(camera))
    assert (await manager.stop_movement("cam-1")).status == "COMPLETED"
    sent = len(motor_operations(camera))
    assert driver._given_up_starts.may_land
    # Nobody ordered this turn.
    camera.position["Ppos"] += 200
    await wait_until(lambda: len(motor_operations(camera)) > sent)
    await manager.stop()


@pytest.mark.asyncio
async def test_a_stop_is_not_done_while_the_count_changes(tmp_path, monkeypatch) -> None:
    manager, camera, _, starts = await _camera_whose_first_start(tmp_path, monkeypatch, "lost")
    await _hold(manager, "press-1")
    await wait_until(lambda: starts and "Stop" in motor_operations(camera))
    turning_until = time.monotonic() + 1.5

    async def _turn() -> None:
        while time.monotonic() < turning_until:
            camera.position["Ppos"] += 1
            await asyncio.sleep(0.02)

    turning = asyncio.create_task(_turn())
    assert (await manager.stop_movement("cam-1")).status == "COMPLETED"
    assert time.monotonic() >= turning_until
    await turning
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["during a hold", "after a move", "with a status read under way"])
async def test_nobody_logs_in_again_while_the_camera_is_let_go(tmp_path, monkeypatch, ending: str) -> None:
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver
    camera.answer_delays["Logout"] = 1.5
    logins = camera.login_count
    reading = None
    if ending != "with a status read under way":
        await _hold(manager, "press-1")
        await wait_until(lambda: "Left" in motor_operations(camera))
    if ending == "after a move":
        await manager.stop_movement("cam-1")
    closing = asyncio.create_task(manager.stop() if ending != "with a status read under way" else driver.close())
    if ending == "with a status read under way":
        await asyncio.sleep(0.3)
        driver._client._last_position = None
        reading = asyncio.create_task(driver.get_status())
    await closing
    if reading is not None:
        await asyncio.gather(reading, return_exceptions=True)
    await asyncio.sleep(0.3)
    assert camera.login_count == logins
    assert not camera.valid_tokens
    assert camera.commands[-1][0] == "Logout"


@pytest.mark.asyncio
async def test_a_login_under_way_when_the_driver_closes_is_logged_out(tmp_path, monkeypatch) -> None:
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver
    camera.expire_logins()
    camera.answer_delays["Login"] = 0.4
    reading = asyncio.create_task(driver._client.position())
    await wait_until(lambda: driver._client._login_lock.locked())
    await driver.close()
    await asyncio.gather(reading, return_exceptions=True)
    assert not camera.valid_tokens
