"""The camera still stops when answers are late, connections change, or its count shifts."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from minimappr.core.effectors.closed_loop_slew import SlewError
from minimappr.core.effectors.ptz_movement import MovementOwner
from minimappr.core.effectors.reolink_http import PtzDirection
from minimappr.core.effectors.reolink_ptz import ReolinkMovementConfig
from tests.effector_test_helpers import motor_operations, reolink_camera_manager


@pytest.mark.asyncio
async def test_a_hold_ends_when_its_start_is_not_answered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver
    driver._movement = ReolinkMovementConfig(hold_start_limit_seconds=0.1, late_start_seconds=0.3)
    camera.answer_delays["Left"] = 3.0
    started = time.monotonic()
    await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="fast", hold_id="press-1")
    while "Stop" not in motor_operations(camera):
        await asyncio.sleep(0.01)
    assert time.monotonic() - started < 1.0
    # The start may reach the camera after that Stop, so another one follows.
    await asyncio.sleep(0.5)
    assert motor_operations(camera) == ["Left", "Stop", "Stop"]
    await manager.stop()


@pytest.mark.asyncio
async def test_a_new_move_is_not_cut_short_by_the_repeated_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver
    driver._movement = ReolinkMovementConfig(late_start_seconds=0.2)
    camera.answer_delays["Left"] = 3.0
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.05):
            await driver.start_moving(PtzDirection.LEFT, speed=1)
    await driver.stop()
    await driver.start_moving(PtzDirection.RIGHT, speed=1)
    await asyncio.sleep(0.4)
    assert motor_operations(camera) == ["Left", "Stop", "Right"]
    await manager.stop()


@pytest.mark.asyncio
async def test_a_reconnect_ends_a_move_that_started_on_the_old_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    runtime = manager._runtimes["cam-1"]
    old_driver = runtime.driver
    camera.answer_delays["Login"] = 0.1
    reconnect = asyncio.create_task(manager._connections.try_connect(runtime))
    await asyncio.sleep(0.02)
    await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")
    # Kept alive, so that nothing but the reconnect ends it.
    while not reconnect.done():
        await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")
        await asyncio.sleep(0.02)
    assert runtime.driver is not old_driver and not runtime.slewing
    operations = motor_operations(camera)
    assert "Left" in operations and operations[-1] == "Stop"
    await manager.stop()


@pytest.mark.asyncio
async def test_a_count_shift_first_seen_by_a_status_read_ends_the_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager, camera, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    driver = manager._runtimes["cam-1"].driver
    await driver.position()
    with driver._one_count_epoch():
        camera.position["Ppos"] += 480
        await driver._read_position()
        with pytest.raises(SlewError, match="position_jumped"):
            await driver.position()
    # A move that begins afterwards, such as recording the tags again, is possible.
    with driver._one_count_epoch():
        await driver.position()
    await manager.stop()


@pytest.mark.asyncio
async def test_a_hold_refused_during_calibration_stays_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager, _, _ = await reolink_camera_manager(tmp_path, monkeypatch)
    state = manager._runtimes["cam-1"].movement
    calibration = asyncio.create_task(manager._movements.run(state, MovementOwner.CALIBRATION, asyncio.Event().wait))
    await asyncio.sleep(0.01)
    outcomes = [
        (await manager.hold_to_move("cam-1", PtzDirection.LEFT, speed="slow", hold_id="press-1")).failure_class
        for _ in range(2)
    ]
    assert outcomes == ["held_by_calibration", "hold_ended"]
    assert not calibration.done()
    await manager.stop()
    assert (await calibration).failure_class == "server_shutdown"
