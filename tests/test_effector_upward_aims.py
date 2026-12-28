"""No upward order, whatever asked for it, drives the camera over the top; and none forgets the last one.

The real manager, driver and motor loop on a camera that obeys at once and answers late.
"""

from __future__ import annotations

import asyncio

import pytest

from minimappr.core.effectors.reolink_http import PtzDirection
from tests.test_effector_held_up import _hold, _LateCamera, _manager, _rest, _tap

_UP, _DOWN, _LEFT = PtzDirection.UP, PtzDirection.DOWN, PtzDirection.LEFT
_HIGHEST_AIM = 420


def _driver(manager):
    return manager._runtimes["cam-1"].driver


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("read_seconds", [(0.02, 0.05), (0.25, 0.45), (0.3, 0.8)])
@pytest.mark.parametrize("tilt", [330, 400])
async def test_a_click_at_the_top_edge_goes_as_far_as_is_safe(tmp_path, monkeypatch, tilt, read_seconds, seed) -> None:
    camera = _LateCamera(seed, tilt=tilt)
    camera.read_seconds = read_seconds
    manager = await _manager(tmp_path, monkeypatch, camera)
    driver = _driver(manager)
    _, wanted = driver.counts_facing(await driver.position(), 0.5, 0.0)
    result = await manager.center_on_picture_point("cam-1", 0.5, 0.0)
    reached = await _rest(camera)
    assert not camera.flipped
    assert camera.highest_tilt < 440
    if wanted <= _HIGHEST_AIM:
        # This motor turns before it says so, so its shortest pulse can be too long to arrive.
        assert result.failure_class in {None, "did_not_converge"}
        assert abs(reached - wanted) <= 20
    else:
        assert (result.status, result.failure_class) == ("FAILED", "target_above_safe_top")
        assert _HIGHEST_AIM - 11 <= reached < 440
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("reads", ["stale", "slow", "lagging", "wrong_order", "missing"])
@pytest.mark.parametrize("tilt", [200, 330])
async def test_aims_with_wrong_positions_do_not_flip_it(tmp_path, monkeypatch, tilt, reads) -> None:
    camera = _LateCamera(reads=reads, tilt=tilt)
    camera.stop_seconds = (0.3, 1.1)
    manager = await _manager(tmp_path, monkeypatch, camera)
    for _ in range(2):
        aim = asyncio.create_task(manager.center_on_picture_point("cam-1", 0.5, 0.0))
        await asyncio.wait({aim}, timeout=15.0)
        await manager.stop_movement("cam-1")
        await aim
    await _rest(camera)
    assert not camera.flipped
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("other", [_LEFT, _DOWN])
@pytest.mark.parametrize("reads", ["stale", "lagging_long"])
@pytest.mark.parametrize(("speed", "tilt"), [("slow", 380), ("normal", 300), ("fast", 200)])
async def test_other_moves_in_between_do_not_forget_the_last_up(tmp_path, monkeypatch, speed, tilt, reads, other) -> None:
    camera = _LateCamera(reads=reads, tilt=tilt)
    manager = await _manager(tmp_path, monkeypatch, camera)
    await asyncio.sleep(4.0)
    for number in range(6):
        await _hold(manager, _UP, speed, seconds=4.0, hold_id=f"up-{number}")
        await _tap(manager, other, "slow", f"other-{number}", seconds=0.05)
        await asyncio.sleep(0.2)
    await _rest(camera)
    assert camera.starts.count("Up") >= 1
    assert not camera.flipped
    await manager.stop()


@pytest.mark.asyncio
async def test_down_at_the_lower_end_does_not_block_up(tmp_path, monkeypatch) -> None:
    camera = _LateCamera(tilt=25)
    manager = await _manager(tmp_path, monkeypatch, camera)
    for number in range(3):
        await _tap(manager, _DOWN, "slow", f"down-{number}")
    assert (await _tap(manager, _UP, "slow", "up"))[0].status == "COMPLETED"
    await manager.stop()


@pytest.mark.asyncio
async def test_a_start_from_anywhere_in_the_driver_is_watched(tmp_path, monkeypatch) -> None:
    camera = _LateCamera(tilt=180)
    manager = await _manager(tmp_path, monkeypatch, camera)
    driver = _driver(manager)
    await driver.position()
    await driver.start_moving(_UP, speed=24)
    await asyncio.sleep(4.0)
    assert await _rest(camera) < 440
    await driver.position()
    with pytest.raises(Exception, match="near_the_top"):
        await driver.start_moving(_UP, speed=24)
    await manager.stop()


@pytest.mark.asyncio
async def test_repeated_aims_above_the_top_do_not_chatter(tmp_path, monkeypatch) -> None:
    camera = _LateCamera(tilt=380)
    manager = await _manager(tmp_path, monkeypatch, camera)
    driver = _driver(manager)

    async def _aim() -> str:
        with pytest.raises(Exception) as refused:
            await driver.turn_to_counts(25, 455)
        return refused.value.reason

    assert await _aim() == "target_above_safe_top"
    starts = len(camera.starts)
    assert [await _aim(), await _aim()] == ["target_above_safe_top"] * 2
    assert len(camera.starts) == starts
    await manager.stop()


