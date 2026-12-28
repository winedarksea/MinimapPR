"""Moving up by taps and holds on a camera that answers late, and never over the top.

The real manager, driver and motor loop; the fake camera answers as late as a real one was measured to.
"""

from __future__ import annotations

import asyncio
import copy
import time
from pathlib import Path

import httpx
import pytest

from minimappr.core.effectors.ptz_movement import PtzMovementControl
from minimappr.core.effectors.reolink_http import PtzDirection
from tests.effector_test_helpers import reolink_camera_manager
from tests.turning_reolink_camera import TurningReolinkCamera

_UP, _DOWN = PtzDirection.UP, PtzDirection.DOWN
_SPEEDS = ("slow", "normal", "fast")
# Counts per second, about as measured.
_RATES = {"slow": 18.5, "normal": 49.5, "fast": 104}
_NEVER = (3600.0, 3600.0)
# These tell where it was so long ago.
_LAG_SECONDS = {"lagging": 0.8, "lagging_long": 4.0}


class _LateCamera(TurningReolinkCamera):
    """Answers starts and Stops as late as the real one, and its position as ``reads`` says."""

    def __init__(self, seed: int = 0, *, reads: str = "usual", tilt: float = 115.0) -> None:
        super().__init__(seed)
        self.start_seconds, self.stop_seconds, self.halt_seconds = (0.37, 0.77), (0.2, 0.6), 0.25
        self.read_seconds = {"slow": (0.8, 1.2), "wrong_order": (0.05, 1.2)}.get(reads, self.read_seconds)
        self._reads, self._told_later = reads, []
        self._places: list[tuple[float, int]] = []
        self.put_at(tilt=tilt)
        self._places.clear()

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.params["cmd"] == "GetPtzCurPos" and self._reads == "missing" and self.starts:
            await asyncio.sleep(3600.0)
        return await super()._handle(request)

    async def _obey(self, request: httpx.Request) -> httpx.Response:
        response = await super()._obey(request)
        if request.url.params["cmd"] == "GetPtzCurPos" and self._reads in _LAG_SECONDS:
            body = response.json()
            body[0]["value"]["PtzCurPos"]["Tpos"] = self._place_before(_LAG_SECONDS[self._reads])
            return httpx.Response(200, json=body)
        if request.url.params["cmd"] != "GetPtzCurPos" or self._reads != "stale" or not self.starts:
            return response
        # From the first start on, it tells the same place for ever.
        self._told_later = self._told_later or copy.deepcopy(response.json())
        return httpx.Response(200, json=self._told_later)


    def _advance(self) -> None:
        super()._advance()
        if hasattr(self, "_places"):
            self._places.append((time.monotonic(), self.position["Tpos"]))

    def _place_before(self, seconds: float) -> int:
        until = time.monotonic() - seconds
        return next((tilt for at, tilt in reversed(self._places) if at <= until), self._places[0][1])


async def _manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, camera: TurningReolinkCamera):
    manager, _, _ = await reolink_camera_manager(tmp_path, monkeypatch, camera=camera)
    manager._movements = PtzMovementControl(manual_hold_seconds=60.0)
    # Its reading at rest, so that a test which moves the camera by hand does not race with it.
    await asyncio.sleep(1.4)
    return manager


async def _tap(manager, direction: PtzDirection, speed: str, hold_id: str, *, seconds: float = 0.15):
    """Both answers. The page does not wait for the first one before it lets go."""
    first = asyncio.create_task(manager.hold_to_move("cam-1", direction, speed=speed, hold_id=hold_id))
    await asyncio.sleep(seconds)
    stopped = await manager.stop_movement("cam-1", hold_id=hold_id)
    return await first, stopped


async def _hold(manager, direction: PtzDirection, speed: str, *, seconds: float, hold_id: str = "press-1"):
    """Renews it like the page. Gives the last answer."""
    loop = asyncio.get_running_loop()
    until = loop.time() + seconds
    answer = await manager.hold_to_move("cam-1", direction, speed=speed, hold_id=hold_id)
    while answer.status == "COMPLETED" and loop.time() < until:
        await asyncio.sleep(0.3)
        answer = await manager.hold_to_move("cam-1", direction, speed=speed, hold_id=hold_id)
    await manager.stop_movement("cam-1", hold_id=hold_id)
    return answer


async def _rest(camera: TurningReolinkCamera) -> float:
    await asyncio.sleep(camera.halt_seconds + 0.1)
    tilt = camera.tilt
    await asyncio.sleep(0.2)
    assert camera.tilt == tilt, "it still turns"
    return tilt


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds", [0.1, 0.25])
@pytest.mark.parametrize("speed", _SPEEDS)
@pytest.mark.parametrize("direction", [_UP, _DOWN])
async def test_a_tap_moves_the_camera(tmp_path, monkeypatch, direction, speed, seconds) -> None:
    camera = _LateCamera(tilt=200)
    manager = await _manager(tmp_path, monkeypatch, camera)
    moved, stopped = await _tap(manager, direction, speed, "press-1", seconds=seconds)
    assert (moved.status, stopped.status) == ("COMPLETED", "COMPLETED")
    counts = abs(await _rest(camera) - 200)
    assert 3 <= counts <= 1.6 * _RATES[speed]
    assert camera.starts == [direction.value]
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(4))
async def test_a_slow_hold_goes_on_far_from_the_top(tmp_path, monkeypatch, seed) -> None:
    camera = _LateCamera(seed, tilt=100)
    manager = await _manager(tmp_path, monkeypatch, camera)
    answer = await _hold(manager, _UP, "slow", seconds=3.0)
    assert (answer.status, answer.failure_class) == ("COMPLETED", None)
    assert await _rest(camera) - 100 >= 2.0 * _RATES["slow"], "the read and the start take up to a second"
    assert camera.starts == ["Up"]
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("reads", ["usual", "slow", "missing", "stale", "lagging", "wrong_order"])
@pytest.mark.parametrize("speed", _SPEEDS)
async def test_a_hold_ends_below_the_top(tmp_path, monkeypatch, speed, reads) -> None:
    camera = _LateCamera(reads=reads, tilt=440 - 3.5 * _RATES[speed])
    manager = await _manager(tmp_path, monkeypatch, camera)
    answer = await _hold(manager, _UP, speed, seconds=12.0)
    assert await _rest(camera) < 460
    assert not camera.flipped
    assert camera.starts == ["Up"]
    assert answer.status == "REJECTED"
    assert answer.failure_class in {"near_the_top", "position_unknown"}
    if reads in {"usual", "slow", "wrong_order"}:
        assert answer.failure_class == "near_the_top"
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("speed", _SPEEDS)
async def test_a_hold_with_the_slowest_stop_ends_below_the_top(tmp_path, monkeypatch, speed) -> None:
    camera = _LateCamera(reads="slow", tilt=440 - 3.5 * _RATES[speed])
    camera.stop_seconds = (1.1, 1.1)
    manager = await _manager(tmp_path, monkeypatch, camera)
    assert (await _hold(manager, _UP, speed, seconds=12.0)).failure_class == "near_the_top"
    await _rest(camera)
    assert not camera.flipped
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("reads", ["usual", "slow", "lagging", "wrong_order"])
@pytest.mark.parametrize("speed", _SPEEDS)
async def test_quick_taps_near_the_top_add_up_to_no_flip(tmp_path, monkeypatch, speed, reads) -> None:
    camera = _LateCamera(reads=reads, tilt=440 - 2.2 * _RATES[speed])
    manager = await _manager(tmp_path, monkeypatch, camera)
    taps = []
    for number in range(8):
        # The next press does not wait for the answers of the one before.
        taps.append(asyncio.create_task(_tap(manager, _UP, speed, f"press-{number}", seconds=0.1)))
        await asyncio.sleep(0.25 if number % 2 else 1.6)
    answers = [moved for moved, _ in await asyncio.gather(*taps)]
    await _rest(camera)
    assert not camera.flipped
    assert camera.starts, "none of them moved"
    assert answers[-1].failure_class == "near_the_top"
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("pause_seconds", [1.2, 4.0])
@pytest.mark.parametrize("reads", ["missing", "stale", "lagging"])
@pytest.mark.parametrize("speed", _SPEEDS)
async def test_taps_with_wrong_positions_add_up_to_no_flip(tmp_path, monkeypatch, speed, reads, pause_seconds) -> None:
    camera = _LateCamera(reads=reads, tilt=440 - 2.2 * _RATES[speed])
    camera.stop_seconds = (0.6, 1.1)
    manager = await _manager(tmp_path, monkeypatch, camera)
    for number in range(8 if pause_seconds < 2.0 else 5):
        moved, _ = await _tap(manager, _UP, speed, f"press-{number}")
        await asyncio.sleep(pause_seconds)
    assert not camera.flipped
    assert camera.starts, "none of them moved"
    if reads != "lagging":
        assert moved.failure_class in {"position_unknown", "near_the_top"}
    await manager.stop()


@pytest.mark.asyncio
async def test_a_position_that_stood_still_blocks_up_only_until_it_changes(tmp_path, monkeypatch) -> None:
    camera = _LateCamera(reads="stale", tilt=150)
    manager = await _manager(tmp_path, monkeypatch, camera)
    for number in range(4):
        moved, _ = await _tap(manager, _UP, "slow", f"press-{number}")
    assert moved.failure_class == "position_unknown"
    camera._reads = "usual"
    # The change comes as a jump of the count, which ends one more.
    first, _ = await _tap(manager, _UP, "slow", "press-8")
    assert first.failure_class in {None, "position_jumped"}
    assert (await _tap(manager, _UP, "slow", "press-9"))[0].status == "COMPLETED"
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("speed", _SPEEDS)
async def test_somebody_else_moved_it_up_between_two_taps(tmp_path, monkeypatch, speed) -> None:
    camera = _LateCamera(tilt=150)
    manager = await _manager(tmp_path, monkeypatch, camera)
    assert (await _tap(manager, _UP, speed, "press-1"))[0].status == "COMPLETED"
    await _rest(camera)
    camera.put_at(tilt=438)
    moved, _ = await _tap(manager, _UP, speed, "press-2")
    assert moved.status != "COMPLETED"
    assert camera.starts == ["Up"]
    assert not camera.flipped
    await manager.stop()


@pytest.mark.asyncio
async def test_somebody_else_speeds_it_up_during_a_hold(tmp_path, monkeypatch) -> None:
    camera = _LateCamera(tilt=200)
    manager = await _manager(tmp_path, monkeypatch, camera)
    held = asyncio.create_task(_hold(manager, _UP, "slow", seconds=12.0))
    await asyncio.sleep(1.8)
    camera.put_at(tilt=camera.tilt)
    camera._tilt_rate = _RATES["normal"]
    assert (await held).status == "REJECTED"
    assert await _rest(camera) < 440
    assert not camera.flipped
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("reconnected", [False, True])
async def test_the_first_tap_without_a_known_position_says_so(tmp_path, monkeypatch, reconnected) -> None:
    camera = _LateCamera(tilt=200)
    camera.read_seconds = _NEVER
    manager = await _manager(tmp_path, monkeypatch, camera)
    if reconnected:
        await manager.register_node({"id": "cam-1", "position_m": [1.0, 2.0, 300.0], "transport": {"host": "192.0.2.1"}})
    moved, _ = await _tap(manager, _UP, "slow", "press-1")
    assert (moved.status, moved.failure_class) == ("REJECTED", "position_unknown")
    assert camera.starts == []
    camera.read_seconds = (0.3, 0.8)
    moved, _ = await _tap(manager, _UP, "slow", "press-2")
    assert moved.status == "COMPLETED"
    assert camera.starts == ["Up"]
    await manager.stop()


@pytest.mark.asyncio
async def test_a_press_on_stop_leaves_a_tap_no_pulse(tmp_path, monkeypatch) -> None:
    camera = _LateCamera(tilt=200)
    camera.read_seconds = (0.8, 0.8)
    manager = await _manager(tmp_path, monkeypatch, camera)
    tap = asyncio.create_task(_tap(manager, _UP, "slow", "press-1"))
    await asyncio.sleep(0.3)
    stopped = await manager.stop_movement("cam-1", press_id="stop-1")
    assert stopped.status == "COMPLETED"
    moved, _ = await tap
    assert moved.status == "REJECTED"
    assert await _rest(camera) == 200
    assert camera.starts == []
    await manager.stop()


@pytest.mark.asyncio
async def test_a_hold_up_that_nobody_renews_ends(tmp_path, monkeypatch) -> None:
    camera = _LateCamera(tilt=100)
    manager = await _manager(tmp_path, monkeypatch, camera)
    assert (await manager.hold_to_move("cam-1", _UP, speed="slow", hold_id="press-1")).status == "COMPLETED"
    await asyncio.sleep(2.0)
    assert await _rest(camera) - 100 <= 2.2 * _RATES["slow"]
    await manager.stop()
