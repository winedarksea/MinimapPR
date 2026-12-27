"""The highest place where an upward move can rest, with every measured maximum at once.

Motor 15 % faster than measured, reads of 0.8 to 1.2 s, a Stop that the camera obeys only as it answers after
1.15 s, and 0.2 s of turning on after that.
"""

from __future__ import annotations

import pytest

from minimappr.core.effectors.closed_loop_slew import TILT_AXIS
from minimappr.core.effectors.reolink_http import PtzDirection
from minimappr.core.effectors.upward_reach import UpwardReach
from tests.test_effector_held_up import _hold, _LateCamera, _manager, _rest, _tap

_UP = PtzDirection.UP
_FLIP_COUNTS = 460
# Speed of the button, its setting, and the fastest it turned in the logs of 2026-12-27 (counts per second).
_MEASURED = [("slow", 2, 18.7), ("normal", 10, 50.8), ("fast", 24, 106.2)]


class _SlowestCamera(_LateCamera):
    def __init__(self, seed: int, *, tilt: float) -> None:
        super().__init__(seed, reads="slow", tilt=tilt)
        self.motor_speed, self.obeys_stop_last = 1.15, True
        self.stop_seconds, self.halt_seconds = (1.15, 1.15), 0.2


def _reach() -> UpwardReach:
    return UpwardReach(TILT_AXIS)


@pytest.mark.parametrize(("name", "speed", "fastest"), _MEASURED)
def test_the_bound_covers_what_was_measured(name, speed, fastest) -> None:
    config = _reach().config
    assert config.speed_margin * TILT_AXIS.rate(speed) >= 1.05 * fastest
    assert config.stop_seconds >= 0.05 + 1.11 + 0.17, "check, slowest Stop, turning on after its answer"
    ordered_at = _reach().end_counts(speed)
    assert ordered_at + config.stop_seconds * config.speed_margin * TILT_AXIS.rate(speed) <= _FLIP_COUNTS - 10


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("name", ["slow", "normal", "fast"])
async def test_a_hold_rests_below_the_bound(tmp_path, monkeypatch, name, seed) -> None:
    speed = {"slow": 2, "normal": 10, "fast": 24}[name]
    camera = _SlowestCamera(seed, tilt=_reach().start_counts(speed) - 0.3 * TILT_AXIS.rate(speed))
    manager = await _manager(tmp_path, monkeypatch, camera)
    assert (await _hold(manager, _UP, name, seconds=12.0)).failure_class == "near_the_top"
    await _rest(camera)
    assert camera.starts
    assert camera.highest_tilt <= _reach().config.highest_rest_counts
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["slow", "normal", "fast"])
async def test_taps_from_the_highest_start_rest_below_the_bound(tmp_path, monkeypatch, name) -> None:
    speed = {"slow": 2, "normal": 10, "fast": 24}[name]
    camera = _SlowestCamera(0, tilt=int(_reach().start_counts(speed)) - 1)
    manager = await _manager(tmp_path, monkeypatch, camera)
    for number in range(3):
        await _tap(manager, _UP, name, f"press-{number}")
    await _rest(camera)
    assert camera.starts
    assert camera.highest_tilt <= _reach().config.highest_rest_counts
    await manager.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("tilt", [100, 250, 330])
async def test_an_aim_rests_below_the_bound(tmp_path, monkeypatch, tilt, seed) -> None:
    camera = _SlowestCamera(seed, tilt=tilt)
    manager = await _manager(tmp_path, monkeypatch, camera)
    with pytest.raises(Exception, match="target_above_safe_top|near_the_top|did_not_converge"):
        await manager._runtimes["cam-1"].driver.turn_to_counts(25, 455)
    await _rest(camera)
    assert camera.highest_tilt <= _reach().config.highest_rest_counts
    await manager.stop()
