"""Closed-loop slew against a motor with the RLC-823S1's delays, uneven steps and top flip."""

from __future__ import annotations

import asyncio
import random

import pytest

from minimappr.core.effectors.closed_loop_slew import PAN_AXIS, TILT_AXIS, ClosedLoopSlew, SlewConfig, SlewError
from minimappr.core.effectors.ptz_view_geometry import PtzOptics, picture_point_offset_deg
from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkCameraError, ReolinkPosition
from minimappr.core.effectors.upward_reach import UpwardReach

_TOP = 460
_BOTTOM = 25


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        await asyncio.sleep(0)


class _Motor:
    def __init__(self, clock: _Clock, *, pan: float = 25, tilt: float = 115, seed: int = 0) -> None:
        self.clock, self.pan, self.tilt = clock, pan, tilt
        self.random = random.Random(seed)
        self.velocity = (0.0, 0.0)
        self.updated = clock.now
        self.at_top_since: float | None = None
        self.moving = False
        self.stuck = False
        self.fail_reads = False
        self.flips = 0

    def _advance(self, seconds: float) -> None:
        self.clock.now += seconds
        elapsed, self.updated = self.clock.now - self.updated, self.clock.now
        if self.stuck:
            return
        self.pan = (self.pan + self.velocity[0] * elapsed) % 1600
        self.tilt = min(_TOP, max(_BOTTOM, self.tilt + self.velocity[1] * elapsed))
        if self.velocity[1] > 0 and self.tilt >= _TOP:
            self.flips += 1
            self.pan, self.tilt = (self.pan + 800) % 1600, 442.0
            self.velocity = (0.0, 0.0)

    async def position(self) -> ReolinkPosition:
        delay = self.random.uniform(0.2, 0.4)
        self._advance(delay / 2)
        seen = ReolinkPosition(int(self.pan), int(self.tilt), 26)
        self._advance(delay / 2)
        if self.fail_reads:
            raise ReolinkCameraError("timeout")
        return seen

    async def start_moving(self, direction: PtzDirection, *, speed: int) -> None:
        # Answered after 0.32 to 0.6 s, which is also about when the motor starts.
        self._advance(self.random.uniform(0.32, 0.6))
        rate = self.random.uniform(0.93, 1.07)
        pan_rate, tilt_rate = PAN_AXIS.rate(speed) * rate, TILT_AXIS.rate(speed) * rate
        self.velocity = {
            PtzDirection.RIGHT: (pan_rate, 0.0),
            PtzDirection.LEFT: (-pan_rate, 0.0),
            PtzDirection.UP: (0.0, tilt_rate),
            PtzDirection.DOWN: (0.0, -tilt_rate),
        }[direction]
        self.moving = True

    async def stop(self) -> None:
        # The faster it turned, the longer it takes to slow down. It halts within the answer's time or so.
        pan_rate, tilt_rate = (abs(rate) for rate in self.velocity)
        self._advance(self.random.uniform(0.95, 1.05) * (0.1 + 0.0009 * pan_rate + 0.0005 * tilt_rate + self.random.uniform(-0.05, 0.08)))
        self.velocity = (0.0, 0.0)
        self.moving = False

    async def wait_until_up_is_safe(self, speed: int) -> None:
        """As the driver does when it knows where the camera is."""
        if self.tilt > UpwardReach(TILT_AXIS).start_counts(speed):
            raise SlewError("near_the_top")

    was_stopped_below_top = False


def _slew(**motor) -> tuple[ClosedLoopSlew, _Motor]:
    clock = _Clock()
    simulated = _Motor(clock, **motor)
    return ClosedLoopSlew(simulated, clock=clock), simulated


@pytest.mark.asyncio
async def test_reaches_targets_quickly_and_accurately() -> None:
    seconds = []
    targets = [(825, 420), (1590, 25), (30, 118), (400, 300), (1200, 60), (24, 115)]
    for seed in range(40):
        slew, motor = _slew(seed=seed)
        for pan, tilt in targets:
            outcome = await slew.slew_to(pan_counts=pan, tilt_counts=tilt)
            assert abs(PAN_AXIS.error(int(motor.pan), pan)) <= 3
            assert abs(int(motor.tilt) - tilt) <= 3
            assert motor.moving is False and motor.flips == 0
            seconds.append(outcome.seconds)
    seconds.sort()
    print("median", seconds[len(seconds) // 2], "p95", seconds[int(len(seconds) * 0.95)], "max", seconds[-1])
    assert seconds[-1] < SlewConfig().total_limit_seconds


@pytest.mark.asyncio
async def test_takes_the_short_way_across_the_wrap() -> None:
    slew, _ = _slew(pan=1580)
    assert (await slew.slew_to(pan_counts=20)).seconds < 6.0


@pytest.mark.asyncio
async def test_a_target_below_the_lower_end_is_refused_without_moving() -> None:
    slew, motor = _slew()
    before = motor.clock.now
    with pytest.raises(SlewError) as refused:
        await slew.slew_to(tilt_counts=24)
    assert refused.value.reason == "target_out_of_range"
    assert motor.clock.now == before


@pytest.mark.asyncio
@pytest.mark.parametrize("tilt", [421, 440, 470])
async def test_a_target_above_the_safe_top_goes_as_far_as_is_safe_and_says_so(tilt: int) -> None:
    slew, motor = _slew()
    with pytest.raises(SlewError) as refused:
        await slew.slew_to(tilt_counts=tilt)
    assert refused.value.reason == "target_above_safe_top"
    assert 406 <= motor.tilt <= 425


@pytest.mark.asyncio
@pytest.mark.parametrize("tilt", range(396, 412))
async def test_the_last_steps_to_the_safe_top_are_never_refused(tilt: int) -> None:
    slew, motor = _slew(tilt=tilt)
    with pytest.raises(SlewError) as refused:
        await slew.slew_to(tilt_counts=440)
    assert refused.value.reason == "target_above_safe_top"


@pytest.mark.asyncio
async def test_stalled_motor_is_stopped() -> None:
    slew, motor = _slew()
    motor.stuck = True
    with pytest.raises(SlewError) as stalled:
        await slew.slew_to(pan_counts=800)
    assert stalled.value.reason == "stalled"
    assert motor.moving is False


@pytest.mark.asyncio
async def test_failed_read_during_a_move_stops_the_camera() -> None:
    slew, motor = _slew()
    start = motor.start_moving

    async def _start_then_lose_the_camera(direction: PtzDirection, *, speed: int) -> None:
        await start(direction, speed=speed)
        motor.fail_reads = True

    motor.start_moving = _start_then_lose_the_camera  # type: ignore[method-assign]
    with pytest.raises(ReolinkCameraError):
        await slew.slew_to(pan_counts=800)
    assert motor.moving is False


@pytest.mark.asyncio
async def test_camera_that_stops_answering_mid_move_is_stopped_at_the_predicted_arrival() -> None:
    slew, motor = _slew()
    read, stops = motor.position, []
    stop = motor.stop

    async def _hang_while_moving() -> ReolinkPosition:
        if motor.moving and not stops:
            await asyncio.Event().wait()
        return await read()

    async def _record_stop() -> None:
        stops.append(motor.moving)
        await stop()

    motor.position, motor.stop = _hang_while_moving, _record_stop  # type: ignore[method-assign]
    await asyncio.wait_for(slew.slew_to(pan_counts=25 + 90), timeout=5.0)
    assert stops[0] is True


@pytest.mark.asyncio
async def test_cancelled_slew_stops_the_camera() -> None:
    slew, motor = _slew()
    task = asyncio.create_task(slew.slew_to(pan_counts=800))
    while not motor.moving:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert motor.moving is False


def _offset(x: float, y: float, *, zoom: int = 26, elevation: float = 0.0) -> tuple[float, float]:
    return picture_point_offset_deg(x, y, zoom_counts=zoom, elevation_deg=elevation, optics=PtzOptics())


def test_picture_point_offsets() -> None:
    assert _offset(0.5, 0.5) == pytest.approx((0.0, 0.0))
    assert _offset(1.0, 0.5) == pytest.approx((45.3, 0.0), abs=0.1)
    assert _offset(0.5, 0.0)[1] > 0 > _offset(0.5, 1.0)[1]
    # Measured on the camera from overlapping stills.
    assert _offset(0.625, 0.5)[0] == pytest.approx(10.7, abs=0.1)
    assert _offset(0.875, 0.5)[0] == pytest.approx(33.3, abs=0.1)
    # Zoomed in, the same point is a smaller turn; looking up, a larger pan.
    assert _offset(1.0, 0.5, zoom=754)[0] == pytest.approx(8.5, abs=0.1)
    assert _offset(1.0, 0.5, elevation=60.0)[0] == pytest.approx(63.7, abs=0.2)
