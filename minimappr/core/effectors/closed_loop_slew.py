"""Closed-loop aiming for a camera that only offers "move" and "stop".

The camera reports its position about 0.3 s late, so the loop predicts where the
motor is now, stops early, lets it rest, then corrects with short slow pulses.
All positions are raw motor counts. Nothing here knows about angles, HTTP or
the site; numbers in ``SlewConfig`` come from an RLC-823S1 (2026-12-25).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from minimappr.core.effectors.base import EffectorDriverError
from minimappr.core.effectors.reolink_http import PtzDirection, ReolinkPosition

logger = logging.getLogger(__name__)


class SlewError(EffectorDriverError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason, reason=reason)


class PtzMotor(Protocol):
    async def position(self) -> ReolinkPosition: ...

    async def start_moving(self, direction: PtzDirection, *, speed: int) -> None: ...

    async def stop(self) -> None: ...


class SystemClock:
    def monotonic(self) -> float:
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(seconds)


@dataclass(frozen=True, slots=True)
class PtzAxis:
    increase: PtzDirection
    decrease: PtzDirection
    # Measured (speed, counts per second), slowest first; not proportional to the speed.
    measured_rates: tuple[tuple[int, float], ...]
    # The motor slows down gradually, so it halts later the faster it turned: this long
    # after a Stop is sent, plus so much for every count per second.
    halt_seconds: float
    halt_seconds_per_rate: float
    # (error at least this many counts, speed); the first match wins.
    speed_steps: tuple[tuple[int, int], ...]
    # Set for an axis that turns endlessly and wraps to 0.
    counts_per_turn: int | None = None
    # Reachable targets, for an axis with ends.
    lowest_counts: int | None = None
    highest_counts: int | None = None
    # Going past this does harm, so fast moves toward it stop early.
    hard_end_counts: int | None = None

    def error(self, position: int, target: int) -> int:
        """Signed counts still to travel, the short way round when the axis wraps."""
        error = target - position
        if self.counts_per_turn is not None:
            half_turn = self.counts_per_turn // 2
            error = (error + half_turn) % self.counts_per_turn - half_turn
        return error

    def rate(self, speed: int) -> float:
        """Counts per second, interpolated between the measured speeds."""
        (low_speed, low_rate), *faster = self.measured_rates
        for high_speed, high_rate in faster:
            if speed <= high_speed:
                break
            low_speed, low_rate = high_speed, high_rate
        share = min(1.0, max(0.0, (speed - low_speed) / max(1, high_speed - low_speed)))
        return low_rate + share * (high_rate - low_rate)

    def halt_delay_seconds(self, speed: int) -> float:
        """From sending Stop to the halt, as time at full speed."""
        return self.halt_seconds + self.halt_seconds_per_rate * self.rate(speed)

    def is_reachable(self, target: int) -> bool:
        if self.lowest_counts is not None and target < self.lowest_counts:
            return False
        return self.highest_counts is None or target <= self.highest_counts


PAN_AXIS = PtzAxis(
    PtzDirection.RIGHT,
    PtzDirection.LEFT,
    measured_rates=((1, 13.0), (6, 49.0), (20, 175.0), (32, 306.0), (48, 501.0), (64, 704.0)),
    halt_seconds=0.1,
    halt_seconds_per_rate=0.0009,
    # Speed 48 needs a long turn: it is still speeding up during the first 100 counts or so.
    speed_steps=((600, 48), (170, 32), (60, 20), (0, 6)),
    counts_per_turn=1600,
)
# The motor reaches 460. Holding "up" there flips the camera over (pan jumps half a
# turn), so targets stay below it.
TILT_AXIS = PtzAxis(
    PtzDirection.UP,
    PtzDirection.DOWN,
    measured_rates=((1, 13.0), (6, 30.0), (20, 87.0), (32, 138.0), (64, 266.0)),
    halt_seconds=0.12,
    halt_seconds_per_rate=0.0005,
    speed_steps=((100, 32), (35, 20), (0, 6)),
    lowest_counts=25,
    highest_counts=440,
    hard_end_counts=460,
)


@dataclass(frozen=True, slots=True)
class SlewConfig:
    pan: PtzAxis = PAN_AXIS
    tilt: PtzAxis = TILT_AXIS
    # Below this error, single slow pulses instead of a monitored move.
    pulse_below_counts: int = 25
    # From this error a pulse at speed 3 is still precise enough, and saves up to a second.
    quicker_pulse_from_counts: int = 12
    quicker_pulse_speed: int = 3
    # The shortest pulse still moves 2 to 5 counts.
    shortest_pulse_counts: float = 4.0
    tolerance_counts: int = 3
    # The motor starts to turn about when the start request is answered.
    start_delay_seconds: float = 0.4
    # Moves are aimed this much travel below a hard end; a slower one finishes.
    hard_end_margin_seconds: float = 0.3
    # The camera is at rest within 0.3 s of a Stop, about when the Stop is answered.
    rest_seconds: float = 0.1
    settle_limit_seconds: float = 4.0
    # Longest single move before it is stopped and re-planned.
    max_burst_seconds: float = 6.0
    stall_seconds: float = 1.5
    max_corrections: int = 14
    total_limit_seconds: float = 25.0


@dataclass(frozen=True, slots=True)
class SlewOutcome:
    position: ReolinkPosition
    corrections: int
    seconds: float


@dataclass(slots=True)
class ClosedLoopSlew:
    motor: PtzMotor
    config: SlewConfig = field(default_factory=SlewConfig)
    clock: Any = field(default_factory=SystemClock)

    async def slew_to(self, *, pan_counts: int | None = None, tilt_counts: int | None = None) -> SlewOutcome:
        """Move until both axes are within tolerance.

        Raises ``SlewError`` with reason ``target_out_of_range``, ``stalled``,
        ``not_settled`` or ``did_not_converge``. The camera is told to stop in
        every case, including cancellation.
        """
        targets = [
            (axis, name, target)
            for axis, name, target in (
                (self.config.pan, "pan_counts", pan_counts),
                (self.config.tilt, "tilt_counts", tilt_counts),
            )
            if target is not None
        ]
        if not all(axis.is_reachable(target) for axis, _, target in targets):
            raise SlewError("target_out_of_range")
        started = self.clock.monotonic()
        position = await self.motor.position()
        for correction in range(self.config.max_corrections + 1):
            errors = [(axis.error(getattr(position, name), target), axis, name, target) for axis, name, target in targets]
            # Re-checks both axes every pass, so an unexpected flip is corrected too.
            remaining = [entry for entry in errors if abs(entry[0]) > self.config.tolerance_counts]
            try:
                if not remaining:
                    # One read may have caught a slow last turn, so arrival takes two alike.
                    confirmed = await self._confirm_rest(position)
                    if confirmed == position:
                        return SlewOutcome(position, correction, self.clock.monotonic() - started)
                    position = confirmed
                    continue
                if (
                    correction == self.config.max_corrections
                    or self.clock.monotonic() - started > self.config.total_limit_seconds
                ):
                    break
                # Both axes in one pass: neither needs the other's resting position.
                for error, axis, name, target in sorted(remaining, key=lambda entry: -abs(entry[0])):
                    if abs(error) < self.config.pulse_below_counts:
                        await self._pulse(axis, error)
                    else:
                        await self._travel(axis, name, target, error)
                await self.clock.sleep(self.config.rest_seconds)
                position = await self.motor.position()
            except BaseException:
                # A start request that was cut short can still land after its Stop.
                await asyncio.shield(self.motor.stop())
                raise
        raise SlewError("did_not_converge")

    async def _pulse(self, axis: PtzAxis, error: int) -> None:
        travel = max(0.0, abs(error) - self.config.shortest_pulse_counts)
        speed = self.config.quicker_pulse_speed if abs(error) >= self.config.quicker_pulse_from_counts else 1
        try:
            await self.motor.start_moving(axis.increase if error > 0 else axis.decrease, speed=speed)
            await self.clock.sleep(travel / axis.rate(speed))
        finally:
            await asyncio.shield(self.motor.stop())

    async def _travel(self, axis: PtzAxis, name: str, target: int, error: int) -> None:
        """One monitored move that ends when the predicted position reaches the target."""
        config, clock = self.config, self.clock
        heading = 1 if error > 0 else -1
        speed = next(speed for threshold, speed in axis.speed_steps if abs(error) >= threshold)
        rate = axis.rate(speed)
        if heading > 0 and axis.hard_end_counts is not None:
            aim = min(target, round(axis.hard_end_counts - rate * config.hard_end_margin_seconds))
            error, target = error + aim - target, aim
        # The camera sometimes answers seconds late. No request may outlast the
        # predicted arrival, so such a move still ends on time.
        halt_delay_seconds = axis.halt_delay_seconds(speed)
        seconds_left = max(0.0, config.start_delay_seconds + error * heading / rate - halt_delay_seconds)
        try:
            # Not ``wait_for``: on Python 3.11 it can swallow the cancellation Stop relies on.
            async with asyncio.timeout(seconds_left):
                await self.motor.start_moving(axis.increase if heading > 0 else axis.decrease, speed=speed)
            started = last_change = clock.monotonic()
            previous: int | None = None
            while clock.monotonic() - started < config.max_burst_seconds:
                asked = clock.monotonic()
                async with asyncio.timeout(seconds_left):
                    counts = getattr(await self.motor.position(), name)
                answered = clock.monotonic()
                if counts != previous:
                    previous, last_change = counts, answered
                elif answered - last_change > config.stall_seconds:
                    raise SlewError("stalled")
                # The motor kept turning since the read, and will for a while after Stop.
                lag = answered - (asked + answered) / 2.0 + halt_delay_seconds
                seconds_left = axis.error(counts, target) * heading / rate - lag
                if seconds_left <= answered - asked:
                    # It would arrive before another read came back.
                    await clock.sleep(max(0.0, seconds_left))
                    return
        except TimeoutError:
            logger.debug("camera answered too late during a move; stopped at the predicted arrival")
        finally:
            await asyncio.shield(self.motor.stop())

    async def _confirm_rest(self, previous: ReolinkPosition) -> ReolinkPosition:
        """Read until two reads in a row agree."""
        deadline = self.clock.monotonic() + self.config.settle_limit_seconds
        while self.clock.monotonic() < deadline:
            await self.clock.sleep(self.config.rest_seconds)
            position = await self.motor.position()
            if position == previous:
                return position
            previous = position
        raise SlewError("not_settled")
