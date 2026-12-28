"""The fake camera with a motor that takes time to turn, for tests of the real motor loop."""

from __future__ import annotations

import asyncio
import json
import random
import time

import httpx

from tests.fake_reolink_camera import FakeReolinkCamera

# Speed setting against counts per second, about as measured on an RLC-823S1.
_PAN_RATES = [(1, 13), (6, 49), (20, 175), (32, 306), (48, 501), (64, 704)]
_TILT_RATES = [(1, 13), (2, 18.5), (3, 20), (6, 30), (10, 49.5), (20, 87), (32, 138), (64, 266)]
_PAN_COUNTS_PER_TURN = 1600
_TILT_LIMITS = (25, 460)
# How late an RLC-823S1 answers (measured 2026-12-27): most reads 0.2 to 0.75 s, a few up to 1.2 s.
_READ_SECONDS = (0.3, 0.8)
# The motor loop counts on the motor turning a little further after a Stop.
_HALT_SECONDS = 0.15


def _rate(table: list[tuple[int, float]], speed: int) -> float:
    for (low_speed, low), (high_speed, high) in zip(table, table[1:]):
        if speed <= high_speed:
            return low + (high - low) * max(0, speed - low_speed) / (high_speed - low_speed)
    return table[-1][1]


class TurningReolinkCamera(FakeReolinkCamera):
    def __init__(self, seed: int = 0) -> None:
        super().__init__()
        self._random = random.Random(seed)
        # Shortest and longest time to an answer. It obeys, or reads its position, at some moment in between.
        self.read_seconds = _READ_SECONDS
        self.start_seconds = (0.0, 0.0)
        self.stop_seconds = (0.0, 0.0)
        self.halt_seconds = _HALT_SECONDS
        # Against the measured rates.
        self.motor_speed = 1.0
        # It obeys a Stop only at the moment when it answers.
        self.obeys_stop_last = False
        # It was driven up to the end, where the real one turns over.
        self.flipped = False
        self.highest_tilt = 0.0
        self._pan, self._tilt = float(self.position["Ppos"]), float(self.position["Tpos"])
        self._pan_rate = self._tilt_rate = 0.0
        self._advanced_monotonic = time.monotonic()
        self._halts_monotonic: float | None = None

    @property
    def starts(self) -> list[str]:
        """Every order to turn, without the Stops."""
        operations = [parameters["op"] for command, parameters in self.commands if command == "PtzCtrl"]
        return [operation for operation in operations if operation != "Stop"]

    @property
    def tilt(self) -> float:
        self._advance()
        return self._tilt

    def put_at(self, *, tilt: float) -> None:
        """As somebody else would who moves it, at once."""
        self._advance()
        self._tilt = self.highest_tilt = float(tilt)
        self._advance()

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        limits, is_stop = (0.0, 0.0), False
        if request.url.params["cmd"] == "GetPtzCurPos":
            limits = self.read_seconds
        elif request.url.params["cmd"] == "PtzCtrl":
            is_stop = json.loads(request.content)[0]["param"]["op"] == "Stop"
            limits = self.stop_seconds if is_stop else self.start_seconds
        answer_seconds = self._random.uniform(*limits)
        share_before = self._random.random()
        seconds_before = answer_seconds * (1.0 if is_stop and self.obeys_stop_last else share_before)
        await asyncio.sleep(seconds_before)
        response = await self._obey(request)
        await asyncio.sleep(answer_seconds - seconds_before)
        return response

    async def _obey(self, request: httpx.Request) -> httpx.Response:
        self._advance()
        response = await super()._handle(request)
        self._advance()
        if request.url.params["cmd"] == "PtzCtrl":
            parameters = json.loads(request.content)[0]["param"]
            operation, speed = parameters["op"], parameters.get("speed", 0)
            if operation == "Stop":
                if self._halts_monotonic is None:
                    self._halts_monotonic = time.monotonic() + self.halt_seconds
                return response
            self._halts_monotonic = None
            pan_sign = ("Right" in operation) - ("Left" in operation)
            tilt_sign = ("Up" in operation) - ("Down" in operation)
            self._pan_rate = pan_sign * self.motor_speed * _rate(_PAN_RATES, speed)
            self._tilt_rate = tilt_sign * self.motor_speed * _rate(_TILT_RATES, speed)
        return response

    def _advance(self) -> None:
        now = time.monotonic()
        turned_until = now if self._halts_monotonic is None else min(now, self._halts_monotonic)
        seconds, self._advanced_monotonic = max(0.0, turned_until - self._advanced_monotonic), now
        self._pan = (self._pan + self._pan_rate * seconds) % _PAN_COUNTS_PER_TURN
        self.flipped = self.flipped or self._tilt + self._tilt_rate * seconds >= _TILT_LIMITS[1]
        self._tilt = min(max(self._tilt + self._tilt_rate * seconds, _TILT_LIMITS[0]), _TILT_LIMITS[1])
        self.highest_tilt = max(self.highest_tilt, self._tilt)
        self.position["Ppos"], self.position["Tpos"] = round(self._pan) % _PAN_COUNTS_PER_TURN, round(self._tilt)
