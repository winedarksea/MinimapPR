"""The fake camera with a motor that takes time to turn, for tests of the real motor loop."""

from __future__ import annotations

import json
import time

import httpx

from tests.fake_reolink_camera import FakeReolinkCamera

# Speed setting against counts per second, about as measured on an RLC-823S1.
_PAN_RATES = [(1, 13), (6, 49), (20, 175), (32, 306), (48, 501), (64, 704)]
_TILT_RATES = [(1, 13), (6, 30), (20, 87), (32, 138), (64, 266)]
_PAN_COUNTS_PER_TURN = 1600
_TILT_LIMITS = (25, 460)
# The motor loop counts on the motor turning a little further after a Stop.
_HALT_SECONDS = 0.15


def _rate(table: list[tuple[int, int]], speed: int) -> float:
    for (low_speed, low), (high_speed, high) in zip(table, table[1:]):
        if speed <= high_speed:
            return low + (high - low) * max(0, speed - low_speed) / (high_speed - low_speed)
    return table[-1][1]


class TurningReolinkCamera(FakeReolinkCamera):
    def __init__(self) -> None:
        super().__init__()
        self._pan, self._tilt = float(self.position["Ppos"]), float(self.position["Tpos"])
        self._pan_rate = self._tilt_rate = 0.0
        self._advanced_monotonic = time.monotonic()
        self._halts_monotonic: float | None = None

    @property
    def starts(self) -> list[str]:
        """Every order to turn, without the Stops."""
        operations = [parameters["op"] for command, parameters in self.commands if command == "PtzCtrl"]
        return [operation for operation in operations if operation != "Stop"]

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        self._advance()
        response = await super()._handle(request)
        self._advance()
        if request.url.params["cmd"] == "PtzCtrl":
            parameters = json.loads(request.content)[0]["param"]
            operation, speed = parameters["op"], parameters.get("speed", 0)
            if operation == "Stop":
                if self._halts_monotonic is None:
                    self._halts_monotonic = time.monotonic() + _HALT_SECONDS
                return response
            self._halts_monotonic = None
            pan_sign = ("Right" in operation) - ("Left" in operation)
            tilt_sign = ("Up" in operation) - ("Down" in operation)
            self._pan_rate = pan_sign * _rate(_PAN_RATES, speed)
            self._tilt_rate = tilt_sign * _rate(_TILT_RATES, speed)
        return response

    def _advance(self) -> None:
        now = time.monotonic()
        turned_until = now if self._halts_monotonic is None else min(now, self._halts_monotonic)
        seconds, self._advanced_monotonic = max(0.0, turned_until - self._advanced_monotonic), now
        self._pan = (self._pan + self._pan_rate * seconds) % _PAN_COUNTS_PER_TURN
        self._tilt = min(max(self._tilt + self._tilt_rate * seconds, _TILT_LIMITS[0]), _TILT_LIMITS[1])
        self.position["Ppos"], self.position["Tpos"] = round(self._pan) % _PAN_COUNTS_PER_TURN, round(self._tilt)
