"""Recognises the repeats of one press on Stop.

A page repeats its Stop until it is answered, and a camera can need seconds for that. A repeat must not
end what somebody else began after the press.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class StopPressConfig:
    """A forgotten press counts as a new one: its next repeat stops the camera, whoever moves it."""

    max_remembered: int = 256
    # After its last copy. A page repeats an unanswered Stop every 4 s.
    remembered_seconds: float = 60.0
    # A repeat waits so long to see whether a newer request really moves the camera. The page listens
    # for 8 s. Meanwhile the driver goes on with the Stop of the first copy.
    newer_move_wait_seconds: float = 6.0
    newer_move_check_seconds: float = 0.05


@dataclass(slots=True)
class _Press:
    arrival: int
    last_copy_monotonic: float


class StopPresses:
    def __init__(self, config: StopPressConfig | None = None) -> None:
        self.config = config or StopPressConfig()
        # The one whose last copy is the oldest comes first.
        self._presses: OrderedDict[object, _Press] = OrderedDict()

    def earlier_arrival(self, press: object, *, arrival: int, now: float) -> int | None:
        """The number under which the first copy of ``press`` arrived. None: this is the first."""
        self._forget_old(now)
        known = self._presses.pop(press, None)
        self._presses[press] = _Press(arrival if known is None else known.arrival, now)
        if len(self._presses) > self.config.max_remembered:
            self._presses.popitem(last=False)
        return None if known is None else known.arrival

    def _forget_old(self, now: float) -> None:
        while self._presses:
            oldest = next(iter(self._presses))
            if now - self._presses[oldest].last_copy_monotonic <= self.config.remembered_seconds:
                return
            del self._presses[oldest]
