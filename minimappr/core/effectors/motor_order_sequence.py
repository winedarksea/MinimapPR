"""Which of the orders to one motor came later, for a Stop that is repeated.

A Stop without an answer is sent again for some seconds. Meanwhile somebody may have
started the camera anew, and the older Stop must not halt that move. A Stop that began
after a start never gives way to it, whichever of the two is answered first.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator


class MotorOrderSequence:
    def __init__(self) -> None:
        self._last_order = 0
        self._last_start = 0
        self._last_accepted_start = 0
        self._last_confirmed_stop = 0
        self._unanswered_start: tuple[int, asyncio.Event] | None = None

    def next_order(self) -> int:
        self._last_order += 1
        return self._last_order

    @contextlib.contextmanager
    def start(self) -> Iterator[None]:
        """Around the request that starts the motor. An error means that the camera did not accept it."""
        order, answered = self.next_order(), asyncio.Event()
        self._last_start = order
        self._unanswered_start = (order, answered)
        try:
            yield
            self._last_accepted_start = order
        finally:
            if self._unanswered_start == (order, answered):
                self._unanswered_start = None
            answered.set()

    def stop_confirmed(self, stop_order: int) -> None:
        self._last_confirmed_stop = max(self._last_confirmed_stop, stop_order)

    @property
    def is_rest_confirmed(self) -> bool:
        """Nothing was ordered after a Stop that the camera confirmed, whatever became of it."""
        return self._last_confirmed_stop == self._last_order and not self.is_start_unanswered

    @property
    def is_start_unanswered(self) -> bool:
        return self._unanswered_start is not None

    @property
    def is_start_in_force(self) -> bool:
        """A move is under way: no Stop was ordered since its start, also when that failed a moment ago."""
        return self._last_start == self._last_order > 0

    def is_replaced(self, stop_order: int) -> bool:
        """The camera accepted a start that was ordered after this Stop."""
        return self._last_accepted_start > stop_order

    def has_newer_start(self, stop_order: int) -> bool:
        """The same, or such a start still waits for its answer."""
        return self.is_replaced(stop_order) or self._newer_unanswered_start(stop_order) is not None

    async def wait_for_newer_start(self, stop_order: int, limit_seconds: float) -> None:
        """A Stop sent before that answer could reach the camera after the start."""
        answered = self._newer_unanswered_start(stop_order)
        if answered is not None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(answered.wait(), limit_seconds)

    def _newer_unanswered_start(self, stop_order: int) -> asyncio.Event | None:
        if self._unanswered_start is None:
            return None
        order, answered = self._unanswered_start
        return answered if order > stop_order else None
