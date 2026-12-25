"""Measures how long this process's event loop recently went without running.

While the loop is stalled no frame is accepted, and a node only buffers about
0.9 s. A task sleeps for a short fixed time and records how late it wakes. The
worst lateness is kept per time slot, so "recent" stays bounded and an old
stall ages out instead of hiding the current state for the process's life.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

NANOSECONDS_PER_SECOND = 1_000_000_000
MILLISECONDS_PER_SECOND = 1_000.0


@dataclass(frozen=True, slots=True)
class EventLoopStallMonitorConfig:
    # A stall is under-reported by at most this much (it may start mid-sleep).
    sample_interval_seconds: float = 0.02
    # "Recent" covers ``slot_count`` slots: 15 minutes, some 50 housekeeping cycles.
    slot_seconds: float = 60.0
    slot_count: int = 15


@dataclass(slots=True)
class _StallSlot:
    started_monotonic_seconds: float
    longest_stall_seconds: float = 0.0
    longest_stall_ended_ns: int | None = None


class EventLoopStallMonitor:
    def __init__(
        self,
        config: EventLoopStallMonitorConfig | None = None,
        *,
        monotonic_seconds: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config or EventLoopStallMonitorConfig()
        self._monotonic_seconds = monotonic_seconds
        self._slots: deque[_StallSlot] = deque(maxlen=self._config.slot_count)

    async def run_forever(self) -> None:
        interval = self._config.sample_interval_seconds
        while True:
            slept_from = self._monotonic_seconds()
            await asyncio.sleep(interval)
            self.record_stall(self._monotonic_seconds() - slept_from - interval)

    def record_stall(self, stall_seconds: float) -> None:
        now = self._monotonic_seconds()
        if not self._slots or now - self._slots[-1].started_monotonic_seconds >= self._config.slot_seconds:
            self._slots.append(_StallSlot(started_monotonic_seconds=now))
        slot = self._slots[-1]
        if stall_seconds > slot.longest_stall_seconds:
            slot.longest_stall_seconds = stall_seconds
            slot.longest_stall_ended_ns = time.time_ns()

    def snapshot(self) -> dict[str, Any]:
        window_seconds = self._config.slot_seconds * self._config.slot_count
        oldest = self._monotonic_seconds() - window_seconds
        recent = [slot for slot in self._slots if slot.started_monotonic_seconds >= oldest]
        longest = max(recent, key=lambda slot: slot.longest_stall_seconds, default=None)
        return {
            "window_seconds": window_seconds,
            "longest_recent_stall_ms": (
                longest.longest_stall_seconds * MILLISECONDS_PER_SECOND if longest is not None else None
            ),
            "longest_recent_stall_ended_ns": longest.longest_stall_ended_ns if longest is not None else None,
        }
