"""Measures how long this process's event loop recently went without running.

While the loop is stalled no frame is accepted, and a node only buffers about
0.9 s. A task sleeps for a short fixed time and records how late it wakes. The
worst lateness is kept per time slot, so "recent" stays bounded and an old
stall ages out instead of hiding the current state for the process's life.
Notable stalls are also kept one by one, so a gap in a node's audio can be
checked against them.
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
    # Kept one by one. Shorter stalls are far from filling a node's buffer.
    listed_stall_min_seconds: float = 0.1
    listed_stall_count: int = 1024


@dataclass(frozen=True, slots=True)
class StallOverlap:
    longest_seconds: float
    total_seconds: float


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
        self._started_monotonic_seconds = monotonic_seconds()
        # (start, end), oldest first.
        self._listed_stalls: deque[tuple[float, float]] = deque(maxlen=self._config.listed_stall_count)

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
        if stall_seconds >= self._config.listed_stall_min_seconds:
            self._listed_stalls.append((now - stall_seconds, now))

    def stalls_between(self, start_seconds: float, end_seconds: float) -> StallOverlap | None:
        """Listed stalls that overlap a period on the monotonic clock.

        None if this process was not watching for all of it, which is not the
        same as "no stall".
        """
        if start_seconds < self._started_monotonic_seconds:
            return None
        listed = self._listed_stalls
        if len(listed) == listed.maxlen and listed[0][0] > start_seconds:
            return None
        overlapping = [
            (stall_start, stall_end)
            for stall_start, stall_end in listed
            if stall_end > start_seconds and stall_start < end_seconds
        ]
        return StallOverlap(
            longest_seconds=max((end - start for start, end in overlapping), default=0.0),
            total_seconds=sum(min(end, end_seconds) - max(start, start_seconds) for start, end in overlapping),
        )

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
