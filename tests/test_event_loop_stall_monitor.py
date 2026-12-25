from __future__ import annotations

import asyncio
import time

import pytest

from minimappr.core.event_loop_stall_monitor import EventLoopStallMonitor, EventLoopStallMonitorConfig


@pytest.mark.asyncio
async def test_stall_monitor_reports_the_longest_recent_stall_and_forgets_old_ones() -> None:
    clock = [0.0]
    monitor = EventLoopStallMonitor(
        EventLoopStallMonitorConfig(slot_seconds=10.0, slot_count=3), monotonic_seconds=lambda: clock[0]
    )
    assert monitor.snapshot()["longest_recent_stall_ms"] is None
    monitor.record_stall(1.3)
    clock[0] = 15.0
    monitor.record_stall(0.004)
    assert monitor.snapshot()["longest_recent_stall_ms"] == pytest.approx(1300.0)
    clock[0] = 31.0
    assert monitor.snapshot()["longest_recent_stall_ms"] == pytest.approx(4.0)


@pytest.mark.asyncio
async def test_stall_monitor_measures_a_blocked_loop() -> None:
    monitor = EventLoopStallMonitor()
    task = asyncio.create_task(monitor.run_forever())
    await asyncio.sleep(0.05)
    time.sleep(0.2)
    await asyncio.sleep(0.05)
    task.cancel()
    assert monitor.snapshot()["longest_recent_stall_ms"] >= 150.0


def test_stalls_are_looked_up_by_period() -> None:
    clock = [100.0]
    monitor = EventLoopStallMonitor(
        EventLoopStallMonitorConfig(listed_stall_count=2), monotonic_seconds=lambda: clock[0]
    )
    clock[0] = 110.0
    monitor.record_stall(3.0)  # 107 to 110
    monitor.record_stall(0.05)  # Too short to list.
    overlap = monitor.stalls_between(109.0, 120.0)
    assert (overlap.longest_seconds, overlap.total_seconds) == (pytest.approx(3.0), pytest.approx(1.0))
    assert monitor.stalls_between(111.0, 120.0).longest_seconds == 0.0
    # Not watching yet, or no longer remembered: unknown, not "no stall".
    assert monitor.stalls_between(99.0, 120.0) is None
    clock[0] = 130.0
    monitor.record_stall(1.0)
    clock[0] = 140.0
    monitor.record_stall(1.0)
    assert monitor.stalls_between(105.0, 120.0) is None
    assert monitor.stalls_between(130.0, 141.0).longest_seconds == pytest.approx(1.0)
