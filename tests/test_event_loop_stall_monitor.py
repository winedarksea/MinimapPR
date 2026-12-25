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
