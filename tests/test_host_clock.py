from __future__ import annotations

import subprocess
import sys
import time

import pytest

from minimappr.core import host_clock

_READ_IN_ANOTHER_PROCESS = (
    "from minimappr.core.host_clock import host_boot_id, host_uptime_seconds; "
    "print(host_boot_id(), host_uptime_seconds())"
)


@pytest.mark.skipif(not hasattr(time, "CLOCK_BOOTTIME"), reason="the clock is Linux's")
def test_processes_of_one_host_boot_share_a_clock() -> None:
    before = host_clock.host_uptime_seconds()
    output = subprocess.run(
        [sys.executable, "-c", _READ_IN_ANOTHER_PROCESS], capture_output=True, text=True, check=True
    ).stdout
    boot_id, uptime_seconds = output.split()
    assert boot_id == host_clock.host_boot_id()
    assert before <= float(uptime_seconds) <= host_clock.host_uptime_seconds()
    assert before == pytest.approx(time.clock_gettime(time.CLOCK_BOOTTIME), abs=60.0)


def test_without_a_boot_clock_no_two_processes_are_taken_for_one_boot(monkeypatch) -> None:
    monkeypatch.setattr(host_clock, "_BOOT_CLOCK_ID", None)
    assert host_clock.host_boot_id() is None
    assert host_clock.host_uptime_seconds() == pytest.approx(time.monotonic(), abs=1.0)


def test_an_unreadable_boot_id_counts_as_unknown(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(host_clock, "_BOOT_CLOCK_ID", 7)
    monkeypatch.setattr(host_clock, "_BOOT_ID_PATH", tmp_path / "missing")
    assert host_clock.host_boot_id() is None
