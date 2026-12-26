"""A clock that keeps counting between processes on one host, whatever the wall clock does.

CLOCK_BOOTTIME counts from the host's boot and cannot be set. Two readings from
different processes can be compared as long as the host's boot id is the same.
"""

from __future__ import annotations

import time
from pathlib import Path

_BOOT_ID_PATH = Path("/proc/sys/kernel/random/boot_id")
_BOOT_CLOCK_ID: int | None = getattr(time, "CLOCK_BOOTTIME", None)


def host_uptime_seconds() -> float:
    if _BOOT_CLOCK_ID is None:
        return time.monotonic()
    return time.clock_gettime(_BOOT_CLOCK_ID)


def host_boot_id() -> str | None:
    """None where the system does not tell: readings of another process say nothing there."""
    if _BOOT_CLOCK_ID is None:
        return None
    try:
        return _BOOT_ID_PATH.read_text(encoding="ascii").strip() or None
    except OSError:
        return None
