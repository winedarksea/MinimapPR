"""Waits until an ONVIF camera faces the angle it was sent to.

``AbsoluteMove`` and ``RelativeMove`` answer when the camera accepts them, not
when it arrives, so a still taken at once would show the way there.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

# (pan, tilt) in degrees, or None when the camera reports no position.
ReadPosition = Callable[[], Awaitable[tuple[float, float] | None]]


@dataclass(frozen=True, slots=True)
class OnvifArrivalConfig:
    tolerance_deg: float = 1.5
    poll_seconds: float = 0.3
    limit_seconds: float = 15.0


async def arrival_failure(
    read_position: ReadPosition, *, pan_deg: float, tilt_deg: float, config: OnvifArrivalConfig
) -> str | None:
    """None once the camera faces the target, else a short reason."""
    deadline = time.monotonic() + config.limit_seconds
    while True:
        position = await read_position()
        if position is None:
            return "arrival_unconfirmed"
        pan_error_deg = abs((position[0] - pan_deg + 180.0) % 360.0 - 180.0)
        if max(pan_error_deg, abs(position[1] - tilt_deg)) <= config.tolerance_deg:
            return None
        if time.monotonic() >= deadline:
            return "did_not_converge"
        await asyncio.sleep(config.poll_seconds)
