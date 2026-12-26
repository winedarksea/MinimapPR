"""The time parameters shared by the analytics routes."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from fastapi import HTTPException

from minimappr.core.analytics_time_buckets import LAST_STORABLE_SECOND, NANOSECONDS_PER_SECOND, load_time_zone

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SECONDS_PER_UNIT = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400, "y": 365 * 86400}


def parse_window_ns(window: str) -> int:
    """Parse a compact window string (e.g. '24h', '7d', '30m', '1y'; bare digits are seconds) into nanoseconds."""
    if not window:
        raise HTTPException(status_code=400, detail="Empty window")
    amount, unit = (window, "s") if window[-1].isdecimal() else (window[:-1], window[-1].lower())
    if unit not in _SECONDS_PER_UNIT:
        raise HTTPException(status_code=400, detail=f"Unknown window unit '{unit}'")
    if not (amount.isascii() and amount.isdecimal()):
        raise HTTPException(status_code=400, detail=f"Invalid window '{window}'")
    try:
        window_ns = int(amount) * _SECONDS_PER_UNIT[unit] * NANOSECONDS_PER_SECOND
    except ValueError as exc:  # More digits than Python converts.
        raise HTTPException(status_code=400, detail="Invalid window") from exc
    # Event times count from 1970; a longer window would also overflow SQLite's integers.
    if not 0 < window_ns <= time.time_ns():
        raise HTTPException(status_code=400, detail=f"Window '{window}' is empty or starts before 1970")
    return window_ns


def parse_instant_ns(name: str, text: str, time_zone: ZoneInfo) -> int:
    """An ISO 8601 time as nanoseconds since 1970; without an offset it is on the zone's clock."""
    try:
        instant = datetime.fromisoformat(text)
    except ValueError as exc:
        hint = " (write the + of an offset as %2B)" if " " in text else ""
        raise HTTPException(status_code=400, detail=f"Invalid {name} '{text}'{hint}") from exc
    if instant.tzinfo is None:
        instant = instant.replace(tzinfo=time_zone)
    since_epoch = instant - _EPOCH
    if not timedelta(0) <= since_epoch <= timedelta(seconds=LAST_STORABLE_SECOND):
        raise HTTPException(status_code=400, detail=f"The {name} '{text}' is outside the years that can be stored")
    # Integers throughout: a float would lose the last digits.
    return since_epoch // timedelta(microseconds=1) * 1_000


def require_time_zone(name: str) -> ZoneInfo:
    """An unknown zone is refused: counting in UTC instead would show wrong hours."""
    try:
        return load_time_zone(name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
