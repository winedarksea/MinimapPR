"""The time parameters shared by the analytics routes."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import HTTPException, Query

from minimappr.core.analytics_time_buckets import LAST_STORABLE_SECOND, NANOSECONDS_PER_SECOND, load_time_zone

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_SECONDS_PER_UNIT = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400, "y": 365 * 86400}


PeriodStart = Annotated[str | None, Query(description="ISO 8601 start, included; replaces `window`")]
PeriodEnd = Annotated[str | None, Query(description="ISO 8601 end, not included; default now; needs `start`")]


def period_ns(
    window: str | None, start: str | None, end: str | None, tz: str, *, default_window: str, now_ns: int
) -> tuple[int, int]:
    """`[start, end)` where it is given, else the window up to now.

    A bare date is midnight in the zone, so a local day is `start=<day>&end=<next day>`.
    """
    time_zone = require_time_zone(tz)
    if start is None:
        if end is not None:
            raise HTTPException(status_code=400, detail="`end` needs a `start`")
        return now_ns - parse_window_ns(default_window if window is None else window), now_ns
    if window is not None:
        raise HTTPException(status_code=400, detail="Give either `window` or `start`, not both")
    start_ns = parse_instant_ns("start", start, time_zone)
    end_ns = now_ns if end is None else parse_instant_ns("end", end, time_zone)
    if end_ns <= start_ns:
        raise HTTPException(status_code=400, detail="The period ends before it starts")
    return start_ns, end_ns


def window_answered(window: str | None, start: str | None, *, default_window: str) -> str | None:
    """The `window` an answer names; none when `start` gave the period."""
    if start is not None:
        return None
    return default_window if window is None else window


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
