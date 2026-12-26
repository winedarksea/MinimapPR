"""Hour buckets and UTC-offset periods of a time zone, as UTC instants.

Headings and counts both come from these instants, so they cannot disagree on
the days when the clock changes. Whole seconds since 1970 throughout: time
zones change on whole seconds, and floats would lose nanoseconds.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date, datetime, timedelta
from typing import NamedTuple
from zoneinfo import ZoneInfo

NANOSECONDS_PER_SECOND = 1_000_000_000
SECONDS_PER_HOUR = 3_600
# Two changes within one step would be missed; the closest known ones are weeks apart.
OFFSET_CHANGE_SEARCH_STEP_SECONDS = 24 * SECONDS_PER_HOUR
# Event times are stored as signed 64-bit nanoseconds.
LAST_STORABLE_SECOND = (2**63 - 1) // NANOSECONDS_PER_SECOND


class UtcOffsetPeriod(NamedTuple):
    """`[start_ns, end_ns)`, during which local time is UTC plus `offset_seconds`."""

    start_ns: int
    end_ns: int
    offset_seconds: int


def load_time_zone(name: str) -> ZoneInfo:
    """The IANA zone, or `ValueError` for any name that is not one."""
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError) as exc:  # OSError: a directory such as "America", or an overlong name
        raise ValueError(f"Unknown time zone '{name}'") from exc


def local_iso_text(second: int, zone: ZoneInfo) -> str:
    return datetime.fromtimestamp(second, zone).isoformat(timespec="seconds")


def day_hour_edges(day: date, zone: ZoneInfo) -> list[int]:
    """Start of every local clock hour of `day`, then the end of the day.

    A new bucket starts whenever the local hour or the UTC offset changes: 23 to
    25 buckets, or one shorter bucket where the clock changes by half an hour.
    """
    start, end = _day_start(day, zone), _day_start(day + timedelta(days=1), zone)
    _require_storable(start, end)
    if end <= start:
        raise ValueError(f"{day.isoformat()} does not exist in {zone.key}")
    edges = [start]
    while edges[-1] < end:
        current = edges[-1]
        next_full_hour = current + SECONDS_PER_HOUR - _seconds_into_local_hour(current, zone)
        change = _first_offset_change(current, next_full_hour, zone)
        edges.append(min(end, next_full_hour if change is None else change))
    return edges


def rolling_hour_edges(last_included: datetime, hours: int) -> list[int]:
    """`hours` buckets of one elapsed hour, the last holding `last_included` (zone-aware)."""
    zone = last_included.tzinfo
    if not isinstance(zone, ZoneInfo):
        raise ValueError("A rolling window needs a time zone")
    second = int(last_included.timestamp())
    _require_storable(second)
    end = second - _seconds_into_local_hour(second, zone) + SECONDS_PER_HOUR
    edges = [end - SECONDS_PER_HOUR * hours_before_end for hours_before_end in range(hours, -1, -1)]
    _require_storable(edges[0], end)
    return edges


def utc_offset_periods(start_ns: int, end_ns: int, zone: ZoneInfo) -> Iterator[UtcOffsetPeriod]:
    """Split `[start_ns, end_ns)` where the zone's UTC offset changes."""
    period_start_ns = start_ns
    current = start_ns // NANOSECONDS_PER_SECOND
    end = -(-end_ns // NANOSECONDS_PER_SECOND)
    while current < end:
        probe = min(current + OFFSET_CHANGE_SEARCH_STEP_SECONDS, end)
        change = _first_offset_change(current, probe, zone)
        if change is not None and change * NANOSECONDS_PER_SECOND < end_ns:
            change_ns = change * NANOSECONDS_PER_SECOND
            yield UtcOffsetPeriod(period_start_ns, change_ns, _offset_seconds(current, zone))
            period_start_ns, current = change_ns, change
        else:
            current = probe
    if period_start_ns < end_ns:
        last_second = (end_ns - 1) // NANOSECONDS_PER_SECOND
        yield UtcOffsetPeriod(period_start_ns, end_ns, _offset_seconds(last_second, zone))


def _require_storable(*seconds: int) -> None:
    if min(seconds) < 0 or max(seconds) > LAST_STORABLE_SECOND:
        raise ValueError("The time is outside the years that can be stored")


def _day_start(day: date, zone: ZoneInfo) -> int:
    # Where midnight is skipped, `fold=0` applies the offset before the change,
    # which gives the instant of the change; where it is repeated, the first one.
    return int(datetime(day.year, day.month, day.day, tzinfo=zone).timestamp())


def _offset_seconds(second: int, zone: ZoneInfo) -> int:
    offset = datetime.fromtimestamp(second, zone).utcoffset()
    assert offset is not None  # A ZoneInfo always has one for a real instant.
    return int(offset.total_seconds())


def _seconds_into_local_hour(second: int, zone: ZoneInfo) -> int:
    return (second + _offset_seconds(second, zone)) % SECONDS_PER_HOUR


def _first_offset_change(after: int, until: int, zone: ZoneInfo) -> int | None:
    """First second in `(after, until]` whose offset differs from that of `after`."""
    offset = _offset_seconds(after, zone)
    if _offset_seconds(until, zone) == offset:
        return None
    unchanged, changed = after, until
    while changed - unchanged > 1:
        middle = (unchanged + changed) // 2
        if _offset_seconds(middle, zone) == offset:
            unchanged = middle
        else:
            changed = middle
    return changed
