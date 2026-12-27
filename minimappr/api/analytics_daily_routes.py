"""``GET /api/v1/analytics/daily``: calls per label and hour."""

from __future__ import annotations

import time
from datetime import datetime
from typing import Literal
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException, Query, Request

from minimappr.api.analytics_filter_parameters import AnalyticsFilters
from minimappr.api.analytics_window import require_time_zone
from minimappr.api.client_disconnect import EndsWithItsClientRoute
from minimappr.api.request_state import require_state
from minimappr.core.analytics_time_buckets import (
    NANOSECONDS_PER_SECOND,
    day_hour_edges,
    local_iso_text,
    rolling_hour_edges,
)

analytics_daily_router = APIRouter(route_class=EndsWithItsClientRoute)


@analytics_daily_router.get("/api/v1/analytics/daily")
async def get_analytics_daily(
    request: Request,
    filters: AnalyticsFilters,
    end: str | None = Query(default=None, description="ISO 8601 end timestamp (rolling mode)"),
    date: str | None = Query(default=None, description="YYYY-MM-DD local calendar date"),
    hours: int = Query(default=24, ge=1, le=168),
    tz: str = Query(default="UTC", description="IANA tz for bucket edges and 'calendar' mode"),
    max_labels: int = Query(default=64, ge=1, le=256),
) -> dict:
    """Daily detection activity matrix.

    Two modes:
    - rolling (default): the `hours` elapsed hours up to and including the local
      hour of `end`, which defaults to now.
    - calendar: `date=YYYY-MM-DD` → that local day, 23 to 25 hours long.

    `hours` in the answer is the number of buckets; `bucket_starts` are their
    start instants in local time with the offset of that instant. `today` is the
    current date in the zone.

    `labels` holds the `max_labels` most heard of `label_count`; `total` and
    `bucket_totals` count the calls of all labels.
    """
    time_zone = require_time_zone(tz)
    state = require_state(request)
    now = datetime.fromtimestamp(time.time_ns() // NANOSECONDS_PER_SECOND, time_zone)

    mode: Literal["rolling", "calendar"]
    if date is not None:
        mode = "calendar"
        edges = _calendar_edges(date, time_zone)
    else:
        mode = "rolling"
        edges = _rolling_edges(end, hours, now, time_zone)

    edges_ns = [edge * NANOSECONDS_PER_SECOND for edge in edges]
    matrix = await state.storage.detection_matrix(
        filters.over_period(edges_ns[0], edges_ns[-1]), bucket_edges_ns=edges_ns, max_labels=max_labels
    )
    headings = [local_iso_text(edge, time_zone) for edge in edges]
    return {
        "mode": mode,
        "tz": tz,
        "basis": filters.basis.value,
        "today": now.date().isoformat(),
        "hours": len(edges) - 1,
        "start": headings[0],
        "end": headings[-1],
        "bucket_starts": headings[:-1],
        "labels": matrix.labels,
        "label_count": matrix.label_count,
        "counts": matrix.counts,
        "label_totals": [sum(row) for row in matrix.counts],
        "bucket_totals": matrix.bucket_totals,
        "total": sum(matrix.bucket_totals),
    }


def _calendar_edges(date: str, time_zone: ZoneInfo) -> list[int]:
    try:
        return day_hour_edges(datetime.strptime(date, "%Y-%m-%d").date(), time_zone)
    except (ValueError, OverflowError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid date '{date}': {exc}") from exc


def _rolling_edges(end: str | None, hours: int, now: datetime, time_zone: ZoneInfo) -> list[int]:
    try:
        last_included = now if end is None else datetime.fromisoformat(end.replace("Z", "+00:00"))
        if last_included.tzinfo is None:
            last_included = last_included.replace(tzinfo=time_zone)
        return rolling_hour_edges(last_included.astimezone(time_zone), hours)
    except (ValueError, OverflowError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid end '{end}': {exc}") from exc
