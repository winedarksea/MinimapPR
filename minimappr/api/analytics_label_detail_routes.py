"""``GET /api/v1/analytics/labels/{label}``: one label's history."""

from __future__ import annotations

import time

from fastapi import APIRouter, Query, Request

from minimappr.api.analytics_filter_parameters import AnalyticsFilters
from minimappr.api.analytics_window import PeriodEnd, PeriodStart, period_ns, require_time_zone, window_answered
from minimappr.api.client_disconnect import EndsWithItsClientRoute
from minimappr.api.request_state import require_state

DEFAULT_WINDOW = "30d"

analytics_label_detail_router = APIRouter(route_class=EndsWithItsClientRoute)


# `:path`, because a label may hold a slash and the server decodes `%2F` before routing.
@analytics_label_detail_router.get("/api/v1/analytics/labels/{label:path}")
async def get_analytics_label_detail(
    request: Request,
    label: str,
    filters: AnalyticsFilters,
    window: str | None = Query(default=None, description=f"period up to now, e.g. 24h or 7d; default {DEFAULT_WINDOW}"),
    start: PeriodStart = None,
    end: PeriodEnd = None,
    recent_limit: int = Query(default=50, ge=1, le=500),
    tz: str = Query(default="UTC", description="IANA tz of the hour, weekday and month histograms, and of a `start` or `end` without an offset"),
) -> dict:
    """Per-label aggregates: hour-of-day, day-of-week, month, recent detections, and the filters they answer."""
    state = require_state(request)
    start_ns, end_ns = period_ns(window, start, end, tz, default_window=DEFAULT_WINDOW, now_ns=time.time_ns())
    detail = await state.storage.label_detail(
        filters.over_period(start_ns, end_ns, label=label),
        time_zone=require_time_zone(tz),
        recent_limit=recent_limit,
    )
    return {
        **detail,
        "window": window_answered(window, start, default_window=DEFAULT_WINDOW),
        "tz": tz,
        "classifier": filters.classifier,
        "basis": filters.basis.value,
    }
