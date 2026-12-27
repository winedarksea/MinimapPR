"""``GET /api/v1/analytics/heatmap``: density of located calls by position."""

from __future__ import annotations

import time

from fastapi import APIRouter, Query, Request

from minimappr.api.analytics_filter_parameters import AnalyticsFilters
from minimappr.api.analytics_window import PeriodEnd, PeriodStart, period_ns, window_answered
from minimappr.api.client_disconnect import EndsWithItsClientRoute
from minimappr.api.request_state import require_state

DEFAULT_WINDOW = "24h"

analytics_heatmap_router = APIRouter(route_class=EndsWithItsClientRoute)


@analytics_heatmap_router.get("/api/v1/analytics/heatmap")
async def get_analytics_heatmap(
    request: Request,
    filters: AnalyticsFilters,
    window: str | None = Query(default=None, description=f"period up to now, e.g. 24h or 7d; default {DEFAULT_WINDOW}"),
    start: PeriodStart = None,
    end: PeriodEnd = None,
    tz: str = Query(default="UTC", description="IANA tz of a `start` or `end` without an offset"),
    label: str | None = Query(default=None, description="only calls that count under this label on this basis"),
    bin: float = Query(default=0.0001, ge=0.00001, le=0.1, description="side of a bin in deg"),
    max_bins: int = Query(default=5000, ge=1, le=20000),
) -> dict:
    """Located calls per bin.

    Only calls whose own position was measured are on the map. `excluded` counts
    the others by reason: `direction_only` (the distance is an assumption),
    `heard_only` (the position is the node's) and `no_map_position`.
    `located_calls` and `bin_count` cover all bins, also those past `max_bins`.
    """
    state = require_state(request)
    now_ns = time.time_ns()
    start_ns, end_ns = period_ns(window, start, end, tz, default_window=DEFAULT_WINDOW, now_ns=now_ns)
    heatmap = await state.storage.heatmap_bins(
        filters.over_period(start_ns, end_ns, label=label), bin_deg=bin, max_bins=max_bins
    )
    return {
        "window": window_answered(window, start, default_window=DEFAULT_WINDOW),
        "basis": filters.basis.value,
        "label": label,
        "bin_deg": bin,
        "now_ns": now_ns,
        **heatmap,
    }
