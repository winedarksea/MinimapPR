"""``GET /api/v1/analytics/heatmap``: density of located calls by position."""

from __future__ import annotations

import time

from fastapi import APIRouter, Query, Request

from minimappr.api.analytics_filter_parameters import AnalyticsFilters
from minimappr.api.analytics_window import parse_window_ns
from minimappr.api.request_state import require_state

analytics_heatmap_router = APIRouter()


@analytics_heatmap_router.get("/api/v1/analytics/heatmap")
async def get_analytics_heatmap(
    request: Request,
    filters: AnalyticsFilters,
    window: str = Query(default="24h"),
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
    window_ns = parse_window_ns(window)
    now_ns = time.time_ns()
    heatmap = await state.storage.heatmap_bins(
        filters.over_period(now_ns - window_ns, now_ns, label=label), bin_deg=bin, max_bins=max_bins
    )
    return {
        "window": window, "basis": filters.basis.value, "label": label, "bin_deg": bin, "now_ns": now_ns, **heatmap
    }
