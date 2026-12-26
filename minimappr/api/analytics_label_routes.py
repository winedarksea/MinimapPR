"""Label and classifier lists: ``GET /api/v1/labels``, ``/analytics/labels`` and ``/analytics/classifiers``."""

from __future__ import annotations

import time

from fastapi import APIRouter, Query, Request

from minimappr.api.analytics_filter_parameters import AnalyticsFilters
from minimappr.api.analytics_window import PeriodEnd, PeriodStart, period_ns, window_answered
from minimappr.api.client_disconnect import EndsWithItsClientRoute
from minimappr.api.request_state import require_state

DEFAULT_WINDOW = "30d"

analytics_label_router = APIRouter(route_class=EndsWithItsClientRoute)


@analytics_label_router.get("/api/v1/labels")
async def list_known_labels(request: Request) -> dict:
    """Return every classifier- or operator-known label for editable UI suggestions."""
    state = require_state(request)
    labels = await state.storage.list_labels()
    return {
        "labels": [
            {
                "name": row["name"],
                "category": row.get("category") or "unknown",
                "source": row.get("source"),
            }
            for row in labels
        ]
    }


@analytics_label_router.get("/api/v1/analytics/labels")
async def get_analytics_labels(
    request: Request,
    filters: AnalyticsFilters,
    window: str | None = Query(default=None, description=f"period up to now, e.g. 24h or 7d; default {DEFAULT_WINDOW}"),
    start: PeriodStart = None,
    end: PeriodEnd = None,
    tz: str = Query(default="UTC", description="IANA tz of a `start` or `end` without an offset"),
) -> dict:
    """Every label heard in the period, with counts and first/last heard; `total` is the calls of all labels."""
    state = require_state(request)
    now_ns = time.time_ns()
    start_ns, end_ns = period_ns(window, start, end, tz, default_window=DEFAULT_WINDOW, now_ns=now_ns)
    rows = await state.storage.label_summaries(filters.over_period(start_ns, end_ns))
    return {
        "window": window_answered(window, start, default_window=DEFAULT_WINDOW),
        "basis": filters.basis.value,
        "now_ns": now_ns,
        "labels": rows,
        "label_count": len(rows),
        "total": sum(row["count"] for row in rows),
    }


@analytics_label_router.get("/api/v1/analytics/classifiers")
async def get_analytics_classifiers(request: Request) -> dict:
    """Distinct classifiers that have produced detections, with counts — powers the analysis-page filter."""
    state = require_state(request)
    rows = await state.storage.list_classifiers()
    return {"classifiers": rows}
