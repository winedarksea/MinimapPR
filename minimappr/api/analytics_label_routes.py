"""Label and classifier lists: ``GET /api/v1/labels``, ``/analytics/labels`` and ``/analytics/classifiers``."""

from __future__ import annotations

import time

from fastapi import APIRouter, Query, Request

from minimappr.api.analytics_filter_parameters import AnalyticsFilters
from minimappr.api.analytics_window import parse_window_ns
from minimappr.api.request_state import require_state

analytics_label_router = APIRouter()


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
    window: str = Query(default="30d", description="Window: e.g. 1h, 24h, 7d, 30d, 365d"),
) -> dict:
    """Every label heard within `window`, with counts and first/last heard; `total` is the calls of all labels."""
    state = require_state(request)
    window_ns = parse_window_ns(window)
    now_ns = time.time_ns()
    rows = await state.storage.label_summaries(filters.over_period(now_ns - window_ns, now_ns))
    return {
        "window": window,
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
