"""Label and classifier lists: ``GET /api/v1/labels``, ``/analytics/labels`` and ``/analytics/classifiers``."""

from __future__ import annotations

import time

from fastapi import APIRouter, Query, Request

from minimappr.api.analytics_window import parse_window_ns
from minimappr.api.request_state import require_state
from minimappr.config import Settings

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
    window: str = Query(default="30d", description="Window: e.g. 1h, 24h, 7d, 30d, 365d"),
    classifier: str | None = Query(default=None, description="restrict to this classifier's winning detections"),
) -> dict:
    """List of labels seen within `window`, with counts + first/last-seen."""
    state = require_state(request)
    settings: Settings = state.settings
    window_ns = parse_window_ns(window)
    now_ns = time.time_ns()
    rows = await state.storage.label_summaries(
        now_ns=now_ns,
        window_ns=window_ns,
        min_label_confidence=settings.detection_min_confidence,
        classifier=classifier,
    )
    return {"window": window, "now_ns": now_ns, "labels": rows}


@analytics_label_router.get("/api/v1/analytics/classifiers")
async def get_analytics_classifiers(request: Request) -> dict:
    """Distinct classifiers that have produced detections, with counts — powers the analysis-page filter."""
    state = require_state(request)
    rows = await state.storage.list_classifiers()
    return {"classifiers": rows}
