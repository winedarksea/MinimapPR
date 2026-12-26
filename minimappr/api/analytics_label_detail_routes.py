"""``GET /api/v1/analytics/labels/{label}``: one label's history."""

from __future__ import annotations

import time

from fastapi import APIRouter, Query, Request

from minimappr.api.analytics_window import parse_window_ns
from minimappr.api.request_state import require_state
from minimappr.config import Settings

analytics_label_detail_router = APIRouter()


@analytics_label_detail_router.get("/api/v1/analytics/labels/{label}")
async def get_analytics_label_detail(
    request: Request,
    label: str,
    window: str = Query(default="30d"),
    recent_limit: int = Query(default=50, ge=1, le=500),
) -> dict:
    """Per-label aggregates: hour-of-day, day-of-week, month, recent detections."""
    state = require_state(request)
    settings: Settings = state.settings
    window_ns = parse_window_ns(window)
    now_ns = time.time_ns()
    return await state.storage.label_detail(
        label,
        now_ns=now_ns,
        window_ns=window_ns,
        recent_limit=recent_limit,
        min_label_confidence=settings.detection_min_confidence,
    )
