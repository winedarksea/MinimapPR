"""``GET /api/v1/analytics/labels/{label}``: one label's history."""

from __future__ import annotations

import time

from fastapi import APIRouter, Query, Request

from minimappr.api.analytics_window import parse_window_ns, require_time_zone
from minimappr.api.request_state import require_state
from minimappr.config import Settings
from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter

analytics_label_detail_router = APIRouter()


# `:path`, because a label may hold a slash and the server decodes `%2F` before routing.
@analytics_label_detail_router.get("/api/v1/analytics/labels/{label:path}")
async def get_analytics_label_detail(
    request: Request,
    label: str,
    window: str = Query(default="30d"),
    recent_limit: int = Query(default=50, ge=1, le=500),
    tz: str = Query(default="UTC", description="IANA tz of the hour, weekday and month histograms"),
    classifier: str | None = Query(default=None, description="restrict to this classifier's winning detections"),
) -> dict:
    """Per-label aggregates: hour-of-day, day-of-week, month, recent detections, and the filters they answer."""
    state = require_state(request)
    settings: Settings = state.settings
    window_ns = parse_window_ns(window)
    time_zone = require_time_zone(tz)
    now_ns = time.time_ns()
    detail = await state.storage.label_detail(
        AnalyticsDetectionFilter(
            start_ns=now_ns - window_ns,
            end_ns=now_ns,
            min_label_confidence=settings.detection_min_confidence,
            classifier=classifier,
            label=label,
        ),
        time_zone=time_zone,
        recent_limit=recent_limit,
    )
    return {**detail, "window": window, "tz": tz, "classifier": classifier}
