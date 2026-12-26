"""``GET /api/v1/analytics/heatmap``: detection density by position."""

from __future__ import annotations

import time

from fastapi import APIRouter, Query, Request

from minimappr.api.analytics_window import parse_window_ns
from minimappr.api.request_state import require_state
from minimappr.config import Settings

analytics_heatmap_router = APIRouter()


@analytics_heatmap_router.get("/api/v1/analytics/heatmap")
async def get_analytics_heatmap(
    request: Request,
    window: str = Query(default="24h"),
    labels: str | None = Query(default=None, description="comma-separated label list"),
    bin: float = Query(default=0.0001, ge=0.00001, le=0.1, description="lat/lon rounding resolution in deg"),
    max_bins: int = Query(default=5000, ge=1, le=20000),
    classifier: str | None = Query(default=None, description="restrict to this classifier's winning detections"),
) -> dict:
    """Pre-binned geo density for the heatmap view — `[lat, lon, weight]` triplets."""
    state = require_state(request)
    settings: Settings = state.settings
    window_ns = parse_window_ns(window)
    now_ns = time.time_ns()
    label_list = [s.strip() for s in labels.split(",") if s.strip()] if labels else None
    bins = await state.storage.heatmap_bins(
        now_ns=now_ns,
        window_ns=window_ns,
        bin_deg=float(bin),
        labels=label_list,
        min_label_confidence=settings.detection_min_confidence,
        max_bins=max_bins,
        classifier=classifier,
    )
    return {"window": window, "bin_deg": float(bin), "now_ns": now_ns, "bins": bins}
