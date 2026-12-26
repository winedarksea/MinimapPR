"""``GET /api/v1/analytics/daily``: detections per label and hour."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request

from minimappr.api.request_state import require_state
from minimappr.config import Settings

analytics_daily_router = APIRouter()


@analytics_daily_router.get("/api/v1/analytics/daily")
async def get_analytics_daily(
    request: Request,
    end: str | None = Query(default=None, description="ISO 8601 end timestamp (rolling mode)"),
    date: str | None = Query(default=None, description="YYYY-MM-DD local calendar date"),
    hours: int = Query(default=24, ge=1, le=168),
    tz: str = Query(default="UTC", description="IANA tz for bucket edges and 'calendar' mode"),
    max_labels: int = Query(default=64, ge=1, le=256),
    classifier: str | None = Query(default=None, description="restrict to this classifier's winning detections"),
) -> dict:
    """Daily detection activity matrix.

    Two modes:
    - rolling (default): `[end-hours, end]` snapped to hour boundaries;
      `end` defaults to now.
    - calendar: `date=YYYY-MM-DD` → 00:00 to 24:00 local on that date.

    Response cache-control: 30s (set by the client via frontend `fetch`).
    """
    from datetime import datetime, timedelta, timezone as _tz
    try:
        from zoneinfo import ZoneInfo
        tz_info = ZoneInfo(tz)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid tz '{tz}': {exc}") from exc

    state = require_state(request)
    settings: Settings = state.settings

    bucket_ns = 3600 * 1_000_000_000
    mode: Literal["rolling", "calendar"]
    if date is not None:
        mode = "calendar"
        try:
            y, m, d = (int(p) for p in date.split("-"))
            start_local = datetime(y, m, d, tzinfo=tz_info)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid date '{date}': {exc}") from exc
        end_local = start_local + timedelta(hours=24)
        num_buckets = 24
    else:
        mode = "rolling"
        now_utc = datetime.now(tz=_tz.utc)
        if end is None:
            end_local = now_utc.astimezone(tz_info)
        else:
            try:
                parsed = datetime.fromisoformat(end.replace("Z", "+00:00"))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid end '{end}': {exc}") from exc
            end_local = parsed.astimezone(tz_info) if parsed.tzinfo else parsed.replace(tzinfo=tz_info)
        # Snap end up to the next hour boundary (rolling window ends at "current hour").
        end_local = end_local.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
        num_buckets = hours
        start_local = end_local - timedelta(hours=num_buckets)

    start_ns = int(start_local.astimezone(_tz.utc).timestamp() * 1e9)
    end_ns = int(end_local.astimezone(_tz.utc).timestamp() * 1e9)

    labels, counts, bucket_totals = await state.storage.detection_matrix(
        start_ns=start_ns,
        end_ns=end_ns,
        bucket_ns=bucket_ns,
        min_label_confidence=settings.detection_min_confidence,
        max_labels=max_labels,
        classifier=classifier,
    )

    # Back-fill empty matrix shape when there's nothing to show, so the client
    # still gets a 24-wide row of zeros rather than length-0 arrays.
    if not labels:
        counts = []
        bucket_totals = [0] * num_buckets

    # Generate bucket_starts (ISO in the requested tz for display).
    bucket_starts = [
        (start_local + timedelta(hours=i)).isoformat(timespec="seconds")
        for i in range(num_buckets)
    ]
    label_totals = [sum(row) for row in counts]

    return {
        "mode": mode,
        "tz": tz,
        "hours": num_buckets,
        "start": start_local.isoformat(timespec="seconds"),
        "end": end_local.isoformat(timespec="seconds"),
        "bucket_starts": bucket_starts,
        "labels": labels,
        "counts": counts,
        "label_totals": label_totals,
        "bucket_totals": bucket_totals,
    }
