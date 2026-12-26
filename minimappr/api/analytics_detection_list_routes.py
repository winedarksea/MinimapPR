"""``GET /api/v1/analytics/detections``: the calls behind an Analysis count."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Query, Request

from minimappr.api.analytics_filter_parameters import AnalyticsFilters
from minimappr.api.analytics_window import parse_instant_ns, parse_window_ns, require_time_zone
from minimappr.api.request_state import require_state
from minimappr.storage.detection_paging import DetectionPageCursor, UnusablePageCursor

DEFAULT_WINDOW = "30d"
DEFAULT_PAGE_SIZE = 50
LARGEST_PAGE_SIZE = 200

analytics_detection_list_router = APIRouter()


@analytics_detection_list_router.get("/api/v1/analytics/detections")
async def list_analytics_detections(
    request: Request,
    filters: AnalyticsFilters,
    label: str | None = Query(default=None, description="only calls that count under this label on this basis"),
    window: str | None = Query(default=None, description=f"period up to now, e.g. 24h or 7d; default {DEFAULT_WINDOW}"),
    start: str | None = Query(default=None, description="ISO 8601 start, included; replaces `window`"),
    end: str | None = Query(default=None, description="ISO 8601 end, not included; default now"),
    tz: str = Query(default="UTC", description="IANA tz of a `start` or `end` without an offset"),
    limit: int = Query(default=DEFAULT_PAGE_SIZE, ge=1, le=LARGEST_PAGE_SIZE),
    cursor: str | None = Query(default=None, description="`next_cursor` of the page before, with the same filters"),
) -> dict:
    """Calls heard in a period, newest first, faint ones included.

    `total` counts the distinct calls over all pages; calls stored after the
    first page are in none of them. `next_cursor` is null on the last page.
    """
    state = require_state(request)
    require_time_zone(tz)
    start_ns, end_ns = _period_ns(window, start, end, tz, now_ns=time.time_ns())
    try:
        page_cursor = None if cursor is None else DetectionPageCursor.decode(cursor)
        if page_cursor is not None:
            cursor_period_ns = (page_cursor.period_start_ns, page_cursor.period_end_ns)
            _require_same_period(
                (start_ns, end_ns), cursor_period_ns, is_fixed_start=start is not None, has_end=end is not None
            )
            start_ns, end_ns = cursor_period_ns
        detections, total, next_cursor = await state.storage.analytics_detection_page(
            filters.over_period(start_ns, end_ns, label=label), limit=limit, cursor=page_cursor
        )
    except UnusablePageCursor as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "label": label,
        "basis": filters.basis.value,
        "classifier": filters.classifier,
        "tz": tz,
        "start_ns": start_ns,
        "end_ns": end_ns,
        "total": total,
        "detections": detections,
        "next_cursor": None if next_cursor is None else next_cursor.encode(),
    }


def _period_ns(window: str | None, start: str | None, end: str | None, tz: str, *, now_ns: int) -> tuple[int, int]:
    if start is None:
        if end is not None:
            raise HTTPException(status_code=400, detail="`end` needs a `start`")
        return now_ns - parse_window_ns(DEFAULT_WINDOW if window is None else window), now_ns
    if window is not None:
        raise HTTPException(status_code=400, detail="Give either `window` or `start`, not both")
    time_zone = require_time_zone(tz)
    start_ns = parse_instant_ns("start", start, time_zone)
    end_ns = now_ns if end is None else parse_instant_ns("end", end, time_zone)
    if end_ns <= start_ns:
        raise HTTPException(status_code=400, detail="The period ends before it starts")
    return start_ns, end_ns


def _require_same_period(
    asked_ns: tuple[int, int], cursor_ns: tuple[int, int], *, is_fixed_start: bool, has_end: bool
) -> None:
    """A period that ends "now" has moved since the first page; its length or start has not."""
    if is_fixed_start:
        is_same = asked_ns == cursor_ns if has_end else asked_ns[0] == cursor_ns[0]
    else:
        is_same = asked_ns[1] - asked_ns[0] == cursor_ns[1] - cursor_ns[0]
    if not is_same:
        raise UnusablePageCursor("The page cursor belongs to another period; start again without it")
