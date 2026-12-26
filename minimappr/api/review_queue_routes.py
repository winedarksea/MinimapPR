"""The calls that wait for a person's decision: ``GET /api/v1/review/queue``.

``/api/v1/review/queue/calls/{id}`` tells whether one call belongs there. People's voices
are in neither answer.
"""

from __future__ import annotations

import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel

from minimappr.api.client_disconnect import EndsWithItsClientRoute
from minimappr.api.request_state import require_state
from minimappr.storage.detection_paging import DetectionPageCursor, UnusablePageCursor
from minimappr.storage.review_queue_limits import RECENT_DAYS
from minimappr.storage.review_queue_queries import ReviewQueueCall
from minimappr.storage.review_queue_scope import ReviewQueueScope

DEFAULT_PAGE_SIZE = 50
LARGEST_PAGE_SIZE = 200

review_queue_router = APIRouter(route_class=EndsWithItsClientRoute)


class ReviewQueueScopeAnswer(BaseModel):
    """What was asked for, with the limits to state beside it."""

    include_uncertain: bool
    all_sounds: bool
    recent_days: int
    normal_confidence: float


class ReviewQueueAnswer(BaseModel):
    scope: ReviewQueueScopeAnswer
    # The distinct calls over all pages; calls stored after the first page are in none of them.
    total: int
    calls: list[ReviewQueueCall]
    # None on the last page.
    next_cursor: str | None


class ReviewQueueCallAnswer(BaseModel):
    scope: ReviewQueueScopeAnswer
    # None for a voice.
    call: ReviewQueueCall | None
    # Empty for a listed call; else of "decided", "not_recent", "ahead_of_clock", "voice", "uncertain", "not_a_bird".
    not_listed_because: list[str]


def _scope_ending_now(
    request: Request,
    include_uncertain: bool = Query(default=False, description="also calls below the normal ID score"),
    all_sounds: bool = Query(default=False, description="also sounds that are not animals; never people's voices"),
) -> ReviewQueueScope:
    settings = require_state(request).settings
    return ReviewQueueScope.ending_at(
        time.time_ns(),
        settings.review_queue_clock_tolerance_seconds,
        normal_confidence=settings.detection_min_confidence,
        include_uncertain=include_uncertain,
        all_sounds=all_sounds,
    )


ScopeEndingNow = Annotated[ReviewQueueScope, Depends(_scope_ending_now)]


def _scope_answer(scope: ReviewQueueScope) -> ReviewQueueScopeAnswer:
    return ReviewQueueScopeAnswer(
        include_uncertain=scope.include_uncertain,
        all_sounds=scope.all_sounds,
        recent_days=RECENT_DAYS,
        normal_confidence=scope.normal_confidence,
    )


@review_queue_router.get("/api/v1/review/queue")
async def list_review_queue(
    request: Request,
    scope: ScopeEndingNow,
    limit: int = Query(default=DEFAULT_PAGE_SIZE, ge=1, le=LARGEST_PAGE_SIZE),
    cursor: str | None = Query(default=None, description="`next_cursor` of the page before, with the same toggles"),
) -> ReviewQueueAnswer:
    """Calls without a decision, newest first."""
    try:
        page_cursor = None if cursor is None else DetectionPageCursor.decode(cursor)
        if page_cursor is not None:
            # The period of the first page: one that ends now would let calls fall out between pages.
            scope = ReviewQueueScope(
                start_ns=page_cursor.period_start_ns,
                end_ns=page_cursor.period_end_ns,
                normal_confidence=scope.normal_confidence,
                include_uncertain=scope.include_uncertain,
                all_sounds=scope.all_sounds,
            )
        page = await require_state(request).storage.review_queue_page(scope, limit=limit, cursor=page_cursor)
    except UnusablePageCursor as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ReviewQueueAnswer(
        scope=_scope_answer(scope),
        total=page.total,
        calls=page.calls,
        next_cursor=None if page.next_cursor is None else page.next_cursor.encode(),
    )


@review_queue_router.get("/api/v1/review/queue/calls/{detection_id}")
async def get_review_queue_call(detection_id: str, request: Request, scope: ScopeEndingNow) -> ReviewQueueCallAnswer:
    """A call opened by its address, and why the queue does not list it."""
    found = await require_state(request).storage.review_queue_call(scope, detection_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Detection not found")
    call, not_listed_because = found
    return ReviewQueueCallAnswer(
        scope=_scope_answer(scope),
        call=None if "voice" in not_listed_because else call,
        not_listed_because=not_listed_because,
    )
