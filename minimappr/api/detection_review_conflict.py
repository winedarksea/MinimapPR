"""Keeps one client's review of a detection from silently replacing another's.

A form sends the ``review_updated_ns`` it was opened with as ``expected_review_updated_ns`` (null:
never reviewed). Clients that do not send it are never refused.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any
from weakref import WeakValueDictionary

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder

from minimappr.models import DetectionReviewUpdateRequest

REVIEW_CHANGED_ELSEWHERE_CODE = "review_changed_elsewhere"

# A lock lives as long as a request holds or awaits it.
_review_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


async def one_review_update_at_a_time(detection_id: str) -> AsyncIterator[None]:
    """Route dependency: reading the stored review and replacing it are one step."""
    lock = _review_locks.setdefault(detection_id, asyncio.Lock())
    async with lock:
        yield


def next_review_updated_ns(detection: Mapping[str, Any]) -> int:
    """Now, but always later than the stored time, which names a version of the review."""
    return max(time.time_ns(), (detection.get("review_updated_ns") or 0) + 1)


def refuse_outdated_review(
    payload: DetectionReviewUpdateRequest, detection: Mapping[str, Any], requested: Mapping[str, Any]
) -> None:
    """409 with the current record when the form was opened with another review than the stored one.

    ``requested`` holds the review columns as they would be stored. When they are stored already,
    the client repeats a save whose answer it never got.
    """
    if "expected_review_updated_ns" not in payload.model_fields_set:
        return
    if payload.expected_review_updated_ns == detection.get("review_updated_ns"):
        return
    if all((detection.get(column) or None) == (value or None) for column, value in requested.items()):
        return
    raise HTTPException(
        status_code=409,
        detail={
            "code": REVIEW_CHANGED_ELSEWHERE_CODE,
            "message": "The review was changed since this form was opened",
            "detection": jsonable_encoder(detection),
        },
    )
