"""Pages of stored detections, newest heard first, that stay whole while calls arrive.

``read_detection_page`` takes any condition on ``detections``. The first page
notes the newest entry of ``detection_list_changes``; no page lists a call stored
after it, also not a late report of an older sound, nor lists a call again whose
time was changed after it was sent. Each page continues after the last call sent,
not at an offset. ``total`` is the calls sent so far plus those still to come, so
it equals the number of distinct calls over all pages even when some are deleted,
merged, moved or reviewed in between.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from typing import Any

from minimappr.storage.detection_list_changes import has_every_change_after, newest_change

_LARGEST_SQLITE_INTEGER = 2**63 - 1


class UnusablePageCursor(ValueError):
    """The cursor is not one of ours, or belongs to other filters."""


@dataclass(frozen=True, slots=True)
class DetectionPageCursor:
    """Where the next page begins. Opaque to clients (``encode``)."""

    # The period of the first page; one counted back from "now" would move between pages.
    period_start_ns: int
    period_end_ns: int
    newest_change: int
    listed_count: int
    last_timestamp_ns: int
    last_id: str
    condition_fingerprint: str

    def encode(self) -> str:
        return base64.urlsafe_b64encode(json.dumps(astuple(self)).encode()).decode().rstrip("=")

    @classmethod
    def decode(cls, text: str) -> DetectionPageCursor:
        try:
            values = json.loads(base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True))
        except (binascii.Error, ValueError, RecursionError) as exc:
            raise UnusablePageCursor("The page cursor is unreadable; start again without it") from exc
        if (
            not isinstance(values, list)
            or [type(value) for value in values] != [int] * 5 + [str] * 2
            or not all(0 <= value <= _LARGEST_SQLITE_INTEGER for value in values[:5])
        ):
            raise UnusablePageCursor("The page cursor is unreadable; start again without it")
        return cls(*values)


@dataclass(frozen=True, slots=True)
class DetectionPage:
    rows: list[Any]
    total: int
    next_cursor: DetectionPageCursor | None


async def read_detection_page(
    db: Any,
    *,
    where: str,
    parameters: Sequence[object],
    period_ns: tuple[int, int],
    limit: int,
    cursor: DetectionPageCursor | None = None,
) -> DetectionPage:
    """One page of the detections that meet `where`.

    With a `cursor`, `where` must be the condition of the first page, with the
    cursor's own period in it; any other condition is refused.
    """
    fingerprint = _fingerprint(where, parameters)
    if cursor is not None and cursor.condition_fingerprint != fingerprint:
        raise UnusablePageCursor("The page cursor belongs to other filters; start again without it")
    if cursor is None:
        first_page_change = await newest_change(db)
        listed_before = 0
        position = None
    else:
        first_page_change = cursor.newest_change
        if not await has_every_change_after(db, first_page_change):
            raise UnusablePageCursor("The list was begun too many calls ago; start again without the cursor")
        listed_before = cursor.listed_count
        position = (cursor.last_timestamp_ns, cursor.last_id)

    to_come, to_come_parameters = _still_to_come(first_page_change, position)
    rows = list(
        await (
            await db.execute(
                f"SELECT * FROM detections WHERE ({where}) AND {to_come} ORDER BY timestamp_ns DESC, id DESC LIMIT ?",
                (*parameters, *to_come_parameters, int(limit)),
            )
        ).fetchall()
    )
    listed = listed_before + len(rows)
    if len(rows) < limit:
        return DetectionPage(rows=rows, total=listed, next_cursor=None)

    position = (int(rows[-1]["timestamp_ns"]), rows[-1]["id"])
    to_come, to_come_parameters = _still_to_come(first_page_change, position)
    ((remaining,),) = await (
        await db.execute(
            f"SELECT COUNT(*) FROM detections WHERE ({where}) AND {to_come}", (*parameters, *to_come_parameters)
        )
    ).fetchall()
    next_cursor = DetectionPageCursor(
        period_start_ns=int(period_ns[0]),
        period_end_ns=int(period_ns[1]),
        newest_change=first_page_change,
        listed_count=listed,
        last_timestamp_ns=position[0],
        last_id=position[1],
        condition_fingerprint=fingerprint,
    )
    return DetectionPage(rows=rows, total=listed + remaining, next_cursor=next_cursor if remaining else None)


def _still_to_come(first_page_change: int, position: tuple[int, str] | None) -> tuple[str, tuple[object, ...]]:
    """The condition for the calls after `position`, the last call sent; None before the first page."""
    changed = "id NOT IN (SELECT detection_id FROM detection_list_changes WHERE sequence > ? AND {})"
    if position is None:
        return changed.format("timestamp_ns_before IS NULL"), (first_page_change,)
    timestamp_ns, detection_id = position
    # A changed call is left out only if it stood where pages have been sent already.
    stored_or_sent = "(timestamp_ns_before IS NULL OR timestamp_ns_before > ? OR (timestamp_ns_before = ? AND detection_id >= ?))"
    return (
        # `timestamp_ns <=` is what the index serves; calls heard at the same instant follow by id.
        f"timestamp_ns <= ? AND (timestamp_ns < ? OR id < ?) AND {changed.format(stored_or_sent)}",
        (timestamp_ns, timestamp_ns, detection_id, first_page_change, timestamp_ns, timestamp_ns, detection_id),
    )


def _fingerprint(where: str, parameters: Sequence[object]) -> str:
    return hashlib.sha256(json.dumps([where, *parameters]).encode()).hexdigest()[:16]
