"""Pages of stored detections, newest heard first, that stay whole while calls arrive.

``read_detection_page`` takes any condition on ``detections``. The first page
notes the newest entry of ``detection_list_changes``; no page lists a call stored
after it, also not a late report of an older sound. Each page continues after the
last call sent, not at an offset. A call whose time changes can cross that place,
so the cursor names those that did: one already sent is not listed again, one not
yet sent stays to come unless it is now newer than the last call sent. ``total``
is the calls sent so far plus those still to come, so it equals the number of
distinct calls over all pages even when some are deleted, merged, moved or
reviewed in between.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from collections.abc import Sequence
from dataclasses import astuple, dataclass, field
from typing import Any

from minimappr.storage.detection_list_changes import has_every_change_after, newest_change

_LARGEST_SQLITE_INTEGER = 2**63 - 1
_CURSOR_VALUE_TYPES = (int, int, int, int, int, int, str, str, list, list)


class UnusablePageCursor(ValueError):
    """The cursor is not one of ours, or belongs to other filters."""


@dataclass(frozen=True, slots=True)
class DetectionPageCursor:
    """Where the next page begins. Opaque to clients (``encode``)."""

    # The period of the first page; one counted back from "now" would move between pages.
    period_start_ns: int
    period_end_ns: int
    # No page lists a call stored after this entry of ``detection_list_changes``.
    first_page_change: int
    # The entries up to here are taken into account in the two lists below.
    seen_change: int
    listed_count: int
    last_timestamp_ns: int
    last_id: str
    condition_fingerprint: str
    # Calls whose time changed so that they crossed the last call sent.
    sent_but_now_older: tuple[str, ...] = field(default=())
    unsent_but_now_newer: tuple[str, ...] = field(default=())

    @property
    def position(self) -> tuple[int, str]:
        return self.last_timestamp_ns, self.last_id

    def encode(self) -> str:
        return base64.urlsafe_b64encode(json.dumps(astuple(self)).encode()).decode().rstrip("=")

    @classmethod
    def decode(cls, text: str) -> DetectionPageCursor:
        try:
            values = json.loads(base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True))
        except (binascii.Error, ValueError, RecursionError) as exc:
            raise UnusablePageCursor("The page cursor is unreadable; start again without it") from exc
        if not isinstance(values, list) or tuple(type(value) for value in values) != _CURSOR_VALUE_TYPES:
            raise UnusablePageCursor("The page cursor is unreadable; start again without it")
        *numbers_and_texts, sent_but_now_older, unsent_but_now_newer = values
        if not (
            all(0 <= value <= _LARGEST_SQLITE_INTEGER for value in values if isinstance(value, int))
            and all(isinstance(call_id, str) for call_id in (*sent_but_now_older, *unsent_but_now_newer))
        ):
            raise UnusablePageCursor("The page cursor is unreadable; start again without it")
        return cls(*numbers_and_texts, tuple(sent_but_now_older), tuple(unsent_but_now_newer))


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
    most_calls_named: int,
    cursor: DetectionPageCursor | None = None,
) -> DetectionPage:
    """One page of the detections that meet `where`.

    With a `cursor`, `where` must be the condition of the first page, with the
    cursor's own period in it; any other condition is refused. All statements
    must see one state of the database (``AnalyticsReadPool.snapshot``).
    """
    fingerprint = _fingerprint(where, parameters)
    if cursor is not None and cursor.condition_fingerprint != fingerprint:
        raise UnusablePageCursor("The page cursor belongs to other filters; start again without it")
    seen_change = await newest_change(db)
    if cursor is None:
        first_page_change = seen_change
        listed_before = 0
        position = None
        sent_but_now_older, unsent_but_now_newer = set(), set()
    else:
        first_page_change = cursor.first_page_change
        if not await has_every_change_after(db, first_page_change):
            raise UnusablePageCursor("Too much has changed since this list was begun; start again without the cursor")
        listed_before = cursor.listed_count
        position = cursor.position
        sent_but_now_older, unsent_but_now_newer = await _calls_across_the_position(db, cursor, most_calls_named)

    to_come, to_come_parameters = _still_to_come(position, first_page_change, sent_but_now_older)
    rows = list(
        await db.execute_fetchall(
            f"SELECT * FROM detections WHERE ({where}) AND {to_come} ORDER BY timestamp_ns DESC, id DESC LIMIT ?",
            (*parameters, *to_come_parameters, int(limit)),
        )
    )
    listed = listed_before + len(rows)
    if len(rows) < limit:
        return DetectionPage(rows=rows, total=listed, next_cursor=None)

    position = (int(rows[-1]["timestamp_ns"]), rows[-1]["id"])
    sent_but_now_older = await _still_after(db, position, sent_but_now_older)
    to_come, to_come_parameters = _still_to_come(position, first_page_change, sent_but_now_older)
    ((remaining,),) = await db.execute_fetchall(
        f"SELECT COUNT(*) FROM detections WHERE ({where}) AND {to_come}", (*parameters, *to_come_parameters)
    )
    next_cursor = DetectionPageCursor(
        period_start_ns=int(period_ns[0]),
        period_end_ns=int(period_ns[1]),
        first_page_change=first_page_change,
        seen_change=seen_change,
        listed_count=listed,
        last_timestamp_ns=position[0],
        last_id=position[1],
        condition_fingerprint=fingerprint,
        sent_but_now_older=tuple(sorted(sent_but_now_older)),
        unsent_but_now_newer=tuple(sorted(unsent_but_now_newer)),
    )
    return DetectionPage(rows=rows, total=listed + remaining, next_cursor=next_cursor if remaining else None)


async def _calls_across_the_position(
    db: Any, cursor: DetectionPageCursor, most_calls_named: int
) -> tuple[set[str], set[str]]:
    """The cursor's two lists, brought up to date with the times changed since its page.

    The first change after that page tells where a call stood then: at or above
    the last call sent it had been sent, unless it is known to have come there unsent.
    """
    crossings = await db.execute_fetchall(
        """
        SELECT detection_id, (timestamp_ns_before, detection_id) >= (?1, ?2) AS stood_among_the_sent
        FROM (
            SELECT detection_id, timestamp_ns_before, MIN(sequence)
            FROM detection_list_changes WHERE sequence > ?3 GROUP BY detection_id
        ) JOIN detections ON id = detection_id
        WHERE timestamp_ns_before IS NOT NULL AND stood_among_the_sent <> ((timestamp_ns, id) >= (?1, ?2))
        LIMIT ?4
        """,
        (*cursor.position, cursor.seen_change, most_calls_named + 1),
    )
    sent_but_now_older = set(cursor.sent_but_now_older)
    unsent_but_now_newer = set(cursor.unsent_but_now_newer)
    for detection_id, stood_among_the_sent in crossings:
        if stood_among_the_sent:
            if detection_id in unsent_but_now_newer:
                unsent_but_now_newer.remove(detection_id)
            else:
                sent_but_now_older.add(detection_id)
        elif detection_id not in sent_but_now_older:
            unsent_but_now_newer.add(detection_id)
    if len(sent_but_now_older) + len(unsent_but_now_newer) > most_calls_named:
        raise UnusablePageCursor("Too much has changed since this list was begun; start again without the cursor")
    return sent_but_now_older, unsent_but_now_newer


async def _still_after(db: Any, position: tuple[int, str], detection_ids: set[str]) -> set[str]:
    """A call the list has passed again stands among the sent ones and need not be named."""
    if not detection_ids:
        return detection_ids
    marks = ", ".join("?" * len(detection_ids))
    rows = await db.execute_fetchall(
        f"SELECT id FROM detections WHERE id IN ({marks}) AND (timestamp_ns, id) < (?, ?)", (*detection_ids, *position)
    )
    return {row["id"] for row in rows}


def _still_to_come(
    position: tuple[int, str] | None, first_page_change: int, sent_but_now_older: set[str]
) -> tuple[str, tuple[object, ...]]:
    """The condition for the calls after `position`, the last call sent; None before the first page."""
    if position is None:
        return "TRUE", ()
    timestamp_ns, detection_id = position
    return (
        # `timestamp_ns <=` is what the index serves; calls heard at the same instant follow by id.
        "timestamp_ns <= ? AND (timestamp_ns < ? OR id < ?)"
        " AND id NOT IN (SELECT detection_id FROM detection_list_changes"
        " WHERE sequence > ? AND timestamp_ns_before IS NULL)"
        f" AND id NOT IN ({', '.join('?' * len(sent_but_now_older))})",
        (timestamp_ns, timestamp_ns, detection_id, first_page_change, *sorted(sent_but_now_older)),
    )


def _fingerprint(where: str, parameters: Sequence[object]) -> str:
    return hashlib.sha256(json.dumps([where, *parameters]).encode()).hexdigest()[:16]
