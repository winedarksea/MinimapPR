"""Pages of stored detections, newest heard first, that stay whole while calls arrive.

``read_detection_page`` takes any condition on ``detections``. The first page
notes the newest row; the pages after it leave out every row stored later, also
a late report of an older sound. Each page continues after the last call sent,
not at an offset. ``total`` is the calls sent so far plus those still to come, so
it equals the number of distinct calls over all pages even when some are deleted,
merged or reviewed in between.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
from collections.abc import Sequence
from dataclasses import astuple, dataclass
from typing import Any

_LARGEST_SQLITE_INTEGER = 2**63 - 1


class UnusablePageCursor(ValueError):
    """The cursor is not one of ours, or belongs to other filters."""


@dataclass(frozen=True, slots=True)
class DetectionPageCursor:
    """Where the next page begins. Opaque to clients (``encode``)."""

    # The period of the first page; one counted back from "now" would move between pages.
    period_start_ns: int
    period_end_ns: int
    newest_rowid: int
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
    newest_rowid = cursor.newest_rowid if cursor is not None else await _newest_rowid(db)
    listed_before = cursor.listed_count if cursor is not None else 0
    # The unary plus keeps SQLite from walking the table by rowid.
    condition = f"({where}) AND +rowid <= ?"
    condition_parameters = (*parameters, newest_rowid)

    after, after_parameters = _after(cursor.last_timestamp_ns, cursor.last_id) if cursor is not None else ("", ())
    rows = await (
        await db.execute(
            f"SELECT * FROM detections WHERE {condition}{after} ORDER BY timestamp_ns DESC, id DESC LIMIT ?",
            (*condition_parameters, *after_parameters, int(limit)),
        )
    ).fetchall()
    rows = list(rows)
    listed = listed_before + len(rows)
    if len(rows) < limit:
        return DetectionPage(rows=rows, total=listed, next_cursor=None)

    last = rows[-1]
    after, after_parameters = _after(last["timestamp_ns"], last["id"])
    remaining = (
        await (
            await db.execute(
                f"SELECT COUNT(*) FROM detections WHERE {condition}{after}", (*condition_parameters, *after_parameters)
            )
        ).fetchone()
    )[0]
    next_cursor = DetectionPageCursor(
        period_start_ns=int(period_ns[0]),
        period_end_ns=int(period_ns[1]),
        newest_rowid=newest_rowid,
        listed_count=listed,
        last_timestamp_ns=int(last["timestamp_ns"]),
        last_id=last["id"],
        condition_fingerprint=fingerprint,
    )
    return DetectionPage(rows=rows, total=listed + remaining, next_cursor=next_cursor if remaining else None)


def _after(timestamp_ns: int, detection_id: str) -> tuple[str, tuple[object, ...]]:
    # `timestamp_ns <=` is what the index serves; calls heard at the same instant follow by id.
    return " AND timestamp_ns <= ? AND (timestamp_ns < ? OR id < ?)", (timestamp_ns, timestamp_ns, detection_id)


async def _newest_rowid(db: Any) -> int:
    row = await (await db.execute("SELECT MAX(rowid) FROM detections")).fetchone()
    return int(row[0] or 0)


def _fingerprint(where: str, parameters: Sequence[object]) -> str:
    return hashlib.sha256(json.dumps([where, *parameters]).encode()).hexdigest()[:16]
