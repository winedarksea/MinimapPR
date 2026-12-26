"""Reads the calls that wait for a review. Which those are is in ``review_queue_scope``.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_analytics_snapshot``:
these reads can take long and must not hold up the storing of new calls).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from minimappr.storage.detection_paging import DetectionPageCursor, read_detection_page
from minimappr.storage.review_queue_scope import IS_ALERT_LINKED_SQL, ReviewQueueScope


@dataclass(frozen=True, slots=True)
class ReviewQueueCall:
    """What a list shows of a call; the rest is read when it is opened."""

    id: str
    label: str
    label_category: str
    label_confidence: float
    timestamp_ns: int
    source_node_id: str | None
    has_clip: bool
    is_alert_linked: bool
    review_updated_ns: int | None


@dataclass(frozen=True, slots=True)
class ReviewQueuePage:
    calls: list[ReviewQueueCall]
    total: int
    next_cursor: DetectionPageCursor | None


def _call(row: Any, *, is_alert_linked: bool) -> ReviewQueueCall:
    return ReviewQueueCall(
        id=row["id"],
        label=row["label"],
        label_category=row["label_category"],
        label_confidence=row["label_confidence"],
        timestamp_ns=row["timestamp_ns"],
        source_node_id=row["source_node_id"],
        has_clip=bool(row["snippet_path"]),
        is_alert_linked=is_alert_linked,
        review_updated_ns=row["review_updated_ns"],
    )


async def _alert_linked_ids(db: Any, detection_ids: Sequence[str]) -> set[str]:
    marks = ", ".join("?" * len(detection_ids))
    rows = await db.execute_fetchall(
        f"SELECT DISTINCT detection_id FROM alerts WHERE detection_id IN ({marks})", tuple(detection_ids)
    )
    return {row["detection_id"] for row in rows}


class ReviewQueueQueriesMixin:
    async def review_queue_page(
        self, scope: ReviewQueueScope, *, limit: int, cursor: DetectionPageCursor | None = None
    ) -> ReviewQueuePage:
        where, parameters = scope.where()
        # The exact total reads every recent call.
        async with self._analytics_snapshot_for_period(scope.start_ns, scope.end_ns) as db:
            page = await read_detection_page(
                db,
                where=where,
                parameters=parameters,
                period_ns=(scope.start_ns, scope.end_ns),
                limit=limit,
                cursor=cursor,
                most_calls_named=self._limits.calls_named_in_a_page_cursor,
            )
            alert_linked_ids = await _alert_linked_ids(db, [row["id"] for row in page.rows])
        calls = [_call(row, is_alert_linked=row["id"] in alert_linked_ids) for row in page.rows]
        return ReviewQueuePage(calls=calls, total=page.total, next_cursor=page.next_cursor)

    async def review_queue_call(
        self, scope: ReviewQueueScope, detection_id: str
    ) -> tuple[ReviewQueueCall, list[str]] | None:
        """One call and the conditions of the scope it does not meet; ``None`` when it is not stored."""
        conditions = scope.conditions()
        met = ", ".join(f"({sql}) AS meets_{name}" for name, (sql, _) in conditions.items())
        parameters = [parameter for _, condition in conditions.values() for parameter in condition]
        async with self._analytics_snapshot() as db:
            rows = list(
                await db.execute_fetchall(
                    f"SELECT *, {IS_ALERT_LINKED_SQL} AS is_alert_linked, {met} FROM detections WHERE id = ?",
                    (*parameters, detection_id),
                )
            )
        if not rows:
            return None
        (row,) = rows
        unmet = [name for name in conditions if not row[f"meets_{name}"]]
        return _call(row, is_alert_linked=bool(row["is_alert_linked"])), unmet
