"""The calls behind an Analysis count, page by page.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_analytics_snapshot``,
``_analytics_snapshot_for_period``, ``_row_to_detection`` and ``enrich_detections_with_contributor_summaries``).
"""

from __future__ import annotations

from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter
from minimappr.storage.detection_paging import DetectionPageCursor, read_detection_page


class AnalyticsDetectionListQueriesMixin:
    async def analytics_detection_page(
        self,
        detection_filter: AnalyticsDetectionFilter,
        *,
        limit: int,
        cursor: DetectionPageCursor | None = None,
    ) -> tuple[list[dict], int, DetectionPageCursor | None]:
        """Returns (detections as in ``list_detections``, total over all pages, cursor of the next page)."""
        where, parameters = detection_filter.where()
        # The total of a list of every label reads the whole period; one label has an index.
        snapshot = (
            self._analytics_snapshot_for_period(detection_filter.start_ns, detection_filter.end_ns)
            if detection_filter.label is None
            else self._analytics_snapshot()
        )
        async with snapshot as db:
            page = await read_detection_page(
                db,
                where=where,
                parameters=parameters,
                period_ns=(detection_filter.start_ns, detection_filter.end_ns),
                limit=limit,
                cursor=cursor,
                most_calls_named=self._limits.calls_named_in_a_page_cursor,
            )
        detections = [self._row_to_detection(row).model_dump(mode="json") for row in page.rows]
        await self.enrich_detections_with_contributor_summaries(detections)
        return detections, page.total, page.next_cursor
