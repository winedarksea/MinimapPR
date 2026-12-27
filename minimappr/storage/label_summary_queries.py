"""Detection counts per label and per classifier.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_analytics_snapshot`` and
``_analytics_snapshot_for_period``).
"""

from __future__ import annotations

from collections import Counter

from minimappr.storage.analytics_detection_filter import CLASSIFIER_SQL, AnalyticsDetectionFilter


class LabelSummaryQueriesMixin:
    async def label_summaries(self, detection_filter: AnalyticsDetectionFilter) -> list[dict]:
        """One row per label, most heard first: count, first and last heard, number of nodes, category.

        A label stored with several categories gets the one most of its calls have.
        """
        where, parameters = detection_filter.where()
        # Named, because SQLite cannot see how short the period is: with planner
        # statistics it may walk the whole history in label order to spare a sort.
        async with self._analytics_snapshot_for_period(detection_filter.start_ns, detection_filter.end_ns) as db:
            rows = await db.execute_fetchall(
                f"""
                SELECT
                    {detection_filter.counted_label_sql} AS counted_label,
                    {detection_filter.counted_category_sql} AS counted_category,
                    source_node_id,
                    COUNT(*) AS c, MIN(timestamp_ns) AS first_ns, MAX(timestamp_ns) AS last_ns
                FROM detections INDEXED BY idx_detections_ts
                WHERE {where}
                GROUP BY counted_label, counted_category, source_node_id
                """,
                parameters,
            )
        rows_of_label: dict[str, list] = {}
        for row in rows:
            rows_of_label.setdefault(row["counted_label"], []).append(row)
        summaries = [_label_summary(label, label_rows) for label, label_rows in rows_of_label.items()]
        return sorted(summaries, key=lambda summary: (-summary["count"], summary["label"]))

    async def list_classifiers(self) -> list[dict]:
        """Every classifier that ever produced a stored detection, with counts, for the page's filter."""
        async with self._analytics_snapshot(reads_many_calls=True) as db:
            rows = await db.execute_fetchall(
                f"""
                SELECT {CLASSIFIER_SQL} AS classifier, COUNT(*) AS count
                FROM detections
                GROUP BY classifier
                ORDER BY count DESC, classifier
                """
            )
        return [{"name": row["classifier"], "count": int(row["count"])} for row in rows]


def _label_summary(label: str, rows: list) -> dict:
    calls_by_category: Counter[str] = Counter()
    for row in rows:
        calls_by_category[row["counted_category"]] += int(row["c"])
    return {
        "label": label,
        "count": calls_by_category.total(),
        "first_seen_ns": min(row["first_ns"] for row in rows),
        "last_seen_ns": max(row["last_ns"] for row in rows),
        "node_count": len({row["source_node_id"] for row in rows} - {None}),
        "category": min(calls_by_category, key=lambda category: (-calls_by_category[category], category)),
    }
