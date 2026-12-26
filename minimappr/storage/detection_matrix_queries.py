"""Detection counts per label and time bucket, for the daily view.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_db``).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

from minimappr.storage.analytics_detection_filter import COUNTED_LABEL_SQL, AnalyticsDetectionFilter


class DetectionMatrixQueriesMixin:
    async def detection_matrix(
        self,
        *,
        bucket_edges_ns: Sequence[int],
        min_label_confidence: float | None = None,
        max_labels: int = 64,
        classifier: str | None = None,
    ) -> tuple[list[str], list[list[int]], list[int]]:
        """Count detections per label and bucket.

        Returns (labels, counts[label_idx][bucket_idx], bucket_totals[bucket_idx]).
        Bucket `i` is `[bucket_edges_ns[i], bucket_edges_ns[i + 1])`; widths may
        differ. Labels are the top `max_labels` by total count.
        """
        db = self._require_db()
        buckets = list(pairwise(bucket_edges_ns))
        where, parameters = AnalyticsDetectionFilter(
            start_ns=bucket_edges_ns[0],
            end_ns=bucket_edges_ns[-1],
            min_label_confidence=min_label_confidence,
            classifier=classifier,
        ).where()

        # Pick top-N labels by count in window — keeps payload small for "noisy" days.
        top_rows = await (
            await db.execute(
                f"""
                SELECT {COUNTED_LABEL_SQL} AS counted_label, COUNT(*) AS c
                FROM detections
                WHERE {where}
                GROUP BY counted_label
                ORDER BY c DESC
                LIMIT ?
                """,
                (*parameters, int(max_labels)),
            )
        ).fetchall()
        labels = [row["counted_label"] for row in top_rows]
        counts = [[0] * len(buckets) for _ in labels]
        bucket_totals = [0] * len(buckets)
        if not labels:
            return labels, counts, bucket_totals

        label_to_idx = {label: index for index, label in enumerate(labels)}
        bucket_rows = ",".join("(?,?,?)" for _ in buckets)
        bucket_parameters = [
            int(value) for index, (start_ns, end_ns) in enumerate(buckets) for value in (index, start_ns, end_ns)
        ]
        # CROSS JOIN: one range of the time index per bucket.
        rows = await (
            await db.execute(
                f"""
                WITH bucket(bucket_index, bucket_start_ns, bucket_end_ns) AS (VALUES {bucket_rows})
                SELECT bucket_index, {COUNTED_LABEL_SQL} AS counted_label, COUNT(*) AS c
                FROM bucket CROSS JOIN detections
                    ON timestamp_ns >= bucket_start_ns AND timestamp_ns < bucket_end_ns
                WHERE {where}
                GROUP BY bucket_index, counted_label
                """,
                (*bucket_parameters, *parameters),
            )
        ).fetchall()
        for row in rows:
            label_index = label_to_idx.get(row["counted_label"])
            if label_index is None:
                continue  # Not among the top labels.
            counts[label_index][row["bucket_index"]] = int(row["c"])
            bucket_totals[row["bucket_index"]] += int(row["c"])
        return labels, counts, bucket_totals
