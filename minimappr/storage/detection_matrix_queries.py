"""Detection counts per label and time bucket, for the daily view.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_analytics_snapshot_for_period``).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import pairwise
from typing import NamedTuple

from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter


class DetectionMatrix(NamedTuple):
    """`counts[label_index][bucket_index]` for the most heard labels; the rest covers all labels."""

    labels: list[str]
    counts: list[list[int]]
    bucket_totals: list[int]
    label_count: int


class DetectionMatrixQueriesMixin:
    async def detection_matrix(
        self,
        detection_filter: AnalyticsDetectionFilter,
        *,
        bucket_edges_ns: Sequence[int],
        max_labels: int,
    ) -> DetectionMatrix:
        """Count the calls of the filter per label and bucket.

        Bucket `i` is `[bucket_edges_ns[i], bucket_edges_ns[i + 1])`; widths may differ.
        """
        buckets = list(pairwise(bucket_edges_ns))
        where, parameters = detection_filter.where()
        bucket_rows = ",".join("(?,?,?)" for _ in buckets)
        bucket_parameters = [
            int(value) for index, (start_ns, end_ns) in enumerate(buckets) for value in (index, start_ns, end_ns)
        ]
        # CROSS JOIN: one range of the time index per bucket.
        async with self._analytics_snapshot_for_period(detection_filter.start_ns, detection_filter.end_ns) as db:
            rows = await db.execute_fetchall(
                f"""
                WITH bucket(bucket_index, bucket_start_ns, bucket_end_ns) AS (VALUES {bucket_rows})
                SELECT bucket_index, {detection_filter.counted_label_sql} AS counted_label, COUNT(*) AS c
                FROM bucket CROSS JOIN detections
                    ON timestamp_ns >= bucket_start_ns AND timestamp_ns < bucket_end_ns
                WHERE {where}
                GROUP BY bucket_index, counted_label
                """,
                (*bucket_parameters, *parameters),
            )

        label_totals: Counter[str] = Counter()
        bucket_totals = [0] * len(buckets)
        row_of_label: defaultdict[str, list[int]] = defaultdict(lambda: [0] * len(buckets))
        for row in rows:
            count = int(row["c"])
            label_totals[row["counted_label"]] += count
            bucket_totals[row["bucket_index"]] += count
            row_of_label[row["counted_label"]][row["bucket_index"]] = count
        # A noisy day has hundreds of labels; the page gets the most heard ones.
        labels = sorted(label_totals, key=lambda label: (-label_totals[label], label))[:max_labels]
        return DetectionMatrix(
            labels=labels,
            counts=[row_of_label[label] for label in labels],
            bucket_totals=bucket_totals,
            label_count=len(label_totals),
        )
