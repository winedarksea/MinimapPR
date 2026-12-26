"""Detection counts per label and time bucket, for the daily view.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_db``).
"""

from __future__ import annotations


class DetectionMatrixQueriesMixin:
    async def detection_matrix(
        self,
        *,
        start_ns: int,
        end_ns: int,
        bucket_ns: int,
        min_label_confidence: float | None = None,
        max_labels: int = 64,
        classifier: str | None = None,
    ) -> tuple[list[str], list[list[int]], list[int]]:
        """Aggregate detections into a (label × hour-bucket) count matrix.

        Returns (labels, counts[label_idx][bucket_idx], bucket_totals[bucket_idx]).
        Buckets are [start_ns, end_ns) divided into fixed-width intervals of
        `bucket_ns` — typically 3600 * 1e9 ns (one hour). Labels are selected
        from the top `max_labels` by total count in the window. `classifier`
        restricts to detections whose winning classifier member matches
        (see `feature_summary_json.winner_member`, defaults to "yamnet" —
        mirrors `core/assembly.py`'s fallback for older rows without it).
        """
        db = self._require_db()
        if bucket_ns <= 0 or end_ns <= start_ns:
            return ([], [], [])
        num_buckets = max(1, int((end_ns - start_ns) // bucket_ns))

        clauses = ["timestamp_ns >= ?", "timestamp_ns < ?"]
        params: list[object] = [int(start_ns), int(end_ns)]
        if min_label_confidence is not None:
            clauses.append("label_confidence >= ?")
            params.append(float(min_label_confidence))
        if classifier:
            clauses.append("COALESCE(json_extract(feature_summary_json, '$.winner_member'), 'yamnet') = ?")
            params.append(classifier)
        where = " AND ".join(clauses)

        # Pick top-N labels by count in window — keeps payload small for "noisy" days.
        top_rows = await (
            await db.execute(
                f"""
                SELECT COALESCE(label, 'unknown') AS lbl, COUNT(*) AS c
                FROM detections
                WHERE {where}
                GROUP BY lbl
                ORDER BY c DESC
                LIMIT ?
                """,
                (*params, int(max_labels)),
            )
        ).fetchall()
        if not top_rows:
            return ([], [[0] * num_buckets for _ in ()], [0] * num_buckets)

        labels = [row["lbl"] for row in top_rows]
        label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
        counts = [[0] * num_buckets for _ in labels]
        bucket_totals = [0] * num_buckets

        placeholders = ",".join("?" for _ in labels)
        rows = await (
            await db.execute(
                f"""
                SELECT
                    CAST((timestamp_ns - ?) / ? AS INTEGER) AS bucket,
                    COALESCE(label, 'unknown') AS lbl,
                    COUNT(*) AS c
                FROM detections
                WHERE {where} AND COALESCE(label, 'unknown') IN ({placeholders})
                GROUP BY bucket, lbl
                """,
                (int(start_ns), int(bucket_ns), *params, *labels),
            )
        ).fetchall()
        for row in rows:
            b = int(row["bucket"])
            if b < 0 or b >= num_buckets:
                continue
            idx = label_to_idx.get(row["lbl"])
            if idx is None:
                continue
            c = int(row["c"])
            counts[idx][b] = c
            bucket_totals[b] += c
        return labels, counts, bucket_totals
