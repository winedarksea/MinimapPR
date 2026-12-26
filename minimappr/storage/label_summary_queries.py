"""Detection counts per label and per classifier.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_db``).
"""

from __future__ import annotations


class LabelSummaryQueriesMixin:
    async def label_summaries(
        self,
        *,
        now_ns: int,
        window_ns: int,
        min_label_confidence: float | None = None,
        classifier: str | None = None,
    ) -> list[dict]:
        """Return one row per label: count, first_seen, last_seen, distinct-node count.

        Window = `[now_ns - window_ns, now_ns]`. Cheap aggregate query — one pass
        over the timestamp index; no heavy joins. `classifier` restricts to
        detections whose winning classifier member matches (see `detection_matrix`).
        """
        db = self._require_db()
        start_ns = int(now_ns - window_ns)
        clauses = ["timestamp_ns >= ?", "timestamp_ns <= ?"]
        params: list[object] = [start_ns, int(now_ns)]
        if min_label_confidence is not None:
            clauses.append("label_confidence >= ?")
            params.append(float(min_label_confidence))
        if classifier:
            clauses.append("COALESCE(json_extract(feature_summary_json, '$.winner_member'), 'yamnet') = ?")
            params.append(classifier)
        where = " AND ".join(clauses)
        rows = await (
            await db.execute(
                f"""
                SELECT
                    COALESCE(label, 'unknown')         AS label,
                    COUNT(*)                           AS count,
                    MIN(timestamp_ns)                  AS first_seen_ns,
                    MAX(timestamp_ns)                  AS last_seen_ns,
                    COUNT(DISTINCT source_node_id)     AS node_count,
                    COALESCE(label_category, 'unknown') AS category
                FROM detections
                WHERE {where}
                GROUP BY label
                ORDER BY count DESC
                """,
                tuple(params),
            )
        ).fetchall()
        return [dict(row) for row in rows]

    async def list_classifiers(self, *, window_ns: int | None = None, now_ns: int | None = None) -> list[dict]:
        """Distinct classifier members that produced detections, with counts.

        Sourced from `feature_summary_json.winner_member` (falls back to
        "yamnet" for older rows without it, matching `core/assembly.py`).
        Optionally scoped to `[now_ns - window_ns, now_ns]`; unscoped by
        default so the analysis-page filter offers every classifier ever seen.
        """
        db = self._require_db()
        clauses: list[str] = []
        params: list[object] = []
        if window_ns is not None and now_ns is not None:
            clauses.append("timestamp_ns >= ?")
            params.append(int(now_ns - window_ns))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = await (
            await db.execute(
                f"""
                SELECT
                    COALESCE(json_extract(feature_summary_json, '$.winner_member'), 'yamnet') AS classifier,
                    COUNT(*) AS count
                FROM detections
                {where}
                GROUP BY classifier
                ORDER BY count DESC
                """,
                tuple(params),
            )
        ).fetchall()
        return [{"name": row["classifier"], "count": int(row["count"])} for row in rows]
