"""Totals, time histograms and recent detections of one label.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_db`` and
``_row_to_detection``).
"""

from __future__ import annotations


class LabelDetailQueriesMixin:
    async def label_detail(
        self,
        label: str,
        *,
        now_ns: int,
        window_ns: int,
        recent_limit: int = 50,
        min_label_confidence: float | None = None,
    ) -> dict:
        """Per-label: hour-of-day histogram, day-of-week histogram, recent detections.

        Returned ints cover labels matching SQL `COALESCE(label, 'unknown') = ?`,
        so callers can pass `"unknown"` to query the bucket for detections without
        a label.
        """
        db = self._require_db()
        start_ns = int(now_ns - window_ns)
        clauses = ["timestamp_ns >= ?", "timestamp_ns <= ?", "COALESCE(label, 'unknown') = ?"]
        params: list[object] = [start_ns, int(now_ns), label]
        if min_label_confidence is not None:
            clauses.append("label_confidence >= ?")
            params.append(float(min_label_confidence))
        where = " AND ".join(clauses)

        # strftime on unix-seconds (converted from ns). SQLite handles this natively.
        hour_rows = await (
            await db.execute(
                f"""
                SELECT
                    CAST(strftime('%H', timestamp_ns / 1000000000, 'unixepoch') AS INTEGER) AS h,
                    COUNT(*) AS c
                FROM detections
                WHERE {where}
                GROUP BY h
                """,
                tuple(params),
            )
        ).fetchall()
        hours = [0] * 24
        for row in hour_rows:
            h = int(row["h"] or 0)
            if 0 <= h < 24:
                hours[h] = int(row["c"])

        dow_rows = await (
            await db.execute(
                f"""
                SELECT
                    CAST(strftime('%w', timestamp_ns / 1000000000, 'unixepoch') AS INTEGER) AS d,
                    COUNT(*) AS c
                FROM detections
                WHERE {where}
                GROUP BY d
                """,
                tuple(params),
            )
        ).fetchall()
        dow = [0] * 7
        for row in dow_rows:
            d = int(row["d"] or 0)
            if 0 <= d < 7:
                dow[d] = int(row["c"])

        month_rows = await (
            await db.execute(
                f"""
                SELECT
                    CAST(strftime('%m', timestamp_ns / 1000000000, 'unixepoch') AS INTEGER) AS m,
                    COUNT(*) AS c
                FROM detections
                WHERE {where}
                GROUP BY m
                """,
                tuple(params),
            )
        ).fetchall()
        months = [0] * 12
        for row in month_rows:
            m = int(row["m"] or 0)
            if 1 <= m <= 12:
                months[m - 1] = int(row["c"])

        recent = await (
            await db.execute(
                f"SELECT * FROM detections WHERE {where} ORDER BY timestamp_ns DESC LIMIT ?",
                tuple([*params, int(recent_limit)]),
            )
        ).fetchall()
        recent_out = [self._row_to_detection(row).model_dump(mode="json") for row in recent]

        total_row = await (
            await db.execute(
                f"SELECT COUNT(*) AS c, MIN(timestamp_ns) AS first_ns, MAX(timestamp_ns) AS last_ns FROM detections WHERE {where}",
                tuple(params),
            )
        ).fetchone()
        total = int(total_row["c"]) if total_row else 0
        first_ns = total_row["first_ns"] if total_row else None
        last_ns = total_row["last_ns"] if total_row else None

        return {
            "label": label,
            "total": total,
            "first_seen_ns": first_ns,
            "last_seen_ns": last_ns,
            "hour_histogram": hours,
            "dow_histogram": dow,
            "month_histogram": months,
            "recent": recent_out,
        }
