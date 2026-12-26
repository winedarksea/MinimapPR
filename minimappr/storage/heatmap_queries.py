"""Detection density by rounded position, for the heatmap.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_db``).
"""

from __future__ import annotations

import math

from minimappr.storage.analytics_detection_filter import CLASSIFIER_SQL


def _round_digits(bin_deg: float) -> int:
    """Decimal places for SQLite ROUND() given a bin resolution in degrees.

    e.g. 0.0001° → 4, 0.01° → 2, 1° → 0. Clamped to [0, 6].
    """
    if bin_deg <= 0:
        return 4
    return max(0, min(6, int(round(-math.log10(bin_deg)))))


class HeatmapQueriesMixin:
    async def heatmap_bins(
        self,
        *,
        now_ns: int,
        window_ns: int,
        bin_deg: float = 0.0001,
        labels: list[str] | None = None,
        min_label_confidence: float | None = None,
        max_bins: int = 5000,
        classifier: str | None = None,
    ) -> list[dict]:
        """Pre-binned lat/lon/weight triplets for the geo heatmap view.

        `bin_deg` = rounding resolution in degrees (0.0001 ≈ 11 m at the equator).
        Hard `max_bins` cap on the payload — we fall back to larger bins if needed.
        `classifier` restricts to detections whose winning classifier member
        matches (see `detection_matrix`).
        """
        db = self._require_db()
        start_ns = int(now_ns - window_ns)
        clauses = [
            "timestamp_ns >= ?",
            "timestamp_ns <= ?",
            "lat IS NOT NULL",
            "lon IS NOT NULL",
        ]
        params: list[object] = [start_ns, int(now_ns)]
        if min_label_confidence is not None:
            clauses.append("label_confidence >= ?")
            params.append(float(min_label_confidence))
        if labels:
            placeholders = ",".join("?" for _ in labels)
            clauses.append(f"label IN ({placeholders})")
            params.extend(labels)
        if classifier:
            clauses.append(f"{CLASSIFIER_SQL} = ?")
            params.append(classifier)
        where = " AND ".join(clauses)

        # Single grouped query; SQLite handles ROUND efficiently.
        rows = await (
            await db.execute(
                f"""
                SELECT
                    ROUND(lat, ?) AS lat,
                    ROUND(lon, ?) AS lon,
                    COUNT(*) AS weight
                FROM detections
                WHERE {where}
                GROUP BY lat, lon
                ORDER BY weight DESC
                LIMIT ?
                """,
                (_round_digits(bin_deg), _round_digits(bin_deg), *params, int(max_bins)),
            )
        ).fetchall()
        return [{"lat": float(row["lat"]), "lon": float(row["lon"]), "weight": int(row["weight"])} for row in rows]
