"""Density of located calls by position, for the heatmaps.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_analytics_snapshot_for_period``).
"""

from __future__ import annotations

from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter
from minimappr.storage.detection_location_evidence import (
    DIRECTION_ONLY,
    HEARD_ONLY,
    LOCATED,
    LOCATION_EVIDENCE_SQL,
)

# Located on the site's own axes, but stored without latitude and longitude.
NO_MAP_POSITION = "no_map_position"
# Finer than the smallest bin; removes the noise of `index * bin_deg`.
_BIN_CENTRE_DECIMALS = 9


class HeatmapQueriesMixin:
    async def heatmap_bins(
        self,
        detection_filter: AnalyticsDetectionFilter,
        *,
        bin_deg: float,
        max_bins: int,
    ) -> dict:
        """Located calls per square bin of `bin_deg` degrees, and how many calls have no place on the map.

        `bins` holds the `max_bins` heaviest of `bin_count`; `located_calls`
        counts all of them, and `excluded` the other calls by reason.
        """
        where, parameters = detection_filter.where()
        # Grouped by the evidence too, so one scan gives bins and excluded counts.
        # MATERIALIZED: merged into the outer query, the evidence would be worked
        # out several times per call, and it reads the call's JSON.
        async with self._analytics_snapshot_for_period(detection_filter.start_ns, detection_filter.end_ns) as db:
            rows = await db.execute_fetchall(
                f"""
                WITH heard AS MATERIALIZED (
                    SELECT lat, lon, {LOCATION_EVIDENCE_SQL} AS evidence FROM detections WHERE {where}
                ),
                placed AS (
                    SELECT lat, lon,
                        CASE WHEN evidence = '{LOCATED}' AND (lat IS NULL OR lon IS NULL)
                            THEN '{NO_MAP_POSITION}' ELSE evidence END AS placement
                    FROM heard
                )
                SELECT
                    placement,
                    CASE WHEN placement = '{LOCATED}' THEN CAST(ROUND(lat / ?) AS INTEGER) END AS lat_index,
                    CASE WHEN placement = '{LOCATED}' THEN CAST(ROUND(lon / ?) AS INTEGER) END AS lon_index,
                    COUNT(*) AS calls
                FROM placed
                GROUP BY placement, lat_index, lon_index
                ORDER BY calls DESC, lat_index, lon_index
                """,
                (*parameters, float(bin_deg), float(bin_deg)),
            )
        located = [row for row in rows if row["placement"] == LOCATED]
        excluded = {DIRECTION_ONLY: 0, HEARD_ONLY: 0, NO_MAP_POSITION: 0}
        excluded.update({row["placement"]: int(row["calls"]) for row in rows if row["placement"] != LOCATED})
        return {
            "bins": [
                {
                    "lat": round(row["lat_index"] * bin_deg, _BIN_CENTRE_DECIMALS),
                    "lon": round(row["lon_index"] * bin_deg, _BIN_CENTRE_DECIMALS),
                    "weight": int(row["calls"]),
                }
                for row in located[:max_bins]
            ],
            "bin_count": len(located),
            "located_calls": sum(int(row["calls"]) for row in located),
            "excluded": excluded,
        }
