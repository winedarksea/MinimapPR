"""Totals, time histograms and recent detections of one label.

Mixed into :class:`minimappr.storage.db.Storage` (uses ``_require_analytics_read_db`` and
``_row_to_detection``).
"""

from __future__ import annotations

from zoneinfo import ZoneInfo

from minimappr.core.analytics_time_buckets import NANOSECONDS_PER_SECOND, utc_offset_periods
from minimappr.storage.analytics_detection_filter import AnalyticsDetectionFilter


class LabelDetailQueriesMixin:
    async def label_detail(
        self,
        detection_filter: AnalyticsDetectionFilter,
        *,
        time_zone: ZoneInfo,
        recent_limit: int = 50,
    ) -> dict:
        """Totals, recent rows, and hour, weekday (0 = Sunday) and month histograms on the zone's clock."""
        db = self._require_analytics_read_db()
        where, parameters = detection_filter.where()

        # SQLite knows no time zones, so each stretch of constant UTC offset is
        # shifted by its own offset before `strftime` reads the clock.
        periods = list(utc_offset_periods(detection_filter.start_ns, detection_filter.end_ns, time_zone))
        period_rows = ",".join("(?,?,?)" for _ in periods)
        clock_rows = await (
            await db.execute(
                f"""
                WITH period(period_start_ns, period_end_ns, offset_seconds) AS (VALUES {period_rows}),
                heard AS (
                    SELECT timestamp_ns, timestamp_ns / {NANOSECONDS_PER_SECOND} + offset_seconds AS local_seconds
                    FROM period CROSS JOIN detections
                        ON timestamp_ns >= period_start_ns AND timestamp_ns < period_end_ns
                    WHERE {where}
                )
                SELECT
                    CAST(strftime('%H', local_seconds, 'unixepoch') AS INTEGER) AS local_hour,
                    CAST(strftime('%w', local_seconds, 'unixepoch') AS INTEGER) AS local_weekday,
                    CAST(strftime('%m', local_seconds, 'unixepoch') AS INTEGER) AS local_month,
                    COUNT(*) AS c, MIN(timestamp_ns) AS first_ns, MAX(timestamp_ns) AS last_ns
                FROM heard
                GROUP BY local_hour, local_weekday, local_month
                """,
                (*(value for period in periods for value in period), *parameters),
            )
        ).fetchall()
        hours, weekdays, months = [0] * 24, [0] * 7, [0] * 12
        for row in clock_rows:
            count = int(row["c"])
            hours[row["local_hour"]] += count
            weekdays[row["local_weekday"]] += count
            months[row["local_month"] - 1] += count

        recent = await (
            await db.execute(
                f"SELECT * FROM detections WHERE {where} ORDER BY timestamp_ns DESC LIMIT ?",
                (*parameters, int(recent_limit)),
            )
        ).fetchall()

        return {
            "label": detection_filter.label,
            "total": sum(hours),
            "first_seen_ns": min((row["first_ns"] for row in clock_rows), default=None),
            "last_seen_ns": max((row["last_ns"] for row in clock_rows), default=None),
            "hour_histogram": hours,
            "dow_histogram": weekdays,
            "month_histogram": months,
            "recent": [self._row_to_detection(row).model_dump(mode="json") for row in recent],
        }
