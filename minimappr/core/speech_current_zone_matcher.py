"""The zones as stored right now, for the speech capture policy.

``ZoneMatcher`` keeps its zones for several seconds. A zone edited while an utterance waits must
count when that utterance is judged for the last time, so speech reads them once per attribution
and tests every point and bearing sector of that attribution against the one reading.
"""

from __future__ import annotations

from typing import Any

from minimappr.core.zones import ZoneMatcher
from minimappr.storage.db import Storage


class SpeechZoneReading:
    """One reading of the zone table. Also serves it to its own ``ZoneMatcher``, whose rule for
    points then applies without touching the database again."""

    def __init__(self, zone_rows: list[dict[str, Any]]) -> None:
        self._zone_rows = zone_rows
        self._matcher = ZoneMatcher(storage=self)

    async def list_zones(self) -> list[dict[str, Any]]:
        return self._zone_rows

    async def match_geo_point(self, lat: float, lon: float) -> list[str]:
        return await self._matcher.match_geo_point(lat, lon)

    def zone_polygons_geo(self) -> list[tuple[str, list[list[float]]]]:
        """(zone id, [[lat, lon], ...]) of every zone ``ZoneMatcher`` would match: any with at least
        three vertices, whatever its type or properties (those filter detections, not membership)."""
        polygons = []
        for row in self._zone_rows:
            polygon = row.get("polygon_geo", [])
            if isinstance(polygon, list) and len(polygon) >= 3:
                polygons.append((str(row["id"]), polygon))
        return polygons


class CurrentZoneMatcher:
    def __init__(self, *, storage: Storage) -> None:
        self._storage = storage

    async def read(self) -> SpeechZoneReading:
        """Raises what the storage raises: without zones nothing may be judged."""
        return SpeechZoneReading(await self._storage.list_zones())

    async def match_geo_point(self, lat: float, lon: float) -> list[str]:
        return await (await self.read()).match_geo_point(lat, lon)
