"""``node_only`` speech attribution: the zone test runs on the reporting node's
position (mean of its sensor positions, site ENU).

This is the explicit tier used until S5's track attributor lands, and the tier
S5 falls back to when no track overlaps the utterance. A node with no known
sensor positions yields ``position_m=None`` and no zones (the capture policy's
unzoned action then decides).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from minimappr.core.speech_contracts import AttributionTier, SpeechUtterance, TrackAttribution


class NodeOnlySpeechTrackAttributor:
    def __init__(self, *, registry: Any, coordinate_frame_getter: Callable[[], Any], zone_matcher: Any) -> None:
        # Getter, not a value: FusionNode rebinds its coordinate frame on site-origin changes.
        self._registry = registry
        self._coordinate_frame_getter = coordinate_frame_getter
        self._zone_matcher = zone_matcher

    async def attribute(self, utterance: SpeechUtterance, *, zone_matcher: Any | None = None) -> TrackAttribution:
        """``zone_matcher``: zones the caller has already read, instead of this attributor's own."""
        sensors = await self._registry.sensors_for_node(utterance.node_id)
        if not sensors:
            return TrackAttribution(tier=AttributionTier.NODE_ONLY, track_id=None, zone_ids=(), position_m=None)
        node_position_m = np.mean([np.asarray(sensor.position_m, dtype=np.float64) for sensor in sensors], axis=0)
        position_m = (float(node_position_m[0]), float(node_position_m[1]), float(node_position_m[2]))
        node_geo = self._coordinate_frame_getter().local_to_geo(position_m)
        zone_ids = await (zone_matcher or self._zone_matcher).match_geo_point(lat=node_geo.lat, lon=node_geo.lon)
        return TrackAttribution(
            tier=AttributionTier.NODE_ONLY, track_id=None, zone_ids=tuple(zone_ids), position_m=position_m
        )
