"""Which zones a talker could be in when only its direction is known, or not even that.

A far solve has a direction and no range: its position is a placeholder (usually 50 m out). The
talker may stand anywhere along that direction, so the capture policy tests a horizontal sector
from the node instead of a point. This module places the sector and the zone outlines in one
node-centred plan view in site axes (east, north) and answers "does it touch zone Z" and "is it
entirely inside zones Z1..Zn".

Doubt widens the sector or leaves it unplaced; it never narrows it:

* the half-angle is that of a cone around the bearing. Its plan view widens with
  elevation, and is the full circle once the cone contains the vertical;
* a solve over several arrays projects from their common centroid, and from this node its
  placeholder may lie in quite another direction than the talker: full circle;
* a placeholder within the array's own size carries no direction: full circle;
* a sector that cannot be placed (no node position) must be read as "may be anywhere".

The answers assume the bearing is right within the half-angle, and ignore walls.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from minimappr.core.horizontal_sector_geometry import HorizontalSector

Vector3 = tuple[float, float, float]

# Latitude/longitude is treated as linear around the node (zone edges are straight in it).
# The error grows with range squared and stays below this up to MAX_BEARING_RANGE_M
# (``speech_config.py``) at 70 degrees of latitude; the sector is grown by it.
ZONE_COORDINATE_ERROR_M = 0.005
# A placeholder closer to the ray's start than this (or than the array radius) gives no direction,
# and a ray that starts further than this from the node is not a direction from the node.
MINIMUM_DIRECTION_BASELINE_M = 0.5


@dataclass(frozen=True, slots=True)
class ZoneOutline:
    zone_id: str
    # Metres east and north of the node.
    vertices_m: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class SpeechBearingZoneEvidence:
    """``sector`` is None when it could not be placed; then nothing is known to be clear."""

    sector: HorizontalSector | None
    zone_outlines: tuple[ZoneOutline, ...] = field(default=(), repr=False)
    # False when no track or solve says anything about where the speech came from. The sector is
    # then the full circle; this only tells the two causes of a full circle apart in the reason.
    utterance_has_direction: bool = True

    @property
    def has_direction(self) -> bool:
        """Whether the talker's direction from this node is known, so that a null can be aimed at it."""
        return self.sector is not None and self.sector.half_angle_rad is not None

    def zone_ids_touched(self, zone_ids: Collection[str]) -> tuple[str, ...]:
        sector = self._placed_sector()
        return tuple(
            outline.zone_id
            for outline in self.zone_outlines
            if outline.zone_id in zone_ids and sector.touches_polygon(np.asarray(outline.vertices_m))
        )

    def is_fully_inside(self, zone_ids: Collection[str]) -> bool:
        """Whether the whole sector lies in the union of these zones."""
        return self._placed_sector().is_covered_by_polygons(
            [np.asarray(outline.vertices_m) for outline in self.zone_outlines if outline.zone_id in zone_ids]
        )

    def _placed_sector(self) -> HorizontalSector:
        if self.sector is None:
            raise ValueError("the bearing sector has no position; treat every zone as possible")
        return self.sector


def bearing_sector_around_node(
    *,
    node_position_site_m: Vector3,
    ray_origin_site_m: Vector3,
    ray_point_site_m: Vector3,
    array_radius_m: float,
    range_m: float,
    half_angle_deg: float,
) -> HorizontalSector:
    """Node-centred sector along the ray; the distance of the ray point is ignored."""
    full_circle = HorizontalSector((0.0, 0.0), range_m)
    baseline_m = max(MINIMUM_DIRECTION_BASELINE_M, array_radius_m)
    origin_offset_m = math.dist(ray_origin_site_m, node_position_site_m)
    east, north, up = (point - origin for point, origin in zip(ray_point_site_m, ray_origin_site_m))
    horizontal_m, distance_m = math.hypot(east, north), math.hypot(east, north, up)
    if not (origin_offset_m <= baseline_m < distance_m < math.inf):  # also false for NaN
        return full_circle
    cone_sine, elevation_cosine = math.sin(math.radians(half_angle_deg)), horizontal_m / distance_m
    if cone_sine >= elevation_cosine:
        return full_circle
    along_ray = HorizontalSector((0.0, 0.0), range_m, math.atan2(north, east), math.asin(cone_sine / elevation_cosine))
    return along_ray.grown_by(origin_offset_m)


def zone_outlines_around_node(
    polygons_geo: list[tuple[str, list[list[float]]]], *, node_position_site_m: Vector3, coordinate_frame: Any, range_m: float
) -> tuple[ZoneOutline, ...]:
    """Zone vertices in the node-centred plan view.

    Zone edges are straight in latitude/longitude, so the zones are mapped with the frame's
    linear part at the node: converting vertices one by one would bend long edges.
    Raises ``ValueError`` when the frame has no usable linear part there.
    """
    x, y, z = node_position_site_m

    def lat_lon(east_m: float, north_m: float) -> np.ndarray:
        geo = coordinate_frame.local_to_geo((x + east_m, y + north_m, z))
        return np.asarray([geo.lat, geo.lon], dtype=np.float64)

    node_lat_lon = lat_lon(0.0, 0.0)
    degrees_per_metre = np.stack(
        [lat_lon(range_m, 0.0) - lat_lon(-range_m, 0.0), lat_lon(0.0, range_m) - lat_lon(0.0, -range_m)], axis=1
    ) / (2.0 * range_m)
    try:
        metres_per_degree = np.linalg.inv(degrees_per_metre)
    except np.linalg.LinAlgError as exc:
        raise ValueError("site coordinates do not map to latitude/longitude at the node") from exc
    outlines = []
    for zone_id, polygon in polygons_geo:
        vertices = np.asarray([[float(point[0]), float(point[1])] for point in polygon])
        vertices_m = (vertices - node_lat_lon) @ metres_per_degree.T
        if not np.all(np.isfinite(vertices_m)):
            raise ValueError(f"zone {zone_id!r} has no usable outline around the node")
        outlines.append(ZoneOutline(zone_id, tuple((float(east), float(north)) for east, north in vertices_m)))
    return tuple(outlines)


class NodeZoneSurroundings:
    """The zones around one node, and which of them a talker without a position could be in."""

    def __init__(
        self,
        *,
        polygons_geo: list[tuple[str, list[list[float]]]],
        node_position_site_m: Vector3 | None,
        array_radius_m: float,
        coordinate_frame: Any,
        range_m: float,
        half_angle_deg: float,
    ) -> None:
        self._node_position_site_m = node_position_site_m
        self._array_radius_m = array_radius_m
        self._range_m = range_m
        self._half_angle_deg = half_angle_deg
        self._outlines: tuple[ZoneOutline, ...] | None = None
        if node_position_site_m is not None:
            try:
                self._outlines = zone_outlines_around_node(
                    polygons_geo, node_position_site_m=node_position_site_m, coordinate_frame=coordinate_frame, range_m=range_m
                )
            except ValueError:
                pass  # stays None: unplaced, which blocks

    def evidence_all_around(self) -> SpeechBearingZoneEvidence:
        return self._evidence(HorizontalSector((0.0, 0.0), self._range_m))

    def evidence_along_ray(
        self, *, ray_origin_site_m: Vector3 | None, ray_point_site_m: Vector3
    ) -> SpeechBearingZoneEvidence:
        if ray_origin_site_m is None or self._node_position_site_m is None:
            return self.evidence_all_around()
        return self._evidence(
            bearing_sector_around_node(
                node_position_site_m=self._node_position_site_m,
                ray_origin_site_m=ray_origin_site_m,
                ray_point_site_m=ray_point_site_m,
                array_radius_m=self._array_radius_m,
                range_m=self._range_m,
                half_angle_deg=self._half_angle_deg,
            )
        )

    def _evidence(self, sector: HorizontalSector) -> SpeechBearingZoneEvidence:
        if self._outlines is None:
            return SpeechBearingZoneEvidence(sector=None)
        return SpeechBearingZoneEvidence(sector=sector.grown_by(ZONE_COORDINATE_ERROR_M), zone_outlines=self._outlines)
