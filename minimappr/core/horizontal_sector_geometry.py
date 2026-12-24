"""Exact overlap tests between a horizontal circular sector and polygons (metres, plan view).

Used by a privacy control (``speech_bearing_zone_evidence.py``), so no test may err
towards "clear": the arc is handled as a circle (an inscribed polygon would miss the
sliver outside its chords), contact counts as touching, and callers grow the sector by
their coordinate error before asking.

Polygons use the even-odd rule, like ``core/zones.py``, and may be concave, have either
winding, and repeat the first vertex at the end.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Points = NDArray[np.float64]  # (N, 2) x, y

# Coverage is probed this far to each side of every boundary, so a gap between two allowed
# polygons narrower than this (rounding along a shared edge, not a place to stand) is ignored.
COVERAGE_PROBE_OFFSET_M = 1e-4
# Boundary pieces shorter than this are rounding residue of coincident split points.
MINIMUM_BOUNDARY_PIECE_M = 1e-9
# Contact at a single point (an edge through the apex) is decided by rounding; this close is contact.
CONTACT_TOLERANCE_M = 1e-9
# Point/edge and edge/edge pairs are worked through in blocks of this many, to bound memory.
PAIR_BLOCK_SIZE = 1 << 18


def _cross(ax, ay, bx, by):
    return ax * by - ay * bx


def _pairs_in_ranges(first: NDArray[np.int64], stop: NDArray[np.int64]) -> Iterator[tuple[NDArray, NDArray]]:
    """Every (row, k) with ``first[row] <= k < stop[row]``, in blocks."""
    ends = np.cumsum(np.maximum(stop - first, 0))
    total = int(ends[-1]) if len(ends) else 0
    for block_start in range(0, total, PAIR_BLOCK_SIZE):
        flat = np.arange(block_start, min(block_start + PAIR_BLOCK_SIZE, total))
        row = np.searchsorted(ends, flat, side="right")
        yield row, stop[row] - (ends[row] - flat)


def points_in_polygon(points: Points, vertices: Points) -> NDArray[np.bool_]:
    """Even-odd membership of each point."""
    ends = np.roll(vertices, 1, axis=0)
    by_y = np.argsort(points[:, 1], kind="stable")
    sorted_y = points[by_y, 1]
    # An edge can only be crossed by the points within its height.
    lowest, highest = np.minimum(vertices[:, 1], ends[:, 1]), np.maximum(vertices[:, 1], ends[:, 1])
    first, stop = np.searchsorted(sorted_y, lowest, side="left"), np.searchsorted(sorted_y, highest, side="left")
    crossings = np.zeros(len(points), dtype=np.int64)
    for edge, rank in _pairs_in_ranges(first, stop):
        point = by_y[rank]
        (x, y), (xi, yi), (xj, yj) = points[point].T, vertices[edge].T, ends[edge].T
        right_of_point = x < xi + (y - yi) * (xj - xi) / (yj - yi)
        crossings += np.bincount(point[right_of_point], minlength=len(points))
    return crossings % 2 == 1


@dataclass(frozen=True, slots=True)
class HorizontalSector:
    """All points within ``radius_m`` of the apex and ``half_angle_rad`` of the axis
    (azimuth counter-clockwise from +x). ``half_angle_rad=None`` is the full circle;
    otherwise it is below 90 degrees, which keeps the sector convex."""

    apex_m: tuple[float, float]
    radius_m: float
    axis_azimuth_rad: float = 0.0
    half_angle_rad: float | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.radius_m) and self.radius_m > 0.0):
            raise ValueError("sector radius must be finite and > 0")
        if not all(math.isfinite(value) for value in (*self.apex_m, self.axis_azimuth_rad)):
            raise ValueError("sector apex and axis must be finite")
        if self.half_angle_rad is not None and not 0.0 < self.half_angle_rad < math.pi / 2.0:
            raise ValueError("sector half angle must be in (0, pi/2), or None for the full circle")

    def grown_by(self, margin_m: float) -> "HorizontalSector":
        """A sector containing every point within ``margin_m`` of this one: moving the apex
        back moves both straight sides out by the margin."""
        if self.half_angle_rad is None:
            return HorizontalSector(self.apex_m, self.radius_m + margin_m)
        setback_m = margin_m / math.sin(self.half_angle_rad)
        apex = (
            self.apex_m[0] - setback_m * math.cos(self.axis_azimuth_rad),
            self.apex_m[1] - setback_m * math.sin(self.axis_azimuth_rad),
        )
        return HorizontalSector(apex, self.radius_m + margin_m + setback_m, self.axis_azimuth_rad, self.half_angle_rad)

    def touches_polygon(self, vertices: Points) -> bool:
        """Whether the closed sector and the closed polygon share a point."""
        reaching = self.grown_by(CONTACT_TOLERANCE_M)
        _, _, reaches = reaching._clip_segments(vertices, np.roll(vertices, -1, axis=0))
        if bool(np.any(reaches)):
            return True
        # No edge reaches the sector: it lies entirely inside or entirely outside.
        return bool(points_in_polygon(np.asarray([reaching.apex_m]), vertices)[0])

    def is_covered_by_polygons(self, polygons: Sequence[Points]) -> bool:
        """Whether the sector lies inside the union of ``polygons``.

        Coverage only changes across a polygon edge, and the sector is in one piece, so an
        uncovered region either is the whole sector or lies beside an edge inside it. Hence both
        sides of every edge piece between two crossings are probed, or any point if there is none.
        """
        if not polygons:
            return False
        starts = np.concatenate(polygons)
        ends = np.concatenate([np.roll(vertices, -1, axis=0) for vertices in polygons])
        enter, leave, reaches = self._clip_segments(starts, ends)
        starts, ends, enter, leave = starts[reaches], ends[reaches], enter[reaches, None], leave[reaches, None]
        probes = _probes_beside_edges(starts + enter * (ends - starts), starts + leave * (ends - starts))
        points = probes[self._contains(probes)]
        if not len(points):
            axis = np.asarray([math.cos(self.axis_azimuth_rad), math.sin(self.axis_azimuth_rad)])
            points = (np.asarray(self.apex_m) + 0.5 * self.radius_m * axis)[None, :]
        covered = np.zeros(len(points), dtype=bool)
        for vertices in polygons:
            covered[~covered] = points_in_polygon(points[~covered], vertices)
        return bool(np.all(covered))

    # -- sector outline --------------------------------------------------------------

    def _side_directions(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """Unit vectors of the clockwise and counter-clockwise straight sides."""
        if self.half_angle_rad is None:
            return None
        low, high = self.axis_azimuth_rad - self.half_angle_rad, self.axis_azimuth_rad + self.half_angle_rad
        return (math.cos(low), math.sin(low)), (math.cos(high), math.sin(high))

    def _side_clearances(self, relative: Points) -> list[NDArray[np.float64]]:
        """Signed distance inside each straight side's line, for apex-relative points."""
        sides = self._side_directions()
        if sides is None:
            return []
        (low_x, low_y), (high_x, high_y) = sides
        x, y = relative[:, 0], relative[:, 1]
        return [_cross(low_x, low_y, x, y), _cross(x, y, high_x, high_y)]

    def _contains(self, points: Points) -> NDArray[np.bool_]:
        relative = points - np.asarray(self.apex_m)
        inside = np.hypot(relative[:, 0], relative[:, 1]) <= self.radius_m
        for clearance in self._side_clearances(relative):
            inside &= clearance >= 0.0
        return inside

    def _clip_segments(self, starts: Points, ends: Points) -> tuple[Points, Points, NDArray[np.bool_]]:
        """Per segment, the parameter interval [enter, leave] inside the sector, and whether
        there is one. The sector is convex, so it is a single interval."""
        apex = np.asarray(self.apex_m)
        a, b = starts - apex, ends - apex
        direction = b - a
        length = np.hypot(direction[:, 0], direction[:, 1])
        enter, leave = np.zeros(len(a)), np.ones(len(a))
        is_point = length == 0.0
        safe_length = np.where(is_point, 1.0, length)
        # Distance to the line first, half chord second: the textbook quadratic cancels
        # badly for the long edges of a far-away vertex.
        line_distance = np.where(
            is_point, np.hypot(a[:, 0], a[:, 1]),
            np.abs(_cross(a[:, 0], a[:, 1], direction[:, 0], direction[:, 1])) / safe_length,
        )
        reaches = line_distance <= self.radius_m
        half_chord = np.sqrt(np.maximum(self.radius_m**2 - line_distance**2, 0.0)) / safe_length
        nearest = -(a[:, 0] * direction[:, 0] + a[:, 1] * direction[:, 1]) / safe_length**2
        enter = np.where(is_point, enter, np.maximum(enter, nearest - half_chord))
        leave = np.where(is_point, leave, np.minimum(leave, nearest + half_chord))
        for at_start, at_end in zip(self._side_clearances(a), self._side_clearances(b)):
            reaches &= (at_start >= 0.0) | (at_end >= 0.0)
            change = at_start - at_end
            crossing = at_start / np.where(change == 0.0, 1.0, change)
            enter = np.where((at_start < 0.0) & (at_end >= 0.0), np.maximum(enter, crossing), enter)
            leave = np.where((at_start >= 0.0) & (at_end < 0.0), np.minimum(leave, crossing), leave)
        return enter, leave, reaches & (enter <= leave)


def _probes_beside_edges(starts: Points, ends: Points) -> Points:
    """Points just left and right of the middle of each piece the segments cut each other into."""
    lengths = np.hypot(*(ends - starts).T)
    keep = lengths > MINIMUM_BOUNDARY_PIECE_M
    order = np.flatnonzero(keep)[np.argsort(np.minimum(starts[keep, 0], ends[keep, 0]), kind="stable")]
    starts, ends, lengths = starts[order], ends[order], lengths[order]
    units = (ends - starts) / lengths[:, None]
    normals = np.stack([-units[:, 1], units[:, 0]], axis=1)
    everyone = np.arange(len(starts))
    # (segment, distance along it) of every cut; each segment is at least cut at its own ends.
    cut_segments, cut_distances = [everyone, everyone], [np.zeros(len(starts)), lengths]
    leftmost, rightmost = np.minimum(starts[:, 0], ends[:, 0]), np.maximum(starts[:, 0], ends[:, 0])
    # Sorted by left end, so a segment can only meet later ones that start before it ends. Only the
    # earlier of the two is cut there. That is enough: of the segments around a region, the first is
    # cut at both its corners with the others, so the middle of that piece lies beside the region.
    stop = np.searchsorted(leftmost, rightmost + COVERAGE_PROBE_OFFSET_M, side="right")
    for cut, by in _pairs_in_ranges(everyone + 1, stop):
        to_start, to_end = starts[by] - starts[cut], ends[by] - starts[cut]
        side_of_start, side_of_end = np.sum(to_start * normals[cut], axis=1), np.sum(to_end * normals[cut], axis=1)
        along_start, along_end = np.sum(to_start * units[cut], axis=1), np.sum(to_end * units[cut], axis=1)
        crosses = side_of_start * side_of_end < 0.0
        share = side_of_start[crosses] / (side_of_start[crosses] - side_of_end[crosses])
        # Ends resting on this segment (T-junctions, shared edges) cut it too; rounding
        # may leave them a hair short of crossing.
        start_rests = np.abs(side_of_start) <= COVERAGE_PROBE_OFFSET_M
        end_rests = np.abs(side_of_end) <= COVERAGE_PROBE_OFFSET_M
        cut_segments += [cut[crosses], cut[start_rests], cut[end_rests]]
        cut_distances += [
            along_start[crosses] + share * (along_end[crosses] - along_start[crosses]),
            along_start[start_rests],
            along_end[end_rests],
        ]
    segments, distances = np.concatenate(cut_segments), np.concatenate(cut_distances)
    on_segment = (distances >= 0.0) & (distances <= lengths[segments])
    segments, distances = segments[on_segment], distances[on_segment]
    by_position = np.lexsort((distances, segments))
    segments, distances = segments[by_position], distances[by_position]
    is_piece = (segments[1:] == segments[:-1]) & (np.diff(distances) > MINIMUM_BOUNDARY_PIECE_M)
    owner, middle = segments[1:][is_piece], (0.5 * (distances[1:] + distances[:-1]))[is_piece]
    on_piece = starts[owner] + middle[:, None] * units[owner]
    offset = COVERAGE_PROBE_OFFSET_M * normals[owner]
    return np.concatenate([on_piece + offset, on_piece - offset])
