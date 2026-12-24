"""Sector/polygon overlap: exact at edges, never erring towards "clear"."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from minimappr.core.horizontal_sector_geometry import HorizontalSector, points_in_polygon

EAST_SECTOR = HorizontalSector((0.0, 0.0), 10.0, axis_azimuth_rad=0.0, half_angle_rad=math.radians(20.0))
FULL_CIRCLE = HorizontalSector((0.0, 0.0), 10.0)


def _box(x_min, x_max, y_min, y_max):
    return np.array([[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]], dtype=np.float64)


@pytest.mark.parametrize(
    ("polygon", "touches"),
    [
        pytest.param(_box(9.999, 20, -5, 5), True, id="reaches_the_arc_tip"),
        pytest.param(_box(10.001, 20, -5, 5), False, id="just_beyond_the_arc_tip"),
        pytest.param(_box(4.0, 4.001, -9, 9), True, id="wall_thinner_than_the_sector"),
        pytest.param(_box(5.0, 5.1, -0.05, 0.05), True, id="zone_entirely_inside_the_sector"),
        pytest.param(_box(-50, 50, -50, 50), True, id="sector_entirely_inside_the_zone"),
        pytest.param(_box(-20, -0.001, -5, 5), False, id="behind_the_apex"),
        pytest.param(_box(-20, 0.0, -5, 5), True, id="contact_at_the_apex"),
        # The straight side at x = 5 is at y = 5 tan 20 = 1.8199.
        pytest.param(_box(0, 5, 1.8198, 4), True, id="corner_just_inside_a_straight_side"),
        pytest.param(_box(0, 5, 1.8200, 4), False, id="corner_just_outside_a_straight_side"),
        # Concave: a notch open to the west holds the whole sector / lets its tip in.
        pytest.param(
            np.array([[-5, 5], [20, 5], [20, -5], [-5, -5], [-5, -4.9], [10.01, -4.9], [10.01, 4.9], [-5, 4.9]], float),
            False,
            id="sector_inside_the_notch_of_a_concave_zone",
        ),
        pytest.param(
            np.array([[-5, 5], [20, 5], [20, -5], [-5, -5], [-5, -4.9], [9.99, -4.9], [9.99, 4.9], [-5, 4.9]], float),
            True,
            id="sector_reaches_the_bottom_of_the_notch",
        ),
    ],
)
def test_touches_polygon(polygon, touches):
    closed_ring = np.concatenate([polygon, polygon[:1]])
    for vertices in (polygon, polygon[::-1], closed_ring):
        assert EAST_SECTOR.touches_polygon(vertices) is touches


def test_zone_edge_exactly_through_the_apex_touches():
    # The zone lies behind the apex; rounding puts the shared point a hair to either side.
    random = np.random.default_rng(7)
    for _ in range(500):
        axis, tilt = random.uniform(-math.pi, math.pi), random.uniform(-0.6, 0.6)
        apex = random.uniform(-50.0, 50.0, 2)
        along = np.array([-math.sin(axis + tilt), math.cos(axis + tilt)])
        behind = -np.array([math.cos(axis), math.sin(axis)])
        one_end, other_end = apex + random.uniform(1, 30) * along, apex - random.uniform(1, 30) * along
        zone = np.array([one_end, other_end, other_end + 5.0 * behind, one_end + 5.0 * behind])
        assert HorizontalSector(tuple(apex), 10.0, axis, math.radians(20.0)).touches_polygon(zone)


def test_arc_sliver_outside_an_inscribed_polygon_is_not_missed():
    # An inscribed 32-gon reaches only 10 cos(pi/32) = 9.952 m half way between its corners.
    middle_rad = math.pi / 32.0
    normal, along = np.array([math.cos(middle_rad), math.sin(middle_rad)]), np.array([-math.sin(middle_rad), math.cos(middle_rad)])
    corners = [(9.96, -1.0), (30.0, -1.0), (30.0, 1.0), (9.96, 1.0)]
    zone = np.stack([distance * normal + offset * along for distance, offset in corners])
    assert FULL_CIRCLE.touches_polygon(zone)
    half_plane = np.stack([d * normal + o * along for d, o in [(9.96, -40.0), (9.96, 40.0), (-40.0, 40.0), (-40.0, -40.0)]])
    assert not FULL_CIRCLE.is_covered_by_polygons([half_plane])


@pytest.mark.parametrize(
    ("polygons", "covered"),
    [
        pytest.param([], False, id="no_allowed_zone"),
        pytest.param([_box(-0.01, 10.01, -5, 5)], True, id="inside_one_zone"),
        pytest.param([_box(-0.01, 9.99, -5, 5)], False, id="tip_sticks_out"),
        pytest.param([_box(0.01, 11, -5, 5)], False, id="apex_sticks_out"),
        pytest.param([_box(-1, 11, -3.41, 5)], False, id="one_arc_corner_sticks_out"),
        pytest.param([_box(-1, 5, -5, 5), _box(5, 11, -5, 5)], True, id="adjacent_zones"),
        pytest.param([_box(-1, 5, -5, 5), _box(5 + 1e-9, 11, -5, 5)], True, id="adjacent_zones_with_rounding"),
        pytest.param([_box(-1, 5, -5, 5), _box(5.001, 11, -5, 5)], False, id="one_millimetre_gap"),
        pytest.param([_box(-1, 6, -5, 5), _box(4, 11, -5, 5)], True, id="overlapping_zones"),
        pytest.param(
            [_box(-1, 5, -5, 5), _box(5, 11, -5, 0.7), _box(5, 11, 0.7, 5)], True, id="t_junction_inside_the_sector"
        ),
        pytest.param([_box(-1, 11, -5, 0.1), _box(-1, 5, 0.1, 5)], False, id="one_quadrant_missing"),
        pytest.param([_box(4, 5, -1, 1)], False, id="zone_entirely_inside_the_sector"),
        # A slot cut from the far side of the zone, narrower than the sector.
        pytest.param(
            [np.array([[-1, -5], [11, -5], [11, -0.01], [6, -0.01], [6, 0.01], [11, 0.01], [11, 5], [-1, 5]], float)],
            False,
            id="slot_in_a_concave_zone",
        ),
    ],
)
def test_is_covered_by_polygons(polygons, covered):
    assert EAST_SECTOR.is_covered_by_polygons(polygons) is covered
    assert EAST_SECTOR.is_covered_by_polygons([polygon[::-1] for polygon in polygons]) is covered


def test_uncovered_strip_beside_the_sector_outline_alone_is_found():
    # Nothing but the sector's own outline bounds these strips on their far side.
    along_side = np.array([math.cos(math.radians(20.0)), math.sin(math.radians(20.0))])
    across = np.array([-along_side[1], along_side[0]])
    beside_straight_side = np.stack(
        [d * along_side + o * across for d, o in [(-20, -0.001), (20, -0.001), (20, -40), (-20, -40)]]
    )
    assert not EAST_SECTOR.is_covered_by_polygons([beside_straight_side])
    assert EAST_SECTOR.is_covered_by_polygons([beside_straight_side + 0.0011 * across])
    ring_gap = 9.999 * np.stack([(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * math.pi, 2000, endpoint=False)])
    assert not EAST_SECTOR.is_covered_by_polygons([ring_gap])
    assert EAST_SECTOR.is_covered_by_polygons([1.0002 * ring_gap])


def test_zone_with_thousands_of_vertices_is_judged_correctly_and_quickly():
    count = 5000
    angle = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    radius = 12.0 + 1.9 * np.where(np.arange(count) % 2, 1.0, -1.0)
    zone = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
    notched = zone.copy()
    notched[1234] *= 0.9  # one spike 0.9 m into the circle
    started_s = time.perf_counter()
    assert FULL_CIRCLE.is_covered_by_polygons([zone])
    assert not FULL_CIRCLE.is_covered_by_polygons([notched])
    assert time.perf_counter() - started_s < 1.0  # ~10 ms; pairing every edge with every other took seconds


def test_hole_enclosed_by_a_ring_of_allowed_zones_is_found():
    ring = [_box(-11, 11, 1, 11), _box(-11, 11, -11, 0.98), _box(-11, 3, -1, 2), _box(3.02, 11, -1, 2)]
    assert not FULL_CIRCLE.is_covered_by_polygons(ring)  # 2 cm x 2 cm hole
    assert FULL_CIRCLE.is_covered_by_polygons([*ring, _box(3, 3.02, 0.98, 1)])


def test_grown_sector_contains_everything_within_the_margin():
    random = np.random.default_rng(4)
    for half_angle_deg in (1.0, 20.0, 60.0, 89.0):
        sector = HorizontalSector((1.0, -2.0), 10.0, 2.0, math.radians(half_angle_deg))
        points = np.asarray(sector.apex_m) + random.uniform(-11, 11, (200_000, 2))
        inside = points[sector._contains(points)]
        angle = random.uniform(0, 2 * math.pi, len(inside))
        moved = inside + 0.05 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
        assert len(inside) > 100 and np.all(sector.grown_by(0.05)._contains(moved))


def _random_star(random):
    count = int(random.integers(3, 12))
    angle = np.sort(random.uniform(0.0, 2.0 * math.pi, count))
    radius = random.choice([0.5, 5.0, 25.0]) * random.uniform(0.2, 1.0, count)
    return random.uniform(-12.0, 12.0, 2) + np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)


def test_random_scenes_never_err_towards_clear():
    """Sampled points decide independently: a shared point means "touches", an uncovered one "not covered"."""
    random = np.random.default_rng(11)
    outcomes = set()
    for _ in range(600):
        half_angle = None if random.random() < 0.2 else math.radians(random.uniform(1.0, 89.0))
        sector = HorizontalSector((0.0, 0.0), 10.0, random.uniform(-4.0, 4.0), half_angle)
        spread = math.pi if half_angle is None else half_angle
        angle = sector.axis_azimuth_rad + random.uniform(-spread, spread, 1500)
        radius = 10.0 * np.sqrt(random.uniform(0.0, 1.0, 1500))
        samples = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1)
        polygons = [_random_star(random) for _ in range(int(random.integers(1, 6)))]
        membership = np.stack([points_in_polygon(samples, polygon) for polygon in polygons])
        touched = [sector.touches_polygon(polygon) for polygon in polygons]
        assert not np.any(membership.any(axis=1) & ~np.asarray(touched))
        covered = sector.is_covered_by_polygons(polygons)
        assert not (covered and not membership.any(axis=0).all())
        outcomes |= {("touched", value) for value in touched} | {("covered", covered)}
    assert len(outcomes) == 4
