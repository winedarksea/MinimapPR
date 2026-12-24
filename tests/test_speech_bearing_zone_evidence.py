"""Bearing sector around a node: site frame, elevation, latitude/longitude, and one array's
far solve through the attributor and the capture policy (real zones, rotated node)."""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.recent_solve_memory import RecentSolveMemory
from minimappr.core.speech_bearing_zone_evidence import (
    ZONE_COORDINATE_ERROR_M,
    NodeZoneSurroundings,
    bearing_sector_around_node,
    zone_outlines_around_node,
)
from minimappr.core.speech_capture_policy import ZoneListSpeechCapturePolicy
from minimappr.core.speech_config import MAX_BEARING_RANGE_M
from minimappr.core.speech_contracts import AttributionTier, CapturePolicyAction
from minimappr.core.speech_current_zone_matcher import SpeechZoneReading
from minimappr.core.speech_track_attribution import SOLVES_PER_EVENT_LOOP_TURN, build_track_overlap_speech_attributor
from minimappr.core.zones import ZoneMatcher
from minimappr.models import GeoPoint
from minimappr.storage.db import Storage
from tests.speech_attribution_test_helpers import (
    NODE_ID,
    SENSOR_IDS,
    IdentityCoordinateFrame,
    StubNodeRegistry,
    StubTrackManager,
    build_attributor,
    make_solve,
    make_track,
)
from tests.speech_pipeline_test_helpers import make_utterance

NODE_M = (400.0, -300.0, 1.5)


def _sector(ray_point, *, node=(0.0, 0.0, 1.5), ray_origin=None, array_radius_m=0.0, half_angle_deg=20.0):
    return bearing_sector_around_node(
        node_position_site_m=node, ray_origin_site_m=ray_origin or node, ray_point_site_m=ray_point,
        array_radius_m=array_radius_m, range_m=10.0, half_angle_deg=half_angle_deg,
    )


def test_ray_that_starts_away_from_the_node_gives_the_full_circle():
    # Two arrays 60 m apart: from this node the placeholder is not in the talker's direction.
    assert _sector((30.0, 50.0, 1.5), ray_origin=(30.0, 0.0, 1.5)).half_angle_rad is None
    assert _sector((0.6, 50.0, 1.5), ray_origin=(0.6, 0.0, 1.5)).half_angle_rad is None


def test_ray_that_starts_beside_the_node_widens_the_sector_by_the_offset():
    sector = _sector((0.4, 50.0, 1.5), ray_origin=(0.4, 0.0, 1.5))
    assert math.degrees(sector.half_angle_rad) == pytest.approx(20.0)
    # The 20 degree cone from the ray's own start reaches x = 0.4 + y tan 20 at distance y.
    edge = np.array([[0.4 + y * math.tan(math.radians(19.999)), y] for y in (0.0, 1.0, 9.0)])
    assert np.all(sector._contains(edge))


@pytest.mark.parametrize("distance_m", [1.0, 50.0, 900.0])
def test_only_the_direction_of_the_ray_point_is_used(distance_m):
    sector = _sector((0.0, distance_m, 1.5))
    assert sector.radius_m == 10.0
    assert sector.axis_azimuth_rad == pytest.approx(math.pi / 2.0)
    assert math.degrees(sector.half_angle_rad) == pytest.approx(20.0)


def test_steep_bearings_widen_to_the_full_circle():
    def half_angle_deg(elevation_deg):
        elevation = math.radians(elevation_deg)
        sector = _sector((50.0 * math.cos(elevation), 0.0, 1.5 + 50.0 * math.sin(elevation)))
        return None if sector.half_angle_rad is None else math.degrees(sector.half_angle_rad)

    assert half_angle_deg(60.0) == pytest.approx(math.degrees(math.asin(math.sin(math.radians(20.0)) / 0.5)))
    assert half_angle_deg(-69.0) > 70.0
    for steep in (70.001, 85.0, 90.0, -90.0):  # the 20 degree cone contains the vertical
        assert half_angle_deg(steep) is None


@pytest.mark.parametrize(
    "ray_point",
    [
        pytest.param((0.0, 0.0, 1.5), id="at_the_node"),
        pytest.param((1e-12, 0.0, 1.5), id="rounding_away_from_the_node"),
        pytest.param((0.3, 0.0, 1.5), id="within_a_small_node"),
        pytest.param((math.nan, 1.0, 1.5), id="not_a_number"),
    ],
)
def test_ray_point_without_a_direction_gives_the_full_circle(ray_point):
    assert _sector(ray_point).half_angle_rad is None


def test_ray_point_inside_a_wide_array_gives_the_full_circle():
    assert _sector((3.0, 0.0, 1.5), array_radius_m=4.0).half_angle_rad is None
    assert _sector((5.0, 0.0, 1.5), array_radius_m=4.0).half_angle_rad is not None


@pytest.mark.parametrize("mode", ["flat", "geodetic"])
@pytest.mark.parametrize("latitude_deg", [0.0, 47.0, -70.0])
def test_zone_outline_error_stays_below_the_stated_bound(mode, latitude_deg):
    frame = LocalCoordinateFrame(origin=GeoPoint(lat=latitude_deg, lon=12.0, alt_m=100.0), mode=mode)
    offsets = [
        (MAX_BEARING_RANGE_M * math.cos(angle), MAX_BEARING_RANGE_M * math.sin(angle))
        for angle in (step * math.pi / 8.0 for step in range(16))
    ]
    geo = [frame.local_to_geo((NODE_M[0] + east, NODE_M[1] + north, NODE_M[2])) for east, north in offsets]
    (outline,) = zone_outlines_around_node(
        [("z", [[point.lat, point.lon] for point in geo])],
        node_position_site_m=NODE_M, coordinate_frame=frame, range_m=MAX_BEARING_RANGE_M,
    )
    worst_m = max(math.dist(vertex, offset) for vertex, offset in zip(outline.vertices_m, offsets))
    assert worst_m < ZONE_COORDINATE_ERROR_M


def test_unknown_node_position_or_unusable_frame_leaves_the_sector_unplaced():
    polygons = [("z", [[0, 0], [0, 1], [1, 1]])]
    common = dict(polygons_geo=polygons, array_radius_m=0.0, range_m=10.0, half_angle_deg=20.0)
    unknown = NodeZoneSurroundings(node_position_site_m=None, coordinate_frame=IdentityCoordinateFrame(), **common)
    collapsed = SimpleNamespace(local_to_geo=lambda position: SimpleNamespace(lat=90.0, lon=float(position[0])))
    unusable = NodeZoneSurroundings(node_position_site_m=(0.0, 0.0, 0.0), coordinate_frame=collapsed, **common)
    for surroundings in (unknown, unusable):
        along_ray = surroundings.evidence_along_ray(ray_origin_site_m=(0.0, 0.0, 0.0), ray_point_site_m=(5.0, 0.0, 0.0))
        assert along_ray.sector is None and surroundings.evidence_all_around().sector is None
        assert not along_ray.has_direction


def test_sector_is_grown_by_the_zone_coordinate_error():
    def zone_at(near_m):
        return [("z", [[near_m, -5.0], [20.0, -5.0], [20.0, 5.0], [near_m, 5.0]])]

    for near_m, touched in ((10.0 + 0.9 * ZONE_COORDINATE_ERROR_M, ("z",)), (10.0 + 1.1 * ZONE_COORDINATE_ERROR_M, ())):
        surroundings = NodeZoneSurroundings(
            polygons_geo=zone_at(near_m), node_position_site_m=(0.0, 0.0, 0.0), array_radius_m=0.0,
            coordinate_frame=IdentityCoordinateFrame(), range_m=10.0, half_angle_deg=20.0,
        )
        along_ray = surroundings.evidence_along_ray(ray_origin_site_m=(0.0, 0.0, 0.0), ray_point_site_m=(50.0, 0.0, 0.0))
        assert surroundings.evidence_all_around().zone_ids_touched({"z"}) == touched
        # The sector's tip moves out with its straight sides too, by up to 1 / sin(20 degrees) as much.
        if touched:
            assert along_ray.zone_ids_touched({"z"}) == touched


# -- production path ---------------------------------------------------------------


@pytest.fixture
async def storage(tmp_path):
    store = Storage(tmp_path / "bearing_zones.db")
    await store.initialize()
    yield store
    await store.close()


async def _add_zone(storage, frame, zone_id, east, north, *, zone_type="interest_zone"):
    """A box east/north of the node, in metres."""
    corners = [(east[0], north[0]), (east[1], north[0]), (east[1], north[1]), (east[0], north[1])]
    geo = [frame.local_to_geo((NODE_M[0] + x, NODE_M[1] + y, 0.0)) for x, y in corners]
    await storage.upsert_zone(
        zone_id=zone_id, name=zone_id, zone_type=zone_type, polygon_geo=[[point.lat, point.lon] for point in geo],
        properties={}, created_ns=1,
    )


async def _decide(storage, frame, *, towards, yaw_deg, registry=None, **settings_overrides):
    """Attribute an utterance heard with one far solve towards ``towards`` and judge that direction."""
    settings = Settings(**settings_overrides)
    scale = 50.0 / math.hypot(*towards)
    memory = RecentSolveMemory()
    memory.remember(
        make_solve("far", [node + scale * axis for node, axis in zip(NODE_M, towards)], ray_origin_m=NODE_M)
    )
    host = SimpleNamespace(
        storage=storage, tracker=StubTrackManager(), zone_matcher=ZoneMatcher(storage=storage),
        registry=registry or StubNodeRegistry(node_position_m=NODE_M, yaw_deg=yaw_deg), coordinate_frame=frame, settings=settings,
        _position_observations=lambda: SimpleNamespace(recent_solves=memory),
    )
    result = await build_track_overlap_speech_attributor(host).attribute_all(
        make_utterance(node_id=NODE_ID, sensor_ids=SENSOR_IDS)
    )
    (direction,) = result.untracked_direction_attributions
    return direction, ZoneListSpeechCapturePolicy(settings.speech_config().capture_policy).decide_direction(direction)


@pytest.fixture(params=["flat", "geodetic"])
def frame(request):
    return LocalCoordinateFrame(origin=GeoPoint(lat=47.3, lon=-122.2, alt_m=30.0), mode=request.param)


@pytest.mark.parametrize("yaw_deg", [0.0, 90.0, 180.0])
async def test_bearing_points_the_right_way_on_a_rotated_node(storage, frame, yaw_deg):
    await _add_zone(storage, frame, "restroom", east=(-1, 1), north=(5, 8))
    deny = {"yaw_deg": yaw_deg, "speech_capture_deny_zone_ids": "restroom"}
    attribution, towards = await _decide(storage, frame, towards=(0, 1, 0), **deny)
    assert attribution.tier is AttributionTier.NODE_BEARING
    assert towards.action is CapturePolicyAction.SKIP_BEARING_TOUCHES_DENY_ZONE
    assert towards.matched_zone_ids == ("restroom",)
    for away in ((0, -1, 0), (1, 0, 0), (-1, 0, 0)):
        assert (await _decide(storage, frame, towards=away, **deny))[1].capture


async def test_range_and_half_angle_settings_reach_the_sector(storage, frame):
    await _add_zone(storage, frame, "far", east=(-1, 1), north=(10.02, 12))
    await _add_zone(storage, frame, "aside", east=(4, 5), north=(6, 7))  # nearest corner 29.7 degrees off north
    north = {"towards": (0, 1, 0), "yaw_deg": 30.0, "speech_capture_deny_zone_ids": "far,aside"}
    assert (await _decide(storage, frame, **north))[1].capture
    for wider in ({"speech_capture_bearing_range_m": 10.1}, {"speech_capture_bearing_half_angle_deg": 30.0}):
        _, decision = await _decide(storage, frame, **north, **wider)
        assert decision.action is CapturePolicyAction.SKIP_BEARING_TOUCHES_DENY_ZONE


async def test_overhead_talker_is_blocked_by_a_deny_zone_on_any_side(storage, frame):
    await _add_zone(storage, frame, "restroom", east=(-1, 1), north=(-8, -5))
    _, decision = await _decide(
        storage, frame, towards=(0.0, 0.05, 1.0), yaw_deg=0.0, speech_capture_deny_zone_ids="restroom"
    )
    assert decision.action is CapturePolicyAction.SKIP_BEARING_TOUCHES_DENY_ZONE


async def test_node_inside_a_deny_zone_blocks_every_direction(storage, frame):
    await _add_zone(storage, frame, "restroom", east=(-1, 1), north=(-1, 1))
    for towards in ((0, 1, 0), (1, -1, 0)):
        _, decision = await _decide(storage, frame, towards=towards, yaw_deg=0.0, speech_capture_deny_zone_ids="restroom")
        assert decision.action is CapturePolicyAction.SKIP_BEARING_TOUCHES_DENY_ZONE


async def test_zone_edited_since_the_last_judgement_counts_at_once(storage, frame):
    # The app's own ZoneMatcher may keep the old zones for five more seconds.
    host = SimpleNamespace(
        storage=storage, tracker=StubTrackManager(), zone_matcher=ZoneMatcher(storage=storage),
        registry=StubNodeRegistry(node_position_m=NODE_M), coordinate_frame=frame, settings=Settings(),
        _position_observations=lambda: None,
    )
    attributor = build_track_overlap_speech_attributor(host)
    utterance = make_utterance(node_id=NODE_ID, sensor_ids=SENSOR_IDS)
    assert (await attributor.attribute(utterance)).zone_ids == ()
    await _add_zone(storage, frame, "restroom", east=(-1, 1), north=(-1, 1))
    assert (await attributor.attribute(utterance)).zone_ids == ("restroom",)


@pytest.mark.parametrize(
    ("rules", "judged"),
    [
        ({"speech_capture_deny_zone_ids": "restroom"}, 300),
        ({"speech_capture_unzoned_action": "skip"}, 300),
        ({}, 0),
        ({"speech_capture_allow_zone_ids": "restroom"}, 0),  # not used by the deny-list policy
    ],
)
async def test_one_attribution_reads_the_zones_once_and_only_judges_solves_that_matter(storage, frame, monkeypatch, rules, judged):
    await _add_zone(storage, frame, "restroom", east=(-1, 1), north=(2, 4))
    memory = RecentSolveMemory()
    for index in range(300):
        memory.remember(make_solve(f"s{index}", (NODE_M[0], NODE_M[1] + 3.0, 1.5), range_mode="range_refined", ray_origin_m=NODE_M))
    host = SimpleNamespace(
        storage=storage, tracker=StubTrackManager([make_track("trk", position_m=NODE_M)]),
        registry=StubNodeRegistry(node_position_m=NODE_M), coordinate_frame=frame, settings=Settings(**rules),
        _position_observations=lambda: SimpleNamespace(recent_solves=memory),
    )
    reads = []
    list_zones = storage.list_zones

    async def _counted_list_zones():
        reads.append(1)
        return await list_zones()

    monkeypatch.setattr(storage, "list_zones", _counted_list_zones)
    attributor = build_track_overlap_speech_attributor(host)
    for expected_reads in (1, 2):
        result = await attributor.attribute_all(make_utterance(node_id=NODE_ID, sensor_ids=SENSOR_IDS))
        assert len(reads) == expected_reads
        assert [item.zone_ids for item in result.untracked_direction_attributions] == [("restroom",)] * judged


async def test_many_solves_do_not_hold_up_the_event_loop(storage, frame, monkeypatch):
    memory = RecentSolveMemory()
    for index in range(120):
        memory.remember(make_solve(f"s{index}", (NODE_M[0], NODE_M[1] + 3.0, 1.5), range_mode="range_refined", ray_origin_m=NODE_M))
    host = SimpleNamespace(
        storage=storage, tracker=StubTrackManager(), registry=StubNodeRegistry(node_position_m=NODE_M), coordinate_frame=frame,
        settings=Settings(speech_capture_deny_zone_ids="restroom"), _position_observations=lambda: SimpleNamespace(recent_solves=memory),
    )
    matches_since_other_tasks_ran = [0]
    match_geo_point = SpeechZoneReading.match_geo_point

    async def _counted_match(self, lat, lon):
        matches_since_other_tasks_ran[-1] += 1
        return await match_geo_point(self, lat, lon)

    async def _other_task():
        while True:
            matches_since_other_tasks_ran.append(0)
            await asyncio.sleep(0)

    monkeypatch.setattr(SpeechZoneReading, "match_geo_point", _counted_match)
    other_task = asyncio.create_task(_other_task())
    await build_track_overlap_speech_attributor(host).attribute_all(make_utterance(node_id=NODE_ID, sensor_ids=SENSOR_IDS))
    other_task.cancel()
    assert sum(matches_since_other_tasks_ran) == 121  # the node and every solve
    assert max(matches_since_other_tasks_ran) <= SOLVES_PER_EVENT_LOOP_TURN + 1


async def test_allow_list_needs_the_whole_sector_inside_the_union_of_allow_zones(storage, frame):
    allow = {"yaw_deg": 45.0, "speech_capture_policy": "allow_listed_zones_only", "speech_capture_allow_zone_ids": "near,far"}
    await _add_zone(storage, frame, "near", east=(-6, 6), north=(-1, 5))
    _, only_near = await _decide(storage, frame, towards=(0, 1, 0), **allow)
    assert only_near.action is CapturePolicyAction.SKIP_BEARING_NOT_INSIDE_ALLOW_ZONES
    # Overlapping by a centimetre: separately drawn zones rarely share an edge exactly.
    await _add_zone(storage, frame, "far", east=(-6, 6), north=(4.99, 11))
    _, both = await _decide(storage, frame, towards=(0, 1, 0), **allow)
    assert both.capture
    _, sideways = await _decide(storage, frame, towards=(1, 0, 0), **allow)
    assert sideways.action is CapturePolicyAction.SKIP_BEARING_NOT_INSIDE_ALLOW_ZONES
    _, denied_inside = await _decide(storage, frame, towards=(0, 1, 0), **allow, speech_capture_deny_zone_ids="far")
    assert denied_inside.action is CapturePolicyAction.SKIP_BEARING_TOUCHES_DENY_ZONE


async def test_zone_type_makes_no_difference_as_in_the_node_test(storage, frame):
    await _add_zone(storage, frame, "restroom", east=(-1, 1), north=(5, 8), zone_type="exclusion_zone")
    _, decision = await _decide(storage, frame, towards=(0, 1, 0), yaw_deg=0.0, speech_capture_deny_zone_ids="restroom")
    assert decision.action is CapturePolicyAction.SKIP_BEARING_TOUCHES_DENY_ZONE


async def test_unknown_orientation_still_uses_the_site_direction(storage, frame):
    await _add_zone(storage, frame, "restroom", east=(-1, 1), north=(5, 8))
    registry = StubNodeRegistry(node_position_m=NODE_M)
    registry.spec = SimpleNamespace(id="another-node", orientation=None)  # no spec for this node
    deny = {"yaw_deg": 0.0, "registry": registry, "speech_capture_deny_zone_ids": "restroom"}
    attribution, towards = await _decide(storage, frame, towards=(0, 1, 0), **deny)
    assert attribution.tier is AttributionTier.NODE_ONLY and attribution.track_id == "direction:far"
    assert towards.action is CapturePolicyAction.SKIP_BEARING_TOUCHES_DENY_ZONE
    assert (await _decide(storage, frame, towards=(0, -1, 0), **deny))[1].capture


async def test_unknown_node_position_blocks_only_when_zones_restrict_capture(storage, frame):
    registry = StubNodeRegistry(node_position_m=NODE_M)
    registry.descriptors = []
    unplaced = {"towards": (0, 1, 0), "yaw_deg": 0.0, "registry": registry}
    _, denied = await _decide(storage, frame, **unplaced, speech_capture_deny_zone_ids="restroom")
    assert denied.action is CapturePolicyAction.SKIP_BEARING_UNPLACED
    # Without zone lists; the unzoned action is only there because solves are not collected without any zone rule.
    assert (await _decide(storage, frame, **unplaced, speech_capture_unzoned_action="skip"))[1].capture


@pytest.mark.parametrize(("category", "has_evidence"), [("human", True), ("speech", True), ("unknown", True), (None, True), ("wildlife", False)])
async def test_only_possible_talkers_carry_bearing_evidence(category, has_evidence):
    track = make_track("trk", position_m=(0.0, 50.0, 1.5), capability_tier="classification_only", label_category=category or "")
    result = await build_attributor(settings=Settings(), tracks=[track]).attribute_all(
        make_utterance(node_id=NODE_ID, sensor_ids=SENSOR_IDS)
    )
    (attribution,) = result.non_speech_interferer_attributions if category == "wildlife" else result.attributions
    assert attribution.track_id == "trk"
    assert (attribution.bearing_zone_evidence is not None) is has_evidence


@pytest.mark.parametrize("deny_zone_ids", ["", "restroom"])
async def test_positioned_speech_carries_no_bearing_evidence_and_directionless_speech_only_with_zone_rules(deny_zone_ids):
    utterance, settings = make_utterance(node_id=NODE_ID, sensor_ids=SENSOR_IDS), Settings(speech_capture_deny_zone_ids=deny_zone_ids)
    positioned = await build_attributor(settings=settings, tracks=[make_track("trk")]).attribute(utterance)
    no_track = await build_attributor(settings=settings).attribute(utterance)
    assert positioned.tier is AttributionTier.TRACK_POSITION and positioned.bearing_zone_evidence is None
    assert no_track.track_id is None and (no_track.bearing_zone_evidence is not None) is bool(deny_zone_ids)


async def test_directionless_speech_at_a_node_of_unknown_position_is_judged_as_before():
    registry = StubNodeRegistry()
    registry.descriptors = []
    settings = Settings(speech_capture_deny_zone_ids="restroom")
    attribution = await build_attributor(settings=settings, registry=registry).attribute(
        make_utterance(node_id=NODE_ID, sensor_ids=SENSOR_IDS)
    )
    assert attribution.position_m is None and attribution.bearing_zone_evidence is None
