"""S5 track attribution: overlap fraction, explicit tiers, fan-out ordering, sources."""

from __future__ import annotations

import pytest

from minimappr.config import Settings
from minimappr.core.source_trajectory import SourceTrajectoryPoint, TrackActivityInterval
from minimappr.core.speech_contracts import AttributionTier
from minimappr.core.speech_track_activity_sources import StoredTrackActivitySource, merged_label_category
from minimappr.core.speech_track_attribution import activity_overlap_fraction, merge_activity_intervals
from minimappr.object_render.types import ActivityInterval
from tests.speech_attribution_test_helpers import (
    NODE_ID,
    NS_PER_SECOND,
    SENSOR_IDS,
    BoxZoneMatcher,
    StubNodeRegistry,
    build_attributor,
    make_track,
)
from tests.speech_pipeline_test_helpers import make_utterance

ZONES = {"zone-node": (-1.0, 1.0, -1.0, 1.0), "zone-east": (2.0, 4.0, -1.0, 1.0), "zone-north": (-1.0, 1.0, 2.0, 4.0)}


def _utterance(**kwargs):
    return make_utterance(node_id=NODE_ID, sensor_ids=SENSOR_IDS, **kwargs)


def test_overlap_fraction_merges_intervals_and_clips_to_span():
    intervals = [ActivityInterval(0, 400), ActivityInterval(300, 600), ActivityInterval(900, 2000)]
    assert merge_activity_intervals(intervals) == (ActivityInterval(0, 600), ActivityInterval(900, 2000))
    assert activity_overlap_fraction(intervals, start_ns=500, end_ns=1500) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        activity_overlap_fraction(intervals, start_ns=5, end_ns=5)


async def test_no_track_yields_single_node_only_attribution_with_node_zones():
    attributor = build_attributor(settings=Settings(), zone_boxes=ZONES)
    result = await attributor.attribute_all(_utterance())
    assert len(result.attributions) == 1
    only = result.attributions[0]
    assert only.tier is AttributionTier.NODE_ONLY and only.track_id is None
    assert only.zone_ids == ("zone-node",)


async def test_positioned_track_gives_track_position_tier_zone_and_bearing():
    attributor = build_attributor(settings=Settings(), tracks=[make_track("trk-east", position_m=(3.0, 0.0, 1.5))], zone_boxes=ZONES)
    attribution = await attributor.attribute(_utterance())
    assert attribution.tier is AttributionTier.TRACK_POSITION
    assert attribution.track_id == "trk-east"
    assert attribution.zone_ids == ("zone-east",)
    assert attribution.position_m == (3.0, 0.0, 1.5)
    assert attribution.bearing_azimuth_deg == pytest.approx(0.0, abs=1e-6)  # due east = node +X (yaw 0)
    assert attribution.bearing_elevation_deg == pytest.approx(0.0, abs=1e-6)
    assert attribution.overlap_fraction == pytest.approx(1.0)


async def test_node_yaw_rotates_the_stored_bearing():
    registry = StubNodeRegistry(yaw_deg=90.0)
    attributor = build_attributor(settings=Settings(), tracks=[make_track("trk-east")], registry=registry)
    attribution = await attributor.attribute(_utterance())
    assert attribution.bearing_azimuth_deg == pytest.approx(-90.0, abs=1e-6)


async def test_bearing_only_track_gives_node_bearing_tier_with_node_zones():
    track = make_track("trk-bearing", position_m=(0.0, 3.0, 1.5), capability_tier="classification_only")
    attributor = build_attributor(settings=Settings(), tracks=[track], zone_boxes=ZONES)
    attribution = await attributor.attribute(_utterance())
    assert attribution.tier is AttributionTier.NODE_BEARING
    assert attribution.track_id == "trk-bearing"
    assert attribution.zone_ids == ("zone-node",)  # bearing gives no range -> node zone
    assert attribution.bearing_azimuth_deg == pytest.approx(90.0, abs=1e-6)


async def test_track_without_usable_geometry_is_node_only_but_keeps_track_id():
    track = make_track("trk-blind", capability_tier="classification_only")
    registry = StubNodeRegistry()
    registry.spec = registry.spec.__class__(id="other-node", orientation=registry.spec.orientation)  # node spec missing -> no geometry
    attributor = build_attributor(settings=Settings(), tracks=[track], registry=registry)
    attribution = await attributor.attribute(_utterance())
    assert attribution.tier is AttributionTier.NODE_ONLY and attribution.track_id == "trk-blind"
    assert attributor.stats()["node_geometry_unavailable"] == 1


async def test_overlap_below_min_fraction_is_not_attributed():
    # Utterance 10.0-11.0 s; track active 10.8-(10.9 + 1 s span) covers 20% < 0.5.
    late = make_track("trk-late", first_seen_ns=int(10.8 * NS_PER_SECOND), last_seen_ns=int(10.9 * NS_PER_SECOND))
    attributor = build_attributor(settings=Settings(), tracks=[late])
    attribution = await attributor.attribute(_utterance())
    assert attribution.tier is AttributionTier.NODE_ONLY and attribution.track_id is None
    lenient = build_attributor(settings=Settings(speech_attribution_min_overlap_fraction=0.1), tracks=[late])
    assert (await lenient.attribute(_utterance())).track_id == "trk-late"


async def test_track_from_another_node_is_ignored():
    elsewhere = make_track("trk-elsewhere", contributor_node_ids=("node-b",))
    attributor = build_attributor(settings=Settings(), tracks=[elsewhere])
    assert (await attributor.attribute(_utterance())).track_id is None


async def test_two_overlapping_tracks_fan_out_strongest_first_with_distinct_zones():
    full = make_track("trk-north", position_m=(0.0, 3.0, 1.5))
    partial = make_track("trk-east", first_seen_ns=int(10.3 * NS_PER_SECOND))
    attributor = build_attributor(settings=Settings(), tracks=[partial, full], zone_boxes=ZONES)
    result = await attributor.attribute_all(_utterance())
    assert [item.track_id for item in result.attributions] == ["trk-north", "trk-east"]
    assert [item.zone_ids for item in result.attributions] == [("zone-north",), ("zone-east",)]
    assert result.attributions[1].overlap_fraction == pytest.approx(0.7)
    assert set(result.activity_intervals_by_track_id) == {"trk-north", "trk-east"}


class _StubTrajectoryQuery:
    def __init__(self, intervals, points):
        self.intervals, self.points = intervals, points

    async def activity_intervals(self, *, start_ns, end_ns, track_ids=None):
        return [item for item in self.intervals if item.start_ns < end_ns and start_ns < item.end_ns]

    async def trajectory_points(self, *, start_ns, end_ns, track_ids=None):
        return [item for item in self.points if start_ns <= item.time_ns < end_ns and item.track_id in (track_ids or [])]


def _point(track_id, time_s, xyz, tier="full_3d", range_projection_mode=None, reporting_node_id=NODE_ID):
    return SourceTrajectoryPoint(
        track_id, int(time_s * NS_PER_SECOND), *xyz, None, None, None, reporting_node_id, (), None, None, tier, range_projection_mode
    )


async def test_stored_source_uses_nearest_point_and_beats_live_position():
    query = _StubTrajectoryQuery(
        intervals=[
            TrackActivityInterval("i1", "trk-1", 9 * NS_PER_SECOND, 12 * NS_PER_SECOND, "speech", "human", NODE_ID),
            TrackActivityInterval("i2", "trk-other-node", 9 * NS_PER_SECOND, 12 * NS_PER_SECOND, "speech", "human", "node-b"),
        ],
        points=[_point("trk-1", 9.0, (0.0, 3.0, 1.5)), _point("trk-1", 10.4, (3.0, 0.0, 1.5))],
    )
    # Live position (north) is "now"; the stored point at 10.4 s (east) matches the utterance.
    live = make_track("trk-1", position_m=(0.0, 3.0, 1.5))
    attributor = build_attributor(
        settings=Settings(), tracks=[live], zone_boxes=ZONES, extra_sources=(StoredTrackActivitySource(trajectory_query=query),)
    )
    result = await attributor.attribute_all(_utterance())
    assert [item.track_id for item in result.attributions] == ["trk-1"]
    assert result.attributions[0].zone_ids == ("zone-east",)
    assert attributor.stats()["candidates_from_stored_track_activity_intervals"] == 1


class _EmptyTrajectoryStorage:
    async def list_zones(self):
        return [{"id": zone_id, "polygon_geo": polygon} for zone_id, polygon in BoxZoneMatcher(dict(ZONES)).zone_polygons_geo()]

    async def query_track_activity_intervals(self, *, start_ns, end_ns, track_ids=None, limit=None):
        return []

    async def query_source_trajectory_points(self, *, start_ns, end_ns, track_ids=None, limit=None):
        return []


async def test_host_wiring_builds_stored_then_live_sources():
    from types import SimpleNamespace

    from minimappr.core.speech_track_attribution import build_track_overlap_speech_attributor
    from minimappr.core.recent_solve_memory import RecentSolveMemory
    from tests.speech_attribution_test_helpers import IdentityCoordinateFrame, StubTrackManager, remember_track_solve

    recent_solves = RecentSolveMemory()
    remember_track_solve(recent_solves, make_track("trk-east"))
    host = SimpleNamespace(
        storage=_EmptyTrajectoryStorage(),
        tracker=StubTrackManager([make_track("trk-east")]),
        registry=StubNodeRegistry(),
        coordinate_frame=IdentityCoordinateFrame(),
        settings=Settings(),
        _position_observations=lambda: SimpleNamespace(recent_solves=recent_solves),
    )
    attributor = build_track_overlap_speech_attributor(host)
    attribution = await attributor.attribute(_utterance())
    assert (attribution.tier, attribution.track_id, attribution.zone_ids) == (
        AttributionTier.TRACK_POSITION,
        "trk-east",
        ("zone-east",),
    )
    assert attribution.bearing_zone_evidence is None  # the host's recent solves say it was measured


async def test_stored_unobservable_range_point_is_a_bearing_not_a_zone_position():
    # A bearing-projected solve sits at a prior range: zones must not come from it,
    # and the live "full_3d" position must not override the stored verdict.
    query = _StubTrajectoryQuery(
        intervals=[TrackActivityInterval("i1", "trk-1", 9 * NS_PER_SECOND, 12 * NS_PER_SECOND, "speech", "human", NODE_ID)],
        points=[_point("trk-1", 10.4, (3.0, 0.0, 1.5), range_projection_mode="range_bearing_projected")],
    )
    live = make_track("trk-1", position_m=(0.0, 3.0, 1.5))
    attributor = build_attributor(
        settings=Settings(), tracks=[live], zone_boxes=ZONES, extra_sources=(StoredTrackActivitySource(trajectory_query=query),)
    )
    (attribution,) = (await attributor.attribute_all(_utterance())).attributions
    assert attribution.tier is AttributionTier.NODE_BEARING
    assert attribution.zone_ids == ("zone-node",)  # node position, per C3
    assert attribution.bearing_azimuth_deg == pytest.approx(0.0, abs=1e-6)  # towards the stored ray point (east)


async def test_another_nodes_bearing_ray_point_is_not_used_for_this_nodes_bearing():
    query = _StubTrajectoryQuery(
        intervals=[TrackActivityInterval("i1", "trk-1", 9 * NS_PER_SECOND, 12 * NS_PER_SECOND, "speech", "human", None)],
        points=[_point("trk-1", 10.4, (3.0, 0.0, 1.5), range_projection_mode="range_bearing_projected", reporting_node_id="node-b")],
    )
    attributor = build_attributor(settings=Settings(), zone_boxes=ZONES, extra_sources=(StoredTrackActivitySource(trajectory_query=query),))
    (attribution,) = (await attributor.attribute_all(_utterance())).attributions
    assert (attribution.tier, attribution.track_id, attribution.bearing_azimuth_deg) == (AttributionTier.NODE_ONLY, "trk-1", None)
    # It is a far talker all the same: it may be anywhere around this node.
    assert attribution.bearing_zone_evidence.sector.half_angle_rad is None


async def test_non_speech_category_track_is_an_interferer_not_a_row():
    piano = make_track("trk-piano", position_m=(0.0, 3.0, 1.5), label="piano", label_category="music")
    talker = make_track("trk-talker", first_seen_ns=int(10.3 * NS_PER_SECOND))
    attributor = build_attributor(settings=Settings(), tracks=[piano, talker], zone_boxes=ZONES)
    result = await attributor.attribute_all(_utterance())
    assert [item.track_id for item in result.attributions] == ["trk-talker"]
    assert [item.track_id for item in result.non_speech_interferer_attributions] == ["trk-piano"]
    assert result.non_speech_interferer_attributions[0].bearing_azimuth_deg is not None  # steerable null
    assert "trk-piano" in result.activity_intervals_by_track_id
    assert attributor.stats()["tracks_excluded_label_category_music"] == 1


async def test_only_non_speech_track_overlapping_gives_node_only_row_with_the_interferer():
    piano = make_track("trk-piano", label="piano", label_category="music")
    result = await build_attributor(settings=Settings(), tracks=[piano], zone_boxes=ZONES).attribute_all(_utterance())
    assert [(item.tier, item.track_id) for item in result.attributions] == [(AttributionTier.NODE_ONLY, None)]
    assert [item.track_id for item in result.non_speech_interferer_attributions] == ["trk-piano"]


async def test_unknown_category_track_still_gets_speech():
    track = make_track("trk-unclassified", label="unknown", label_category="unknown")
    attribution = await build_attributor(settings=Settings(), tracks=[track], zone_boxes=ZONES).attribute(_utterance())
    assert attribution.track_id == "trk-unclassified"


async def test_stored_interval_categories_reach_the_candidate():
    query = _StubTrajectoryQuery(
        intervals=[
            TrackActivityInterval("i1", "trk-1", 9 * NS_PER_SECOND, 10 * NS_PER_SECOND, None, "unknown", NODE_ID),
            TrackActivityInterval("i2", "trk-1", 10 * NS_PER_SECOND, 12 * NS_PER_SECOND, "dog", "wildlife", NODE_ID),
        ],
        points=[],
    )
    (candidate,) = await StoredTrackActivitySource(trajectory_query=query).candidates(
        node_id=NODE_ID, start_ns=9 * NS_PER_SECOND, end_ns=12 * NS_PER_SECOND
    )
    assert candidate.label_category == "wildlife"
    assert merged_label_category([None, "unknown"]) == "unknown"
    assert merged_label_category([None, ""]) is None
