"""Cross-span linking of offline detections into source tracks, and activity following."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.offline_multi_source_localization import OfflineNodeLocalizationResult, OfflineSourceDetection
from minimappr.core.offline_source_activity import (
    BandSnrTimeline,
    SourceActivityFollowConfig,
    follow_activity_from_onset,
    merge_activity_intervals,
)
from minimappr.core.offline_source_track_linking import (
    DETECTION_ABSORBED_DUPLICATE,
    DETECTION_ASSOCIATED,
    DETECTION_BIRTHED_TRACK,
    REJECTION_INSUFFICIENT_DETECTIONS,
    REJECTION_INSUFFICIENT_ONSETS,
    TRACK_END_LINK_GAP_EXCEEDED,
    OfflineSourceTrackLinkingConfig,
    link_offline_source_tracks,
)
from minimappr.core.offline_source_track_stitching import TrackFragmentStitchingConfig
from minimappr.models import NodeOrientation
from minimappr.object_render.listener_frame_trajectories import (
    NodePose,
    cartesian_from_polar,
    node_local_bearings_from_site_bearings,
    source_trajectory_from_node_local_bearings,
)
from minimappr.object_render.types import ActivityInterval, TrajectoryOrigin

T0_NS = 1_764_000_000_000_000_000
SECOND_NS = 1_000_000_000
HOP_NS = 10_000_000
BAND_EDGES_HZ = np.geomspace(500.0, 12000.0, 33)
BEARING_OFFSET_NS = 30_000_000


def _timeline(duration_s: float = 20.0, regions=()) -> BandSnrTimeline:
    """``regions``: (start_s, end_s, first_band, last_band, snr_db) rectangles on a silent timeline."""
    hops = int(duration_s * SECOND_NS / HOP_NS)
    snr = np.zeros((hops, BAND_EDGES_HZ.size - 1), dtype=np.uint8)
    for start_s, end_s, first_band, last_band, level in regions:
        snr[int(start_s * 100) : int(end_s * 100), first_band : last_band + 1] = level
    return BandSnrTimeline(T0_NS, float(HOP_NS), 4.0 * HOP_NS, BAND_EDGES_HZ, snr)


def _detection(span: int, onset_s: float | tuple[float, ...], azimuth: float, elevation: float = 0.0, *,
               weight: float = 1.0, band=(2000.0, 4000.0), ordinal: int = 0) -> OfflineSourceDetection:
    onsets = (onset_s,) if isinstance(onset_s, float) else onset_s
    onset_ns = tuple(T0_NS + int(round(value * SECOND_NS)) for value in onsets)
    direction = cartesian_from_polar(azimuth, elevation, 1.0)
    return OfflineSourceDetection(
        detection_id=f"tetra-a:span{span}:det{ordinal}", node_id="tetra-a", span_index=span,
        onset_times_ns=onset_ns, bearing_times_ns=tuple(value + BEARING_OFFSET_NS for value in onset_ns),
        direction_node_local=tuple(float(value) for value in direction), azimuth_deg=azimuth, elevation_deg=elevation,
        band_min_hz=band[0], band_max_hz=band[1], weight=weight, confidence=0.9, onset_band_snr_db=30.0,
        cluster_status="accepted", cluster_status_reasons=(),
    )


def _result(detections, timeline: BandSnrTimeline | None = None) -> OfflineNodeLocalizationResult:
    return OfflineNodeLocalizationResult(
        node_id="tetra-a", sample_rate_hz=48_000, detections=tuple(detections), span_reports=(),
        band_snr_timeline=timeline or _timeline(), audio_duration_seconds=20.0, processing_seconds=1.0,
        processing_cpu_seconds=1.0, onset_clustering_config=Settings().onset_srp_clustering_config(),
    )


def test_two_birds_link_across_spans_with_hungarian_assignment():
    detections = []
    for span in range(6):
        # Listed in swapped order every other span: assignment must not depend on list order.
        pair = [_detection(span, span * 1.25 + 0.2, 31.0 + 0.5 * (span % 2), ordinal=0),
                _detection(span, span * 1.25 + 0.4, -60.0 - 0.5 * (span % 2), ordinal=1)]
        detections += pair[::-1] if span % 2 else pair
    linked = link_offline_source_tracks(_result(detections))
    assert len(linked.confirmed_tracks) == 2 and not linked.rejected_tracks
    for track in linked.confirmed_tracks:
        azimuths = {round(bearing.azimuth_deg) for bearing in track.bearings}
        assert azimuths <= {31, 32} or azimuths <= {-60, -61}
        assert len(track.bearings) == 6
    outcomes = list(linked.detection_outcomes.values())
    assert outcomes.count(DETECTION_BIRTHED_TRACK) == 2 and outcomes.count(DETECTION_ASSOCIATED) == 10


def test_duplicate_cluster_of_a_fed_track_is_absorbed():
    detections = [
        _detection(0, 0.5, 40.0), _detection(1, 1.6, 40.5),
        _detection(1, 1.9, 43.0, weight=0.3, ordinal=1),
    ]
    linked = link_offline_source_tracks(_result(detections))
    assert len(linked.confirmed_tracks) == 1
    assert linked.detection_outcomes["tetra-a:span1:det1"] == DETECTION_ABSORBED_DUPLICATE
    assert len(linked.confirmed_tracks[0].bearings) == 3


def test_elevation_bias_does_not_split_a_track_but_azimuth_separation_does():
    # 8.5 deg apart in elevation only (probe D ground-image bias) vs 10 deg apart in azimuth.
    same_bird = [_detection(0, 0.5, 28.0, 10.0), _detection(1, 1.6, 28.0, 1.5), _detection(2, 3.0, 28.5, 2.0)]
    linked = link_offline_source_tracks(_result(same_bird))
    assert len(linked.confirmed_tracks) == 1
    two_birds = [_detection(0, 0.5, 28.0), _detection(1, 1.6, 38.0), _detection(2, 3.0, 28.0), _detection(3, 4.2, 38.0)]
    assert len(link_offline_source_tracks(_result(two_birds)).confirmed_tracks) == 2


def test_cross_span_persistence_confirms_a_bird_calling_every_five_seconds():
    """Probe D robin: one single-onset sweep per call, calls 5 s apart."""
    detections = [_detection(0, 1.0, 63.0, band=(1800.0, 2400.0)), _detection(4, 6.0, 64.0, band=(1800.0, 2400.0))]
    linked = link_offline_source_tracks(_result(detections))
    assert len(linked.confirmed_tracks) == 1
    assert linked.confirmed_tracks[0].onset_count == 2


def test_link_gap_ends_a_track_and_lone_detections_are_rejected_with_reasons():
    # Stitching off: with it, the lone detection at the same bearing is re-identified (stitching tests).
    config = OfflineSourceTrackLinkingConfig(max_link_gap_seconds=3.0, stitching=TrackFragmentStitchingConfig(enabled=False))
    detections = [_detection(0, 0.5, 10.0), _detection(1, 1.5, 10.0), _detection(8, 10.0, 10.0)]
    linked = link_offline_source_tracks(_result(detections), config)
    assert len(linked.confirmed_tracks) == 1
    assert linked.confirmed_tracks[0].end_reason == TRACK_END_LINK_GAP_EXCEEDED
    (rejected,) = linked.rejected_tracks
    assert set(rejected.status_reasons) == {REJECTION_INSUFFICIENT_DETECTIONS, REJECTION_INSUFFICIENT_ONSETS}


def test_one_cluster_with_several_onsets_still_needs_a_second_detection():
    linked = link_offline_source_tracks(_result([_detection(0, (0.5, 0.6, 0.7), 10.0)]))
    (rejected,) = linked.rejected_tracks
    assert rejected.status_reasons == (REJECTION_INSUFFICIENT_DETECTIONS,)


def test_duplicate_lobe_pair_in_one_span_is_not_cross_span_persistence():
    """Two clusters of one span (main lobe + absorbed duplicate) are still one span of support."""
    detections = [_detection(0, 0.5, 40.0), _detection(0, 0.7, 43.0, weight=0.3, ordinal=1)]
    linked = link_offline_source_tracks(_result(detections))
    assert not linked.confirmed_tracks
    (rejected,) = linked.rejected_tracks
    assert REJECTION_INSUFFICIENT_DETECTIONS in rejected.status_reasons


def test_one_cluster_with_a_multi_note_song_confirms_on_its_own():
    """A whole song inside one span (sep_three_birds' robin): its onsets are its persistence."""
    onsets = (0.5, 0.7, 0.9, 1.1)
    assert len(onsets) == OfflineSourceTrackLinkingConfig().single_span_min_onset_count
    linked = link_offline_source_tracks(_result([_detection(0, onsets, 10.0)]))
    (confirmed,) = linked.confirmed_tracks
    assert confirmed.onset_count == len(onsets)


def test_bearings_are_strictly_increasing_and_the_heavier_detection_wins_a_shared_time():
    detections = [_detection(0, (0.5, 0.8), 20.0, weight=0.5), _detection(1, (0.8, 1.4), 22.0, weight=2.0)]
    (track,) = link_offline_source_tracks(_result(detections)).confirmed_tracks
    times = [bearing.time_ns for bearing in track.bearings]
    assert times == sorted(set(times)) and len(times) == 3
    assert track.bearings[1].azimuth_deg == 22.0
    assert track.bearings[0].time_ns == T0_NS + int(0.5 * SECOND_NS) + BEARING_OFFSET_NS


def test_activity_follows_a_sweep_out_of_its_onset_band():
    # A rising sweep: bands 10->16 over 0.5 s; the onset frame only rose in bands 10-11.
    regions = [(1.0 + 0.07 * step, 1.0 + 0.07 * (step + 1), 10 + step, 11 + step, 40) for step in range(7)]
    timeline = _timeline(regions=regions)
    interval = follow_activity_from_onset(
        timeline, onset_time_ns=T0_NS + SECOND_NS, band_min_hz=BAND_EDGES_HZ[10], band_max_hz=BAND_EDGES_HZ[12],
        config=SourceActivityFollowConfig(),
    )
    assert interval.start_ns == T0_NS + SECOND_NS
    assert abs((interval.end_ns - T0_NS) / SECOND_NS - 1.49) < 0.03


def test_activity_stops_at_the_decay_allowance_and_the_follow_cap():
    loud_then_faint = _timeline(regions=[(1.0, 1.3, 10, 12, 60), (1.3, 1.9, 10, 12, 30)])
    config = SourceActivityFollowConfig(activity_decay_from_onset_db=20.0)
    interval = follow_activity_from_onset(loud_then_faint, onset_time_ns=T0_NS + SECOND_NS,
                                          band_min_hz=BAND_EDGES_HZ[10], band_max_hz=BAND_EDGES_HZ[13], config=config)
    assert abs((interval.end_ns - T0_NS) / SECOND_NS - 1.3) < 0.03
    endless = _timeline(regions=[(1.0, 9.0, 10, 12, 40)])
    capped = follow_activity_from_onset(endless, onset_time_ns=T0_NS + SECOND_NS, band_min_hz=BAND_EDGES_HZ[10],
                                        band_max_hz=BAND_EDGES_HZ[13], config=config)
    assert (capped.end_ns - capped.start_ns) / SECOND_NS == pytest.approx(config.max_follow_seconds, abs=0.03)


def test_activity_intervals_merge_across_short_gaps_only():
    merged = merge_activity_intervals(
        [ActivityInterval(0, 10), ActivityInterval(15, 20), ActivityInterval(40, 50)], merge_gap_ns=5
    )
    assert merged == (ActivityInterval(0, 20), ActivityInterval(40, 50))


def test_tracks_feed_r5_as_bearing_only_trajectories_and_site_bearings_round_trip():
    timeline = _timeline(regions=[(0.5, 0.9, 12, 16, 40), (1.6, 2.0, 12, 16, 40)])
    detections = [_detection(0, 0.5, 30.0, 10.0), _detection(1, 1.6, 30.0, 10.0)]
    (track,) = link_offline_source_tracks(_result(detections, timeline)).confirmed_tracks
    observed = [((i.start_ns - T0_NS) / 1e9, (i.end_ns - T0_NS) / 1e9) for i in track.activity_intervals]
    assert np.allclose(observed, [(0.5, 0.9), (1.6, 2.0)], atol=0.03)
    pose = NodePose("tetra-a", (5.0, 2.0, 1.5), NodeOrientation(yaw_deg=90.0))
    site = track.site_bearings(pose)
    # Body +X faces site north under a 90 deg yaw, so a 30 deg body azimuth points 120 deg in ENU.
    assert np.degrees(np.arctan2(site[0].direction_site[1], site[0].direction_site[0])) == pytest.approx(120.0)
    back = node_local_bearings_from_site_bearings(site, pose)
    assert back[0].azimuth_deg == pytest.approx(30.0) and back[0].elevation_deg == pytest.approx(10.0)
    trajectory = source_trajectory_from_node_local_bearings(
        source_id=track.track_id, track_id=None, origin=TrajectoryOrigin.OFFLINE_ONSET_LOCALIZER,
        bearings=track.bearings, activity_intervals=track.activity_intervals, node_pose=pose,
        object_recording_config=Settings().object_recording_config(),
    )
    assert len(trajectory.samples) == 2
    assert all(sample.distance_observed is False for sample in trajectory.samples)
    assert trajectory.samples[0].node_local_azimuth_deg == pytest.approx(30.0)


@pytest.mark.parametrize(
    "overrides",
    [{"association_gate_deg": 0.0}, {"max_link_gap_seconds": -1.0}, {"min_detection_count": 0},
     {"direction_update_weight": 0.0}, {"gate_elevation_weight": 1.5}],
)
def test_linking_config_validation(overrides):
    with pytest.raises(ValueError):
        OfflineSourceTrackLinkingConfig(**overrides)
