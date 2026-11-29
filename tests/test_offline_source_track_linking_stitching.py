"""Fragment stitching after step linking: moving birds, perched re-identification, close neighbours."""

from __future__ import annotations

import pytest

from minimappr.core.offline_source_track_linking import OfflineSourceTrackLinkingConfig, link_offline_source_tracks
from minimappr.core.offline_source_track_stitching import (
    STITCH_KIND_MOTION,
    STITCH_KIND_REIDENTIFICATION,
    TrackFragmentStitchingConfig,
)
from tests.test_offline_source_track_linking import _detection, _result, _timeline

# sep_moving_and_perched's tanager: ~17 deg/s, sampled every 0.6 s (> the 8 deg association gate per step).
MOVING_RATE_DEG_PER_S = -17.0
MOVING_STEP_SECONDS = 0.6


def _moving_and_perched_detections():
    detections = []
    for step in range(5):
        time_s = 1.8 + MOVING_STEP_SECONDS * step
        detections.append(_detection(step + 1, time_s, 109.0 + MOVING_RATE_DEG_PER_S * MOVING_STEP_SECONDS * step, ordinal=0))
        detections.append(_detection(step + 1, time_s + 0.1, 0.0, ordinal=1))
    return detections


def test_a_moving_bird_outrunning_the_association_gate_stays_one_track():
    linked = link_offline_source_tracks(_result(_moving_and_perched_detections()))
    assert len(linked.confirmed_tracks) == 2 and not linked.rejected_tracks
    moving = max(linked.confirmed_tracks, key=lambda track: track.mean_azimuth_deg)
    assert len(moving.bearings) == 5 and len(moving.fragment_track_ids) == 5
    assert {stitch.kind for stitch in linked.fragment_stitches} == {STITCH_KIND_MOTION}


def test_without_stitching_the_moving_bird_fragments():
    config = OfflineSourceTrackLinkingConfig(stitching=TrackFragmentStitchingConfig(enabled=False))
    linked = link_offline_source_tracks(_result(_moving_and_perched_detections()), config)
    assert len(linked.confirmed_tracks) == 1 and len(linked.rejected_tracks) == 5


def test_sparse_perched_birds_are_re_identified_around_each_other():
    """Two perched birds calling every ~20-40 s (far beyond the 8 s link gap), interleaved in time."""
    calls = {30.0: (0.5, 31.5, 70.0), 90.0: (10.0, 50.0)}
    detections = [
        _detection(int(start * 10) + offset, (start, start + 0.5), azimuth + 0.5 * offset, ordinal=offset)
        for azimuth, starts in calls.items() for start in starts for offset in (0, 1)
    ]
    linked = link_offline_source_tracks(_result(detections, _timeline(duration_s=80.0)))
    assert sorted(len(track.fragment_track_ids) for track in linked.confirmed_tracks) == [2, 3]
    assert not linked.rejected_tracks
    for track in linked.confirmed_tracks:
        assert {round(bearing.azimuth_deg / 10) for bearing in track.bearings} in ({3}, {9})
    assert {stitch.kind for stitch in linked.fragment_stitches} == {STITCH_KIND_REIDENTIFICATION}


def test_re_identification_is_bounded_in_angle_and_gap():
    timeline = _timeline(duration_s=40.0)
    far_apart = [_detection(0, (0.5, 0.9, 1.1, 1.3), 30.0), _detection(300, (30.5, 30.9, 31.1, 31.3), 45.0)]
    linked = link_offline_source_tracks(_result(far_apart, timeline))
    assert len(linked.confirmed_tracks) == 2 and not linked.fragment_stitches
    too_late = OfflineSourceTrackLinkingConfig(stitching=TrackFragmentStitchingConfig(reidentification_max_gap_seconds=20.0))
    same_bearing = [_detection(0, (0.5, 0.9, 1.1, 1.3), 30.0), _detection(300, (30.5, 30.9, 31.1, 31.3), 30.0)]
    assert len(link_offline_source_tracks(_result(same_bearing, timeline), too_late).confirmed_tracks) == 2
    assert len(link_offline_source_tracks(_result(same_bearing, timeline)).confirmed_tracks) == 1


def test_alternating_neighbours_fifteen_degrees_apart_never_merge_because_they_overlap_in_time():
    detections = [_detection(call, 0.5 + 0.5 * call, 0.0 if call % 2 == 0 else 15.0) for call in range(8)]
    linked = link_offline_source_tracks(_result(detections))
    assert sorted(len(track.bearings) for track in linked.confirmed_tracks) == [4, 4]
    assert not linked.fragment_stitches


@pytest.mark.parametrize("estimated_rate_slack_deg_per_s, expected_tracks", [(5.0, 2), (25.0, 1)])
def test_a_perched_bird_handing_over_to_a_neighbour_is_not_mistaken_for_motion(estimated_rate_slack_deg_per_s, expected_tracks):
    """Bird A (0 deg) sings for 0.5 s, then bird B (15 deg) 0.5 s later. Before A's rate is known the gate
    would be 8 + 25 * 0.5 deg and admit the hop; A's estimated rate (perched) narrows the slack to 5 deg/s.
    The 25 deg/s row shows the hop is admitted when the estimate is not used."""
    detections = [_detection(0, 0.5, 0.0), _detection(1, 1.0, 0.0), _detection(2, 1.5, 15.0), _detection(3, 2.0, 15.0)]
    config = OfflineSourceTrackLinkingConfig(
        stitching=TrackFragmentStitchingConfig(estimated_rate_slack_deg_per_s=estimated_rate_slack_deg_per_s)
    )
    assert len(link_offline_source_tracks(_result(detections), config).confirmed_tracks) == expected_tracks


@pytest.mark.parametrize(
    "overrides",
    [{"base_gate_deg": 0.0}, {"reidentification_gate_deg": 180.0}, {"max_angular_rate_deg_per_s": -1.0},
     {"reidentification_max_gap_seconds": float("inf")}],
)
def test_stitching_config_validation(overrides):
    with pytest.raises(ValueError):
        TrackFragmentStitchingConfig(**overrides)
