"""Trajectory scoring on synthetic tracks with known offsets, gaps and swaps."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.sim.separation.trajectory_scoring import (
    SourceDirectionTrajectory,
    TrajectoryScoringConfig,
    score_direction_trajectory,
    score_multi_source_trajectories,
    trajectory_activity_intervals,
)

TRUTH_RATE_HZ = 10.0
ESTIMATE_RATE_HZ = 7.0
ESTIMATE_TIME_OFFSET_S = 0.03
TRACK_DURATION_S = 10.0
CONFIG = TrajectoryScoringConfig(sample_support_half_width_s=0.08)
# Chordal unit-vector interpolation between 0.9 deg truth steps leaves ~1e-4 deg residue.
INTERPOLATION_TOLERANCE_DEG = 1e-3


def sampled_times(start_s: float, end_s: float, rate_hz: float, offset_s: float = 0.0) -> np.ndarray:
    return np.arange(start_s + offset_s, end_s, 1.0 / rate_hz)


def linear_truth(start_azimuth_deg: float, end_azimuth_deg: float, elevation_deg: float) -> SourceDirectionTrajectory:
    times_s = sampled_times(0.0, TRACK_DURATION_S, TRUTH_RATE_HZ)
    azimuth_deg = np.interp(times_s, [0.0, TRACK_DURATION_S], [start_azimuth_deg, end_azimuth_deg])
    return SourceDirectionTrajectory(times_s, azimuth_deg, np.full(times_s.size, elevation_deg))


def offset_estimate(
    start_azimuth_deg: float,
    end_azimuth_deg: float,
    elevation_deg: float,
    azimuth_offset_deg: float,
    elevation_offset_deg: float,
    start_s: float = 0.0,
    end_s: float = TRACK_DURATION_S,
) -> SourceDirectionTrajectory:
    times_s = sampled_times(start_s, end_s, ESTIMATE_RATE_HZ, ESTIMATE_TIME_OFFSET_S)
    azimuth_deg = np.interp(times_s, [0.0, TRACK_DURATION_S], [start_azimuth_deg, end_azimuth_deg])
    return SourceDirectionTrajectory(
        times_s,
        azimuth_deg + azimuth_offset_deg,
        np.full(times_s.size, elevation_deg + elevation_offset_deg),
    )


def test_known_offsets_recovered_after_time_alignment():
    score = score_direction_trajectory(offset_estimate(0.0, 90.0, 10.0, 3.0, -2.0), linear_truth(0.0, 90.0, 10.0), CONFIG)
    assert score.median_signed_azimuth_error_deg == pytest.approx(3.0, abs=INTERPOLATION_TOLERANCE_DEG)
    assert score.median_signed_elevation_error_deg == pytest.approx(-2.0, abs=INTERPOLATION_TOLERANCE_DEG)
    assert score.tail_absolute_azimuth_error_deg == pytest.approx(3.0, abs=INTERPOLATION_TOLERANCE_DEG)
    # 3 deg of azimuth at 10 deg elevation combined with 2 deg of elevation.
    assert 3.0 < score.median_great_circle_error_deg < 3.7
    assert score.coverage_fraction == pytest.approx(1.0, abs=0.02)
    assert score.activity_iou > 0.95


def test_negative_offsets_keep_their_sign():
    score = score_direction_trajectory(offset_estimate(20.0, -40.0, 0.0, -4.0, 1.5), linear_truth(20.0, -40.0, 0.0), CONFIG)
    assert score.median_signed_azimuth_error_deg == pytest.approx(-4.0, abs=INTERPOLATION_TOLERANCE_DEG)
    assert score.median_signed_elevation_error_deg == pytest.approx(1.5, abs=INTERPOLATION_TOLERANCE_DEG)


def test_azimuth_wrap_across_rear_is_handled():
    score = score_direction_trajectory(offset_estimate(170.0, 190.0, 0.0, 2.0, 0.0), linear_truth(170.0, 190.0, 0.0), CONFIG)
    assert score.median_signed_azimuth_error_deg == pytest.approx(2.0, abs=1e-3)
    assert score.tail_great_circle_error_deg == pytest.approx(2.0, abs=1e-3)


def test_half_coverage_halves_coverage_and_iou():
    estimate = offset_estimate(0.0, 90.0, 0.0, 0.0, 0.0, end_s=TRACK_DURATION_S / 2.0)
    score = score_direction_trajectory(estimate, linear_truth(0.0, 90.0, 0.0), CONFIG)
    assert score.coverage_fraction == pytest.approx(0.5, abs=0.03)
    assert score.activity_iou == pytest.approx(0.5, abs=0.03)
    assert score.median_great_circle_error_deg == pytest.approx(0.0, abs=INTERPOLATION_TOLERANCE_DEG)


def test_false_activity_lowers_iou_but_not_coverage_or_error():
    estimate = offset_estimate(0.0, 90.0, 0.0, 1.0, 0.0, end_s=TRACK_DURATION_S * 1.5)
    score = score_direction_trajectory(estimate, linear_truth(0.0, 90.0, 0.0), CONFIG)
    assert score.coverage_fraction == pytest.approx(1.0, abs=0.02)
    assert score.activity_iou == pytest.approx(2.0 / 3.0, abs=0.03)
    # Samples past the truth's activity are not scored against a clamped truth.
    assert score.median_signed_azimuth_error_deg == pytest.approx(1.0, abs=INTERPOLATION_TOLERANCE_DEG)


def test_percentile_tail_tracks_outliers():
    truth = linear_truth(0.0, 0.0, 0.0)
    times_s = sampled_times(0.0, TRACK_DURATION_S, TRUTH_RATE_HZ)
    azimuth_deg = np.zeros(times_s.size)
    azimuth_deg[::5] = 20.0  # 20% outliers
    score = score_direction_trajectory(SourceDirectionTrajectory(times_s, azimuth_deg, np.zeros(times_s.size)), truth, CONFIG)
    assert score.median_absolute_azimuth_error_deg == pytest.approx(0.0, abs=1e-9)
    assert score.tail_absolute_azimuth_error_deg == pytest.approx(20.0, abs=1e-9)


def test_no_overlap_reports_nan_errors_and_zero_iou():
    estimate = offset_estimate(0.0, 0.0, 0.0, 0.0, 0.0, start_s=TRACK_DURATION_S + 1.0, end_s=TRACK_DURATION_S + 3.0)
    score = score_direction_trajectory(estimate, linear_truth(0.0, 0.0, 0.0), CONFIG)
    assert score.scored_sample_count == 0
    assert np.isnan(score.median_great_circle_error_deg)
    assert score.activity_iou == 0.0
    assert score.coverage_fraction == 0.0


def test_explicit_activity_intervals_override_sample_support():
    times_s = np.array([0.0, 1.0, 2.0])
    trajectory = SourceDirectionTrajectory(times_s, np.zeros(3), np.zeros(3), active_intervals_s=((0.0, 1.5), (1.2, 2.0)))
    np.testing.assert_allclose(trajectory_activity_intervals(trajectory, CONFIG), [[0.0, 2.0]])


def test_enu_positions_convert_to_listener_directions():
    trajectory = SourceDirectionTrajectory.from_enu_positions(
        np.array([0.0, 1.0]),
        np.array([[11.0, 12.0, 2.0], [1.0, 2.0, 2.0 + np.sqrt(2.0)]]),
        np.array([1.0, 2.0, 2.0]),
    )
    np.testing.assert_allclose(trajectory.azimuth_deg, [45.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(trajectory.elevation_deg, [0.0, 90.0], atol=1e-9)


def test_invalid_trajectories_raise():
    with pytest.raises(ValueError, match="strictly increasing"):
        SourceDirectionTrajectory(np.array([1.0, 0.5]), np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match="equally long"):
        SourceDirectionTrajectory(np.array([0.0, 1.0]), np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError, match="coincides with the listener"):
        SourceDirectionTrajectory.from_enu_positions(np.array([0.0]), np.zeros((1, 3)), np.zeros(3))


def test_multi_source_matching_assigns_by_angular_error():
    truths = {"robin": linear_truth(30.0, 40.0, 5.0), "tanager": linear_truth(-60.0, -80.0, 0.0)}
    estimates = {
        "track_1": offset_estimate(-60.0, -80.0, 0.0, 2.0, 0.0),
        "track_2": offset_estimate(30.0, 40.0, 5.0, -1.0, 1.0),
    }
    result = score_multi_source_trajectories(estimates, truths, CONFIG)
    pairs = {pair.estimated_track_id: pair for pair in result.matched_pairs}
    assert pairs["track_1"].true_source_id == "tanager"
    assert pairs["track_2"].true_source_id == "robin"
    assert pairs["track_1"].score.median_signed_azimuth_error_deg == pytest.approx(2.0, abs=INTERPOLATION_TOLERANCE_DEG)
    assert result.overall_id_consistency_fraction == pytest.approx(1.0)
    assert result.unmatched_true_source_ids == ()
    assert result.unmatched_estimated_track_ids == ()


def test_track_swap_halves_id_consistency():
    truths = {"a": linear_truth(30.0, 30.0, 0.0), "b": linear_truth(-60.0, -60.0, 0.0)}
    times_s = sampled_times(0.0, TRACK_DURATION_S, ESTIMATE_RATE_HZ, ESTIMATE_TIME_OFFSET_S)
    first_half = times_s < TRACK_DURATION_S / 2.0
    estimates = {
        "track_1": SourceDirectionTrajectory(times_s, np.where(first_half, 30.0, -60.0), np.zeros(times_s.size)),
        "track_2": SourceDirectionTrajectory(times_s, np.where(first_half, -60.0, 30.0), np.zeros(times_s.size)),
    }
    result = score_multi_source_trajectories(estimates, truths, CONFIG)
    assert len(result.matched_pairs) == 2
    assert result.overall_id_consistency_fraction == pytest.approx(0.5, abs=0.05)
    for pair in result.matched_pairs:
        assert pair.id_consistency_fraction == pytest.approx(0.5, abs=0.05)


def test_unmatched_tracks_and_sources_are_reported():
    truths = {"a": linear_truth(0.0, 0.0, 0.0), "silent_source": linear_truth(90.0, 90.0, 0.0)}
    late = TRACK_DURATION_S + 5.0
    estimates = {
        "good": offset_estimate(0.0, 0.0, 0.0, 0.5, 0.0),
        "ghost": offset_estimate(90.0, 90.0, 0.0, 0.0, 0.0, start_s=late, end_s=late + 2.0),
        "extra": offset_estimate(0.0, 0.0, 0.0, 10.0, 0.0),
    }
    result = score_multi_source_trajectories(estimates, truths, CONFIG)
    matched = {(pair.estimated_track_id, pair.true_source_id) for pair in result.matched_pairs}
    # "extra" overlaps silent_source in time (90 deg away) and wins it over the
    # non-overlapping ghost; its poor ID consistency flags the wrong pairing.
    assert ("good", "a") in matched
    assert "ghost" in result.unmatched_estimated_track_ids
    extra_pair = next(pair for pair in result.matched_pairs if pair.estimated_track_id == "extra")
    assert extra_pair.true_source_id == "silent_source"
    assert extra_pair.id_consistency_fraction == pytest.approx(0.0)


def test_empty_inputs_report_everything_unmatched():
    result = score_multi_source_trajectories({}, {"a": linear_truth(0.0, 0.0, 0.0)}, CONFIG)
    assert result.matched_pairs == ()
    assert result.unmatched_true_source_ids == ("a",)
    assert np.isnan(result.overall_id_consistency_fraction)
