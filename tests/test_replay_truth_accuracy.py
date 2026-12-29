"""Entity, tier, track and coverage scoring allow for the accuracy the truth itself states."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from minimappr.calibration.bundle import load_bundle
from minimappr.sim import replay_uncertainty_coverage
from minimappr.sim.replay import evaluate_bundle
from minimappr.sim.replay_gate_config import TierScoringConfig, TrackMetricsConfig
from minimappr.sim.replay_track_metrics import compute_track_metrics, track_updates_from_detections
from tests.test_replay_entity_metrics import ROBIN_POSITION_M, STRICT_EXPECTATIONS, _static_event, _write_bundle
from tests.test_replay_entity_metrics import _detection as _stored_detection
from tests.test_replay_scoring_tiers import _detection, _event, _score

TRUTH_STD_M = 4.0


def _surveyed_to(std_m: float | None, **event_fields):
    return replace(_event("call", **event_fields), raw={"geometry": {"position_std_m": std_m}})


@pytest.mark.parametrize(("std_m", "matched"), [(None, False), (TRUTH_STD_M, True)])
def test_entity_association_radius_grows_by_the_truth_accuracy(tmp_path, std_m, matched) -> None:
    event = _static_event("e1", "robin", ROBIN_POSITION_M, 0, 2)
    event["geometry"]["position_std_m"] = std_m
    # 8 m from the truth against a 5 m radius.
    detection = _stored_detection(1.0, "robin", [0.0, 18.0, 0.0], track_id="T1")
    report = evaluate_bundle([detection], load_bundle(_write_bundle(tmp_path, [event])), STRICT_EXPECTATIONS)
    assert report.entity_metrics.localized_and_classified_recall == (1.0 if matched else 0.0)


@pytest.mark.parametrize(("std_m", "matched"), [(None, False), (TRUTH_STD_M, True)])
def test_entity_far_field_bearing_gate_grows_by_the_angle_the_truth_accuracy_subtends(tmp_path, std_m, matched) -> None:
    # Centroid (10, 0): truth 40 m away, far field from 30 m. The gate is 1 deg, the error 5 deg, the allowance 5.7 deg.
    event = _static_event("e1", "robin", [10.0, 40.0, 0.0], 0, 2)
    event["geometry"]["position_std_m"] = std_m
    expectations = {
        **STRICT_EXPECTATIONS,
        "localization": {**STRICT_EXPECTATIONS["localization"], "far_field_distance_m": 30.0},
        "entities": {**STRICT_EXPECTATIONS["entities"], "far_field_bearing_gate_deg": 1.0},
    }
    offset_m = 40.0 * float(np.tan(np.radians(5.0)))
    detection = _stored_detection(1.0, "robin", [10.0 + offset_m, 40.0, 0.0], track_id="T1")
    report = evaluate_bundle([detection], load_bundle(_write_bundle(tmp_path, [event])), expectations)
    assert report.entity_metrics.localized_and_classified_recall == (1.0 if matched else 0.0)


@pytest.mark.parametrize(("std_m", "correct"), [(None, False), (TRUTH_STD_M, True)])
def test_tier_bearing_and_range_limits_grow_by_the_truth_accuracy(std_m, correct) -> None:
    event = _surveyed_to(std_m, waypoints=[(0.0, (30.0, 0.0, 0.0))])
    # 4 m sideways at 30 m: 7.6 deg against a 5 deg limit.
    sideways = _score([_detection(position_m=(30.0, 4.0, 0.0))], [event], bearing_correct_max_error_deg=5.0)
    assert sideways.emission_results[0].classified_bearing_correct is correct
    # 4 m too far with 2 m allowed.
    limits = {"range_resolved_max_absolute_error_m": 2.0, "range_resolved_max_relative_error": 0.0}
    too_far = _score([_detection(position_m=(34.0, 0.0, 0.0))], [event], **limits)
    assert too_far.emission_results[0].classified_range_resolved is correct


@pytest.mark.parametrize(("std_m", "attributed"), [(None, 0), (TRUTH_STD_M, 1)])
def test_track_association_radius_grows_by_the_truth_accuracy(std_m, attributed) -> None:
    updates = track_updates_from_detections([_detection(position_m=(30.0, 8.0, 0.0), track_id="T1")])
    report = compute_track_metrics(updates, [_surveyed_to(std_m)], TrackMetricsConfig(association_radius_m=5.0))
    assert sum(result.attributed_update_count for result in report.individual_results) == attributed


@pytest.mark.parametrize("config", [TierScoringConfig, TrackMetricsConfig])
@pytest.mark.parametrize("multiplier", [float("nan"), float("inf"), -1.0])
def test_a_multiplier_that_would_pass_every_error_is_refused(config, multiplier) -> None:
    with pytest.raises(ValueError, match="truth_position_std_multiplier"):
        config(truth_position_std_multiplier=multiplier)


def test_coverage_samples_carry_the_truth_accuracy_of_their_event() -> None:
    event = _surveyed_to(TRUTH_STD_M, waypoints=[(0.0, (30.0, 0.0, 0.0)), (1.0, (40.0, 0.0, 0.0))])
    stated = {**_detection(timestamp_s=0.5, position_m=(36.0, 0.0, 0.0)), "position_covariance_m2": np.eye(3).tolist()}
    without_covariance = _detection(timestamp_s=0.6)
    (sample,) = replay_uncertainty_coverage.coverage_samples_from_replay(3, [stated, without_covariance], event)
    assert (sample.seed, sample.truth_position_std_m) == (3, TRUTH_STD_M)
    # Against the truth where it was at the detection's time.
    assert sample.position_error_m == pytest.approx((1.0, 0.0, 0.0))
