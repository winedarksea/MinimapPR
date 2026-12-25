"""Three point nodes: height-constrained horizontal outcome (C2).

Scene scores come from ``height_constrained_scenes.py``; the oracle checks use
``range_observability_oracle.py``'s height-band case.
"""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from height_constrained_scenes import (
    NODE_IDS,
    SCENES,
    SENSOR_IDS,
    SOUND_SPEED_MPS,
    TRIANGLE_NODES_M,
    draw_trial,
    score_scene,
    solver_config,
)
from minimappr.config import Settings
from minimappr.core.environment import StaticEnvironmentProvider
from minimappr.core.height_constrained_horizontal_geometry import PointNodePairTdoa, PointNodeSensor
from minimappr.core.height_constrained_horizontal_solve import (
    HorizontalOutcomeKind,
    solve_height_constrained_horizontal,
)
from minimappr.core.height_constrained_localization import (
    HEIGHT_CONSTRAINED_FEATURE_KEY,
    HeightConstrainedSolveRequest,
    clock_variances_from_pair_uncertainties,
    height_constrained_feature_record,
    solve_height_constrained_localization,
)
from minimappr.core.height_constrained_localization_settings import (
    HEIGHT_CONSTRAINED_SETTING_KEYS,
    height_constrained_patch_errors,
)
from minimappr.core.localized_render_localization import python_cartesian_estimate_from_rust_tdoas
from minimappr.core.range_projection import RANGE_BEARING_PROJECTED, RANGE_REFINED
from minimappr.models import DetectionEvent
from minimappr.sim.replay_gate_config import TierScoringConfig
from range_observability_oracle import ObservabilityOracleConfig, OracleNode, PassClass, assess_observability

TRIALS_PER_SCENE = 80
SCENE_BY_NAME = {scene.name: scene for scene in SCENES}


@pytest.fixture(scope="module")
def scene_scores() -> dict[str, dict[str, dict[str, float]]]:
    return {
        scene.name: {name: score.summary() for name, score in score_scene(scene, TRIALS_PER_SCENE, seed=1000 + index).items()}
        for index, scene in enumerate(SCENES)
    }


@pytest.mark.parametrize(
    "scene_name", ["speaker_on_known_plane", "bird_inside_band", "bird_above_speaker_plane", "outside_triangle_near"]
)
def test_bounded_scenes_claim_range_with_calibrated_coverage(scene_scores, scene_name: str) -> None:
    after = scene_scores[scene_name]["height_constrained"]
    assert after["horizontal_coverage"] >= 0.85
    assert after["false_range_claim_rate"] <= 0.05
    assert after["false_height_claim_rate"] == 0.0


def test_legacy_planar_solve_overclaims_where_the_new_outcome_does_not(scene_scores) -> None:
    # Before: localize_2d's mean-height plane and tiny vertical variance.
    for scene_name in ("speaker_on_known_plane", "bird_inside_band", "outside_triangle_near", "collinear_nodes"):
        before = scene_scores[scene_name]["legacy_planar"]
        after = scene_scores[scene_name]["height_constrained"]
        assert before["false_height_claim_rate"] >= 0.5
        assert after["false_range_claim_rate"] < before["false_range_claim_rate"]
    assert all(score["rust_handoff_before"]["range_claim_rate"] == 0.0 for score in scene_scores.values())


def test_collinear_nodes_never_claim_range_or_a_wrong_bearing(scene_scores) -> None:
    after = scene_scores["collinear_nodes"]["height_constrained"]
    assert after["range_claim_rate"] == 0.0
    assert after["false_bearing_claim_rate"] <= 0.02


def test_far_source_outside_triangle_is_a_bearing_not_a_range(scene_scores) -> None:
    after = scene_scores["outside_triangle_far"]["height_constrained"]
    assert after["range_claim_rate"] <= 0.05
    assert after["bearing_correct_rate"] >= 0.9
    assert after["false_bearing_claim_rate"] <= 0.02


def test_declared_clock_bias_stays_mostly_covered(scene_scores) -> None:
    # A constant 2-sigma offset on one clock is a shifted mean, not noise: a
    # non-central chi2(2, 4) lands past the 99 % ellipse ~17 % of the time
    # before the survey and correlation terms dilute it.
    after = scene_scores["biased_clock_declared"]["height_constrained"]
    assert after["false_range_claim_rate"] <= 0.15
    assert after["coverage_among_claims"] >= 0.75


def test_undetectable_violations_never_claim_height(scene_scores) -> None:
    """A bird outside the band, or an undeclared clock bias, cannot be seen by
    three nodes (pair closure is blind to both). The height stays a published
    assumption; the residual range over-claims are pinned so they cannot grow."""
    above = scene_scores["bird_above_plane_outside"]["height_constrained"]
    undeclared = scene_scores["biased_clock_undeclared"]["height_constrained"]
    assert above["false_height_claim_rate"] == undeclared["false_height_claim_rate"] == 0.0
    assert above["false_range_claim_rate"] <= 0.35


def _sensors_and_pairs(scene_name: str, seed: int = 7) -> tuple[list[PointNodeSensor], list[PointNodePairTdoa]]:
    scene = SCENE_BY_NAME[scene_name]
    trial = draw_trial(scene, np.random.default_rng(seed))
    sensors = [
        PointNodeSensor(sensor_id, tuple(trial.surveyed_positions_m[sensor_id]), scene.position_std_m, scene.declared_clock_std_s**2)
        for sensor_id in SENSOR_IDS
    ]
    pairs = [PointNodePairTdoa(pair["ch_a"], pair["ch_b"], pair["lag_seconds"], 1.0e-5) for pair in trial.pair_tdoas]
    return sensors, pairs


def test_collinear_mirror_is_published_as_an_alternative() -> None:
    sensors, pairs = _sensors_and_pairs("collinear_nodes")
    outcome = solve_height_constrained_horizontal(sensors, pairs, SOUND_SPEED_MPS, solver_config(SCENE_BY_NAME["collinear_nodes"]))
    assert outcome.kind == HorizontalOutcomeKind.HEARD
    assert len(outcome.alternative_positions_m) == 1
    mirror_y = outcome.alternative_positions_m[0][1]
    assert abs(abs(mirror_y) - 40.0) < 3.0


@pytest.mark.parametrize(
    ("sensors_slice", "pairs_slice"), [(slice(0, 2), slice(0, 1)), (slice(0, 3), slice(0, 1))]
)
def test_unusable_inputs_raise(sensors_slice: slice, pairs_slice: slice) -> None:
    sensors, pairs = _sensors_and_pairs("speaker_on_known_plane")
    with pytest.raises(ValueError):
        solve_height_constrained_horizontal(
            sensors[sensors_slice], pairs[pairs_slice], SOUND_SPEED_MPS, solver_config(SCENE_BY_NAME["speaker_on_known_plane"])
        )


def test_two_sensors_on_one_node_are_not_point_nodes() -> None:
    scene = SCENE_BY_NAME["speaker_on_known_plane"]
    trial = draw_trial(scene, np.random.default_rng(3))
    with pytest.raises(ValueError):
        solve_height_constrained_localization(
            ordered_sensor_ids=list(SENSOR_IDS),
            sensor_positions=trial.surveyed_positions_m,
            pair_tdoas=trial.pair_tdoas,
            request=HeightConstrainedSolveRequest(
                config=solver_config(scene),
                sensor_node_ids={SENSOR_IDS[0]: "node-a", SENSOR_IDS[1]: "node-a", SENSOR_IDS[2]: "node-c"},
                sensor_position_std_m={},
            ),
            sound_speed_mps=SOUND_SPEED_MPS,
            reference_time_std_s=5.0e-6,
        )


def test_clock_variances_recover_each_node_from_three_pairs() -> None:
    node_std_s = (1.0e-3, 2.0e-5, 5.0e-4)
    pair_std_s = {(a, b): math.hypot(node_std_s[a], node_std_s[b]) for a, b in ((0, 1), (0, 2), (1, 2))}
    variances = clock_variances_from_pair_uncertainties(pair_std_s)
    assert np.allclose(np.sqrt(variances), node_std_s, rtol=1.0e-9, atol=1.0e-12)


def test_result_publishes_height_assumption_and_feature_record() -> None:
    scene = SCENE_BY_NAME["bird_inside_band"]
    trial = draw_trial(scene, np.random.default_rng(11))
    result, outcome = solve_height_constrained_localization(
        ordered_sensor_ids=list(SENSOR_IDS),
        sensor_positions=trial.surveyed_positions_m,
        pair_tdoas=trial.pair_tdoas,
        request=HeightConstrainedSolveRequest(
            config=solver_config(scene),
            sensor_node_ids=dict(zip(SENSOR_IDS, NODE_IDS)),
            sensor_position_std_m={sensor_id: scene.position_std_m for sensor_id in SENSOR_IDS},
        ),
        sound_speed_mps=SOUND_SPEED_MPS,
        reference_time_std_s=1.0 / (48_000 * 4),
    )
    assert result is not None and result.range_projection_mode == RANGE_REFINED
    assert result.height_assumption is not None and result.height_assumption.plane_z_m == pytest.approx(5.0)
    assert result.horizontal_outcome == "horizontal_position"
    assert result.position_m[2] == pytest.approx(5.0)
    # Vertical variance is the band's uniform variance, not a solver artefact.
    assert result.position_covariance_m2[2][2] == pytest.approx(100.0 / 12.0)
    record = height_constrained_feature_record(outcome)
    assert record["outcome"] == "horizontal_position" and record["height_assumption"]["reference"] == "site_frame_z"
    assert (record["height_assumption"]["source_z_min_m"], record["height_assumption"]["source_z_max_m"]) == (0.0, 10.0)


def _handoff_host(enabled: bool) -> SimpleNamespace:
    settings = Settings()
    settings.localization_height_constrained_enabled = enabled
    metrics = SimpleNamespace(
        localization_single_node_python_fallback_count=0,
        localization_single_node_python_solved_count=0,
        localization_height_constrained_solved_count=0,
        localization_height_constrained_heard_count=0,
        localization_height_constrained_input_rejected_count=0,
    )
    return SimpleNamespace(
        settings=settings,
        _metrics=metrics,
        localization_config=settings.localization_config(),
        environment_provider=StaticEnvironmentProvider(settings.default_temperature_c, settings.default_humidity),
    )


def test_handoff_routes_three_point_nodes_only_when_enabled() -> None:
    scene = SCENE_BY_NAME["outside_triangle_far"]
    trial = draw_trial(scene, np.random.default_rng(5))
    payload = SimpleNamespace(
        localization_sound_speed_mps=SOUND_SPEED_MPS,
        localization_solve=None,
        sample_rate_hz=48_000,
        localization_received_level_dbfs=None,
    )
    arguments = {
        "ordered_sensor_ids": list(SENSOR_IDS),
        "sensor_positions": trial.surveyed_positions_m,
        "pair_tdoas": trial.pair_tdoas,
        "steering_direction": None,
        "sensor_node_ids": dict(zip(SENSOR_IDS, NODE_IDS)),
        "sensor_position_std_m": {sensor_id: scene.position_std_m for sensor_id in SENSOR_IDS},
    }
    disabled_host = _handoff_host(enabled=False)
    assert python_cartesian_estimate_from_rust_tdoas(disabled_host, payload, **arguments) is None
    enabled_host = _handoff_host(enabled=True)
    estimate = python_cartesian_estimate_from_rust_tdoas(enabled_host, payload, **arguments)
    assert estimate is not None
    assert estimate.method == "height_constrained_tdoa"
    assert estimate.range_projection_mode == RANGE_BEARING_PROJECTED
    assert estimate.stored_features[HEIGHT_CONSTRAINED_FEATURE_KEY]["outcome"] == "bearing"
    assert estimate.height_assumption is not None and estimate.horizontal_outcome == "bearing"
    # Its own counters: the single-node Python re-solve counters stay untouched.
    assert enabled_host._metrics.localization_height_constrained_solved_count == 1
    assert enabled_host._metrics.localization_single_node_python_solved_count == 0


def _render_payload_stub() -> SimpleNamespace:
    """What ``HandoffLocalizationEstimate.from_render_payload`` reads."""
    return SimpleNamespace(
        localization_sound_speed_mps=SOUND_SPEED_MPS,
        localization_solve=None,
        sample_rate_hz=48_000,
        localization_received_level_dbfs=None,
        localization_position_m=(1.0, 2.0, 0.0),
        localization_confidence=0.4,
        localization_gdop=float("inf"),
        localization_position_covariance_m2=None,
        localization_range_observability=None,
        localization_residual_rms_seconds=None,
        localization_range_projection_mode=None,
        localization_method="srp_phat_degraded_partial_array",
        localization_height_constraint=None,
    )


def test_heard_handoff_stores_its_record_and_is_counted() -> None:
    nodes_m = TRIANGLE_NODES_M
    arrival_s = [math.dist((45.0, 30.0, 1.2), node_m) / SOUND_SPEED_MPS for node_m in nodes_m]
    # Clocks far beyond their statement: no fit closes anywhere (heard).
    arrival_s = [arrival_s[0], arrival_s[1] + 0.5, arrival_s[2] - 0.4]
    pair_tdoas = [
        {"ch_a": a, "ch_b": b, "lag_seconds": arrival_s[a] - arrival_s[b], "confidence": 0.6, "timing_uncertainty_seconds": 2.8e-5}
        for a, b in ((0, 1), (0, 2), (1, 2))
    ]
    host = _handoff_host(enabled=True)
    estimate = python_cartesian_estimate_from_rust_tdoas(
        host,
        _render_payload_stub(),
        ordered_sensor_ids=list(SENSOR_IDS),
        sensor_positions={sensor_id: np.asarray(node_m) for sensor_id, node_m in zip(SENSOR_IDS, nodes_m)},
        pair_tdoas=pair_tdoas,
        steering_direction=None,
        sensor_node_ids=dict(zip(SENSOR_IDS, NODE_IDS)),
        sensor_position_std_m=dict.fromkeys(SENSOR_IDS, 0.3),
    )
    assert estimate is not None and estimate.horizontal_outcome == "heard"
    assert estimate.stored_features[HEIGHT_CONSTRAINED_FEATURE_KEY]["reason"] == "no_near_field_solution"
    assert host._metrics.localization_height_constrained_heard_count == 1


def test_missing_surveyed_accuracy_is_refused_not_zero() -> None:
    scene = SCENE_BY_NAME["speaker_on_known_plane"]
    trial = draw_trial(scene, np.random.default_rng(3))
    host = _handoff_host(enabled=True)
    estimate = python_cartesian_estimate_from_rust_tdoas(
        host,
        _render_payload_stub(),
        ordered_sensor_ids=list(SENSOR_IDS),
        sensor_positions=trial.surveyed_positions_m,
        pair_tdoas=trial.pair_tdoas,
        steering_direction=None,
        sensor_node_ids=dict(zip(SENSOR_IDS, NODE_IDS)),
        sensor_position_std_m={SENSOR_IDS[0]: 0.3, SENSOR_IDS[1]: None, SENSOR_IDS[2]: 0.3},
    )
    assert estimate is None
    assert host._metrics.localization_height_constrained_input_rejected_count == 1
    # No node clock statement and a pair without its clock sigma: refused too.
    pair_tdoas = [dict(pair, timing_uncertainty_seconds=None) for pair in trial.pair_tdoas]
    with pytest.raises(ValueError, match="clock"):
        solve_height_constrained_localization(
            ordered_sensor_ids=list(SENSOR_IDS),
            sensor_positions=trial.surveyed_positions_m,
            pair_tdoas=pair_tdoas,
            request=HeightConstrainedSolveRequest(
                config=solver_config(scene),
                sensor_node_ids=dict(zip(SENSOR_IDS, NODE_IDS)),
                sensor_position_std_m=dict.fromkeys(SENSOR_IDS, 0.3),
            ),
            sound_speed_mps=SOUND_SPEED_MPS,
            reference_time_std_s=1.0 / (48_000 * 4),
        )


def test_two_pair_clock_split_takes_the_conservative_bound_and_three_pairs_report_inconsistency() -> None:
    # Two pairs: either node of a pair could carry all of its variance.
    two_pairs = clock_variances_from_pair_uncertainties({(0, 1): 3.0e-5, (0, 2): 4.0e-5})
    assert two_pairs == pytest.approx([16.0e-10, 9.0e-10, 16.0e-10])
    # Three pairs that no node split satisfies (s_bc > s_ab + s_ac in variance).
    with pytest.raises(ValueError, match="inconsistent"):
        clock_variances_from_pair_uncertainties({(0, 1): 1.0e-5, (0, 2): 1.0e-5, (1, 2): 1.0e-3})


def test_solver_refuses_non_finite_input_and_a_reversed_band() -> None:
    scene = SCENE_BY_NAME["speaker_on_known_plane"]
    sensors = [PointNodeSensor(sensor_id, node_m, 0.3, 4.0e-10) for sensor_id, node_m in zip(SENSOR_IDS, scene.nodes_m)]
    pairs = [PointNodePairTdoa(a, b, 1.0e-3, 1.0e-5) for a, b in ((0, 1), (0, 2), (1, 2))]
    config = solver_config(scene)
    nan_std = [replace(sensors[0], position_std_m=float("nan")), *sensors[1:]]
    with pytest.raises(ValueError, match="position std"):
        solve_height_constrained_horizontal(nan_std, pairs, SOUND_SPEED_MPS, config)
    nan_position = [replace(sensors[0], position_m=(float("nan"), 0.0, 0.0)), *sensors[1:]]
    with pytest.raises(ValueError, match="position"):
        solve_height_constrained_horizontal(nan_position, pairs, SOUND_SPEED_MPS, config)
    nan_measurement = [replace(pairs[0], measurement_std_s=float("nan")), *pairs[1:]]
    with pytest.raises(ValueError, match="measurement std"):
        solve_height_constrained_horizontal(sensors, nan_measurement, SOUND_SPEED_MPS, config)
    reversed_band = replace(config, source_z_min_m=10.0, source_z_max_m=0.0)
    with pytest.raises(ValueError, match="reversed"):
        solve_height_constrained_horizontal(sensors, pairs, SOUND_SPEED_MPS, reversed_band)


def test_detection_event_lifts_the_record_into_typed_fields() -> None:
    scene = SCENE_BY_NAME["bird_inside_band"]
    trial = draw_trial(scene, np.random.default_rng(11))
    _result, outcome = solve_height_constrained_localization(
        ordered_sensor_ids=list(SENSOR_IDS),
        sensor_positions=trial.surveyed_positions_m,
        pair_tdoas=trial.pair_tdoas,
        request=HeightConstrainedSolveRequest(
            config=solver_config(scene),
            sensor_node_ids=dict(zip(SENSOR_IDS, NODE_IDS)),
            sensor_position_std_m=dict.fromkeys(SENSOR_IDS, scene.position_std_m),
        ),
        sound_speed_mps=SOUND_SPEED_MPS,
        reference_time_std_s=1.0 / (48_000 * 4),
    )
    event = DetectionEvent(
        id="d1", timestamp_ns=1, position_m=(0.0, 0.0, 5.0), confidence=0.5, gdop=1.0, label="x",
        label_confidence=0.5, reference_sensor=SENSOR_IDS[0],
        feature_summary={HEIGHT_CONSTRAINED_FEATURE_KEY: height_constrained_feature_record(outcome)},
    )
    assert event.height_assumption is not None and event.height_assumption.plane_z_m == pytest.approx(5.0)
    assert event.horizontal_outcome == "horizontal_position"
    round_trip = DetectionEvent.model_validate(event.model_dump(mode="json"))
    assert round_trip.height_assumption == event.height_assumption


def test_settings_default_off_and_patch_validation() -> None:
    settings = Settings()
    assert settings.localization_height_constrained_enabled is False
    assert all(hasattr(settings, key) for key in HEIGHT_CONSTRAINED_SETTING_KEYS)
    assert height_constrained_patch_errors({"localization_height_constrained_source_z_min_m": 20.0}, settings)
    assert height_constrained_patch_errors({"localization_height_constrained_max_bearing_std_deg": 0.0}, settings)
    assert not height_constrained_patch_errors({"localization_height_constrained_source_z_max_m": 3.0}, settings)


ORACLE_TIERS = TierScoringConfig(
    bearing_correct_max_error_deg=10.0,
    range_resolved_max_absolute_error_m=3.0,
    range_resolved_max_relative_error=0.25,
    horizontal_only=True,
)


def _oracle_verdict(scene_name: str, band: tuple[float, float] | None):
    scene = SCENE_BY_NAME[scene_name]
    nodes = [
        OracleNode(
            node_id=node_id,
            sensor_positions_m=(position,),
            sensor_in_band_snr_db=(30.0,),
            clock_offset_std_seconds=scene.declared_clock_std_s,
            position_std_m=scene.position_std_m,
        )
        for node_id, position in zip(NODE_IDS, scene.nodes_m)
    ]
    config = ObservabilityOracleConfig(
        sound_speed_mps=SOUND_SPEED_MPS,
        lag_quantum_seconds=1.0 / (48_000 * 4),
        correlation_window_seconds=0.2,
        band_hz=(500.0, 3_000.0),
        heard_min_in_band_snr_db=6.0,
        tiers=ORACLE_TIERS,
        source_height_band_m=band,
    )
    return assess_observability(nodes, [np.asarray(position) for position in scene.nodes_m], scene.source_m, config)


def test_oracle_height_plane_caps_at_range_resolved() -> None:
    verdict = _oracle_verdict("speaker_on_known_plane", band=(1.2, 1.2))
    assert verdict.max_honest_class == PassClass.RANGE_RESOLVED
    assert not verdict.height_assumption_violated


def test_oracle_bird_above_the_band_is_at_most_a_bearing() -> None:
    verdict = _oracle_verdict("bird_above_plane_outside", band=(0.0, 3.0))
    assert verdict.height_assumption_violated
    assert verdict.max_honest_class <= PassClass.BEARING_CORRECT


def test_oracle_far_source_range_is_not_honest_and_the_solver_agrees(scene_scores) -> None:
    verdict = _oracle_verdict("outside_triangle_far", band=(0.0, 10.0))
    assert verdict.max_honest_class == PassClass.BEARING_CORRECT
    assert scene_scores["outside_triangle_far"]["height_constrained"]["range_claim_rate"] <= 0.05
