"""What the outlier refit hands on when the pairs it keeps do not measure the range.

Fusion drops a position past ``localization_max_range_m`` and with it the bearing, so
each path is followed up to that decision.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.cartesian_tdoa import CartesianTdoaSolve, solve_cartesian_tdoa
from minimappr.core.fusion_node import FusionMetrics, FusionNode
from minimappr.core.height_constrained_ingest import gcc_phat_engine
from minimappr.core.localization_dispatch import build_localizer_from_settings
from minimappr.core.pair_timing_uncertainty import pair_timing_uncertainty_seconds
from minimappr.core.range_projection import RANGE_ASYMPTOTIC, RANGE_BEARING_PROJECTED, normalize_range_mode
from minimappr.core.rust_tdoa_solve import solve_localization_from_rust_tdoas
from minimappr.core.tdoa_measurements import solve_reference_tdoas
from tests.outlier_error_scenes import INTERPOLATION_FACTOR, OutlierScene, OutlierSceneSpec, draw_outlier_scene
from tests.pair_weight_report import call_outcome
from tests.pair_weight_scenes import HUMIDITY_FRACTION, SAMPLE_RATE_HZ, SOUND_SPEED_MPS, TEMPERATURE_C, SceneSpec, draw_scene

OUTLIER_SCALE_SECONDS = 1.0e-4
SETTINGS = Settings(localization_tdoa_outlier_scale_seconds=OUTLIER_SCALE_SECONDS)
BEARING_MODES = {RANGE_ASYMPTOTIC, RANGE_BEARING_PROJECTED}
# Scenes over 30 m whose kept pairs measure no range: clock class and seed.
BEARING_ONLY_SCENES = [("gps", 166), ("ntp", 639), ("ntp", 1277)]


def bearing_only_scene(clock: str, seed: int) -> OutlierScene:
    return draw_outlier_scene(OutlierSceneSpec("5 points", 30, clock, "exact", wrong_peak_rate=0.1, seed=seed))


def fusion_host() -> SimpleNamespace:
    host = SimpleNamespace(
        localization_config=SETTINGS,
        dropped=[],
        _metrics=FusionMetrics(),
        _record_silent_drop=lambda *, stage, reason: host.dropped.append((stage, reason)),
    )
    return host


def azimuth_error_deg(position_m, source_m: np.ndarray, centroid_m: np.ndarray) -> float:
    estimated, true = np.asarray(position_m) - centroid_m, source_m - centroid_m
    return float(np.degrees(np.arccos(estimated[:2] @ true[:2] / np.linalg.norm(estimated[:2]) / np.linalg.norm(true[:2]))))


def centroid_m(sensor_positions: dict[str, np.ndarray]) -> np.ndarray:
    return np.mean(list(sensor_positions.values()), axis=0)


def solve(scene: OutlierScene, **settings) -> CartesianTdoaSolve:
    sensor_ids = sorted(scene.sensor_positions)
    inputs = dict(
        sensor_positions=scene.sensor_positions, measurements=scene.measurements, sound_speed_mps=SOUND_SPEED_MPS,
        sample_rate_hz=SAMPLE_RATE_HZ, interpolation_factor=INTERPOLATION_FACTOR, reference_sensor=sensor_ids[0],
        sensor_node_ids=scene.sensor_node_ids, far_field_max_range_m=SETTINGS.localization_far_field_max_range_m,
        tdoa_outlier_scale_seconds=OUTLIER_SCALE_SECONDS,
    ) | settings
    inputs["reference_tdoa_s"] = solve_reference_tdoas(
        measurements=inputs["measurements"], sensor_ids=sensor_ids, reference_sensor=sensor_ids[0]
    )
    return solve_cartesian_tdoa(**inputs)


def test_the_direct_path_keeps_the_call_when_the_kept_pairs_give_no_range() -> None:
    """The source is 10 m away; the kept pairs put it 9,480 km out."""
    scene = draw_scene(SceneSpec("5 points, 30 m", "near", "medium", 9200, clock_class="gps+ntp"))
    localization = gcc_phat_engine(build_localizer_from_settings(SETTINGS)).localize(
        sensor_positions=scene.sensor_positions, sensor_windows=scene.sensor_windows, sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION,
        sensor_timing_uncertainty_seconds=scene.sensor_clock_std_s, sensor_node_ids=scene.sensor_node_ids,
    )
    host = fusion_host()
    host.localizer = SimpleNamespace()
    host._record_range_projection_metrics = lambda mode: None
    host._localization_quality_is_reportable = lambda **quality: None
    host._clamp_localization_covariance = lambda covariance_m2, **context: covariance_m2
    branch = FusionNode._build_localization_branch(
        host, localization=localization, selected_windows=scene.sensor_windows, classification_windows={},
        capability_tier="full_3d", contributing_centroid_m=centroid_m(scene.sensor_positions),
    )
    assert host.dropped == []
    assert branch is not None
    assert branch.localization_range_projection_mode in BEARING_MODES


@pytest.mark.parametrize(("clock", "seed"), BEARING_ONLY_SCENES)
def test_the_sidecar_path_keeps_the_bearing(clock: str, seed: int) -> None:
    scene = bearing_only_scene(clock, seed)
    sensor_ids = sorted(scene.sensor_positions)
    localization = solve_localization_from_rust_tdoas(
        sensor_positions=scene.sensor_positions, ordered_sensor_ids=sensor_ids,
        pair_tdoas=[
            {
                "ch_a": sensor_ids.index(row.sensor_a), "ch_b": sensor_ids.index(row.sensor_b),
                "lag_seconds": row.tdoa_seconds, "confidence": row.correlation_peak,
                "timing_uncertainty_seconds": pair_timing_uncertainty_seconds(
                    row.sensor_a, row.sensor_b,
                    sensor_node_ids=scene.sensor_node_ids, sensor_timing_uncertainty_seconds=scene.sensor_clock_std_s,
                ),
            }
            for row in scene.measurements
        ],
        steering_direction=None, sound_speed_mps=SOUND_SPEED_MPS, sample_rate_hz=SAMPLE_RATE_HZ,
        interpolation_factor=INTERPOLATION_FACTOR, sensor_node_ids=scene.sensor_node_ids,
        far_field_default_range_m=SETTINGS.localization_far_field_default_range_m,
        far_field_max_range_m=SETTINGS.localization_far_field_max_range_m,
        tdoa_outlier_scale_seconds=OUTLIER_SCALE_SECONDS,
    )
    assert localization is not None
    host = fusion_host()
    assert FusionNode._localization_position_is_reportable(host, localization.position_m, centroid_m(scene.sensor_positions))
    assert normalize_range_mode(localization.range_projection_mode) in BEARING_MODES


@pytest.mark.parametrize(("clock", "seed"), BEARING_ONLY_SCENES)
def test_the_bearing_is_that_of_the_kept_pairs(clock: str, seed: int) -> None:
    """Least squares over all pairs, wrong ones included, points 12 to 139 degrees off."""
    scene = bearing_only_scene(clock, seed)
    centre_m = centroid_m(scene.sensor_positions)
    solved, plain = solve(scene), solve(scene, tdoa_outlier_scale_seconds=0.0)
    assert solved.range_projection_mode == RANGE_BEARING_PROJECTED
    assert azimuth_error_deg(plain.position_m, scene.source_m, centre_m) > 10.0
    assert azimuth_error_deg(solved.position_m, scene.source_m, centre_m) < 5.0
    # The range is a placeholder and the region must say so.
    ray = (solved.position_m - centre_m) / np.linalg.norm(solved.position_m - centre_m)
    assert np.sqrt(ray @ solved.covariance_m2 @ ray) > np.linalg.norm(solved.position_m - centre_m)


def test_the_scoring_counts_a_runaway_fix_as_a_lost_call() -> None:
    assert call_outcome("range_refined", 9.48e6, SETTINGS) == "nothing"
    assert call_outcome("range_refined", 50.0, SETTINGS) == "position"
    assert call_outcome("range_bearing_projected", 50.0, SETTINGS) == "bearing"
