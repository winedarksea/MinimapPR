"""Deterministic reliability matrix for production cross-node GCC-PHAT localization."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.core.pair_search_window import CrossNodeClockSearchMargin
from minimappr.core.localization import LocalizationEngine, gcc_phat
from minimappr.core.localization_dispatch import LocalizationDispatcher
from minimappr.core.tdoa_measurements import measure_pair_tdoas
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.models import GeoPoint
from tests.helpers import CrossNodeSyntheticScene, synthesize_cross_node_scene


SAMPLE_RATE_HZ = 48_000
SOUND_SPEED_MPS = 343.2
# Default clock-class 1σ (localization_clock_class_uncertainty_seconds).
GPS_LOCKED_UNCERTAINTY_S = 1.0e-6
FREE_RUNNING_UNCERTAINTY_S = 5.0e-2
WIDE_NODES_M = {
    "tetra-a": (0.0, 0.0, 1.5),
    "point-b": (50.0, 0.0, 2.0),
    "point-c": (0.0, 50.0, 1.0),
    "point-d": (50.0, 50.0, 2.5),
}


def _source_at_range(distance_m: float) -> np.ndarray:
    centroid = np.mean(np.asarray(list(WIDE_NODES_M.values()), dtype=np.float64), axis=0)
    direction = np.asarray([0.6, 0.7, 0.39], dtype=np.float64)
    return centroid + direction / np.linalg.norm(direction) * distance_m


def _localize(scene: CrossNodeSyntheticScene, *, sensor_timing_uncertainty_seconds=None):
    return LocalizationEngine(
        max_tau_s=0.02,
        interp_factor=8,
        cross_node_search=CrossNodeClockSearchMargin(),
    ).localize(
        sensor_positions=scene.reported_sensor_positions_m,
        sensor_windows=scene.sensor_windows,
        sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=20.0,
        humidity_fraction=0.5,
        sensor_timing_uncertainty_seconds=sensor_timing_uncertainty_seconds,
        sensor_node_ids=scene.sensor_node_ids,
    )


@pytest.mark.parametrize("distance_m", [2.0, 10.0, 100.0, 300.0, 1000.0])
def test_clean_gps_pps_wide_array_distance_matrix(distance_m: float) -> None:
    scene = synthesize_cross_node_scene(
        source_position_m=_source_at_range(distance_m),
        node_origins_m=WIDE_NODES_M,
        tetra_node_ids=("tetra-a",),
        seed=19,
    )

    result = _localize(scene)
    error_m = float(np.linalg.norm(np.asarray(result.position_m) - scene.source_position_m))
    assert error_m <= max(5.0, 0.10 * distance_m)
    covariance = np.asarray(result.position_covariance_m2, dtype=np.float64)
    assert covariance.shape == (3, 3)
    assert np.all(np.isfinite(covariance))
    assert np.min(np.linalg.eigvalsh(covariance)) >= -1e-9


@pytest.mark.parametrize(
    "node_origins_m,tetra_node_ids",
    [
        ({"tetra-a": (0.0, 0.0, 1.5), "tetra-b": (30.0, 0.0, 1.5)}, ("tetra-a", "tetra-b")),
        (
            {
                "tetra-a": (0.0, 0.0, 1.5),
                "tetra-b": (30.0, 0.0, 1.5),
                "tetra-c": (15.0, 25.0, 1.5),
            },
            ("tetra-a", "tetra-b", "tetra-c"),
        ),
    ],
)
def test_two_and_three_node_scenes_localize_with_cross_node_tdoa(
    node_origins_m: dict[str, tuple[float, float, float]],
    tetra_node_ids: tuple[str, ...],
) -> None:
    centroid = np.mean(np.asarray(list(node_origins_m.values()), dtype=np.float64), axis=0)
    scene = synthesize_cross_node_scene(
        source_position_m=centroid + np.asarray([40.0, 80.0, 10.0]),
        node_origins_m=node_origins_m,
        tetra_node_ids=tetra_node_ids,
        seed=17,
    )
    result = _localize(scene)
    assert float(np.linalg.norm(np.asarray(result.position_m) - scene.source_position_m)) < 20.0


@pytest.mark.parametrize(
    ("node_origins_m", "max_error_m"),
    [
        (
            {
                "point-a": (0.0, 0.0, 0.0),
                "point-b": (30.0, 0.0, 0.0),
                "point-c": (0.0, 30.0, 0.0),
            },
            2.0,
        ),
        (
            {
                "point-a": (0.0, 0.0, 0.0),
                "point-b": (30.0, 0.0, 0.0),
                "point-c": (0.0, 30.0, 0.0),
                "point-d": (30.0, 30.0, 0.0),
            },
            1.0,
        ),
    ],
)
def test_three_and_four_single_microphone_nodes_localize_in_2d(
    node_origins_m: dict[str, tuple[float, float, float]],
    max_error_m: float,
) -> None:
    """Point-only arrays use the production 2D fallback, not tetrahedral 3D solve."""
    scene = synthesize_cross_node_scene(
        source_position_m=(12.0, 9.0, 0.0),
        node_origins_m=node_origins_m,
        seed=41,
        additive_noise_std=0.03,
    )
    dispatcher = LocalizationDispatcher(
        algorithms={"gcc_phat": LocalizationEngine(max_tau_s=0.35, interp_factor=8)}
    )
    result = dispatcher.localize_2d(
        sensor_positions=scene.reported_sensor_positions_m,
        sensor_windows=scene.sensor_windows,
        sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=20.0,
        humidity_fraction=0.5,
        fixed_z_m=0.0,
    )

    assert result.resolved_algorithm == "gcc_phat"
    assert float(np.linalg.norm(np.asarray(result.position_m) - scene.source_position_m)) < max_error_m
    covariance = np.asarray(result.position_covariance_m2, dtype=np.float64)
    assert np.all(np.isfinite(covariance))
    assert np.min(np.linalg.eigvalsh(covariance)) >= -1e-9


def test_rust_auto_gps_flat_geometry_matches_server_coordinate_frame() -> None:
    """Rust's equirectangular auto-GPS frame must agree with server geometry locally."""
    origin = GeoPoint(lat=45.0, lon=-93.0, alt_m=2.0)
    frame = LocalCoordinateFrame(origin=origin, mode="flat")
    reported = GeoPoint(lat=45.0000180, lon=-92.9999746, alt_m=5.0)
    python_position = np.asarray(frame.geo_to_local(reported), dtype=np.float64)
    # Mirrors the Rust auto-GPS conversion for this local (<3 m) geometry.
    earth_radius_m = 6_371_000.0
    east_m = np.deg2rad(reported.lon - origin.lon) * earth_radius_m * np.cos(np.deg2rad(origin.lat))
    north_m = np.deg2rad(reported.lat - origin.lat) * earth_radius_m
    rust_position = np.asarray([east_m, north_m, reported.alt_m - origin.alt_m])
    assert np.linalg.norm(python_position - rust_position) < 0.02


def _node_clock_uncertainty(scene: CrossNodeSyntheticScene, free_running_node_id: str | None) -> dict[str, float]:
    return {
        sensor_id: FREE_RUNNING_UNCERTAINTY_S if node_id == free_running_node_id else GPS_LOCKED_UNCERTAINTY_S
        for sensor_id, node_id in scene.sensor_node_ids.items()
    }


def test_free_running_node_pairs_are_kept_but_down_weighted() -> None:
    """P9: clock class never drops a pair; it lowers the pair's weight."""
    scene = synthesize_cross_node_scene(
        source_position_m=_source_at_range(100.0),
        node_origins_m=WIDE_NODES_M,
        tetra_node_ids=("tetra-a",),
        seed=23,
    )

    def _cross_node_weights(free_running_node_id: str | None) -> dict[tuple[str, str], float]:
        measurements = measure_pair_tdoas(
            sensor_positions=scene.reported_sensor_positions_m,
            sensor_windows=scene.sensor_windows,
            sensor_ids=sorted(scene.sensor_windows),
            sample_rate_hz=SAMPLE_RATE_HZ,
            sound_speed_mps=SOUND_SPEED_MPS,
            max_tau_s=0.02,
            interpolation_factor=8,
            sensor_timing_uncertainty_seconds=_node_clock_uncertainty(scene, free_running_node_id),
            gcc_phat_function=gcc_phat,
            sensor_node_ids=scene.sensor_node_ids,
            cross_node_search=CrossNodeClockSearchMargin(),
        )
        return {
            (m.sensor_a, m.sensor_b): m.weight
            for m in measurements
            if "point-d" in (scene.sensor_node_ids[m.sensor_a], scene.sensor_node_ids[m.sensor_b])
        }

    all_locked = _cross_node_weights(None)
    point_d_free_running = _cross_node_weights("point-d")
    assert point_d_free_running and set(point_d_free_running) == set(all_locked)
    for pair_id, weight in point_d_free_running.items():
        assert weight < all_locked[pair_id] * 1.0e-3


def test_gps_locked_pairs_dominate_mixed_solve_and_covariance_widens() -> None:
    """A free-running node whose clock is really 20 ms off: weighting by its
    clock uncertainty keeps the GPS-locked pairs in charge, and the stated
    covariance widens enough to contain the remaining error."""
    distance_m = 100.0
    offset_scene = synthesize_cross_node_scene(
        source_position_m=_source_at_range(distance_m),
        node_origins_m=WIDE_NODES_M,
        tetra_node_ids=("tetra-a",),
        seed=23,
        node_clock_offsets_s={"point-d": 0.02},
    )
    weighted = _localize(offset_scene, sensor_timing_uncertainty_seconds=_node_clock_uncertainty(offset_scene, "point-d"))
    trusted_as_locked = _localize(offset_scene, sensor_timing_uncertainty_seconds=_node_clock_uncertainty(offset_scene, None))

    def _error_m(result) -> float:
        return float(np.linalg.norm(np.asarray(result.position_m) - offset_scene.source_position_m))

    assert _error_m(weighted) <= 0.10 * distance_m
    assert _error_m(trusted_as_locked) > 3.0 * _error_m(weighted)
    weighted_std_m = float(np.sqrt(np.trace(np.asarray(weighted.position_covariance_m2))))
    assert _error_m(weighted) <= 3.0 * weighted_std_m

    clean_scene = synthesize_cross_node_scene(
        source_position_m=_source_at_range(distance_m),
        node_origins_m=WIDE_NODES_M,
        tetra_node_ids=("tetra-a",),
        seed=23,
    )
    clean_locked = _localize(clean_scene, sensor_timing_uncertainty_seconds=_node_clock_uncertainty(clean_scene, None))
    clean_weighted = _localize(clean_scene, sensor_timing_uncertainty_seconds=_node_clock_uncertainty(clean_scene, "point-d"))
    assert np.trace(np.asarray(clean_weighted.position_covariance_m2)) > 10.0 * np.trace(
        np.asarray(clean_locked.position_covariance_m2)
    )


# Same-seed degraded fix may sit this far above the clean one: the fixture's
# linear-interpolation delays leave structured artefacts in near-empty high
# bins that a little independent noise randomises (0.654 clean -> 0.659).
DEGRADED_OVER_CLEAN_CONFIDENCE_TOLERANCE = 0.01
# Independent noise that leaves the 100 m solve accurate (0.6 m error) but
# makes every pair's GCC-PHAT peak less distinct; std 2.0 breaks the solve.
HEAVY_ADDITIVE_NOISE_STD = 1.8
# Clean 0.654 vs heavy noise 0.577 with the main-lobe-excluded pair quality;
# the no-exclusion ratio gave 0.440 vs 0.438 (no separation at all).
HEAVY_NOISE_CONFIDENCE_DROP = 0.05


def _degraded_scene(seed: int = 29, **fault_kwargs) -> CrossNodeSyntheticScene:
    return synthesize_cross_node_scene(
        source_position_m=_source_at_range(100.0),
        node_origins_m=WIDE_NODES_M,
        tetra_node_ids=("tetra-a",),
        seed=seed,
        **fault_kwargs,
    )


@pytest.mark.parametrize(
    "fault_kwargs",
    [
        {"additive_noise_std": 0.05},
        {"reflection_delay_seconds": 0.006, "reflection_gain": 0.5},
        {"node_clock_offsets_s": {"point-b": 0.001}},
        {"node_position_errors_m": {"point-b": (3.0, 0.0, 0.0)}},
    ],
)
def test_degraded_scenes_stay_finite_with_no_false_confidence_rise(fault_kwargs: dict) -> None:
    """Finite position/covariance plus a *no false rise* check only.

    This does not test that confidence detects these faults: none of them
    degrades the correlations (18 dB noise, a common-path reflection, and
    clock / position biases the solve absorbs), so no pair-quality metric can
    see them; confidence does not separate them (seed 29: 0.654 clean vs
    0.651-0.659 here). Separation is tested by the heavy-noise test below.
    """
    result = _localize(_degraded_scene(**fault_kwargs))
    covariance = np.asarray(result.position_covariance_m2, dtype=np.float64)
    assert np.all(np.isfinite(np.asarray(result.position_m)))
    assert np.all(np.isfinite(covariance))
    assert np.min(np.linalg.eigvalsh(covariance)) >= -1e-9
    clean_confidence = _localize(_degraded_scene()).confidence
    assert result.confidence <= clean_confidence + DEGRADED_OVER_CLEAN_CONFIDENCE_TOLERANCE


def test_heavy_noise_lowers_confidence_below_the_clean_scene() -> None:
    clean_scene = _degraded_scene()
    noisy_scene = _degraded_scene(additive_noise_std=HEAVY_ADDITIVE_NOISE_STD)
    clean = _localize(clean_scene)
    noisy = _localize(noisy_scene)
    noisy_error_m = float(np.linalg.norm(np.asarray(noisy.position_m) - noisy_scene.source_position_m))
    assert noisy_error_m <= 0.05 * 100.0, "the noisy solve must still be a real fix"
    assert noisy.confidence < clean.confidence - HEAVY_NOISE_CONFIDENCE_DROP


def test_missing_cross_node_audio_cannot_produce_a_precise_fix() -> None:
    scene = synthesize_cross_node_scene(
        source_position_m=_source_at_range(100.0),
        node_origins_m=WIDE_NODES_M,
        tetra_node_ids=("tetra-a",),
        seed=31,
        missing_sensor_ids={"point-b:ch0", "point-c:ch0", "point-d:ch0"},
    )
    result = _localize(scene)
    error_m = float(np.linalg.norm(np.asarray(result.position_m) - scene.source_position_m))
    assert result.confidence == 0.0 or error_m > 20.0
