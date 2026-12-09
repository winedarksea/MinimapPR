"""Compact-array near-field collapse fix (Field Mode W2 step 0).

Before the fix, a single 5 cm tetra's Cartesian TDOA solve landed a few cm from
the array as RANGE_REFINED with range observability ~1.0, so every single-node
fix collapsed onto its node (docs/field_mode_progress/onset_srp.md).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from minimappr.core.cartesian_tdoa import solve_cartesian_tdoa
from minimappr.core.far_field_model_selection import (
    COMPACT_ARRAY_MAX_APERTURE_M,
    COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M,
    curvature_evidence_timing_noise_std_seconds,
    far_field_alternative_if_curvature_unsupported,
)
from minimappr.core.localization import LocalizationEngine
from minimappr.core.planar_tdoa_solve import (
    CompactArrayModelSelection,
    PlanarTdoaMeasurements,
    solve_planar_tdoa,
)
from minimappr.core.range_projection import (
    RANGE_ASYMPTOTIC,
    RANGE_REFINED,
    UNOBSERVABLE_RANGE_OBSERVABILITY_CAP,
    range_mode_is_unobservable,
)
from minimappr.core.tdoa_measurements import PairTdoaMeasurement, reference_tdoas
from minimappr.models import spatial_display_mode_for_detection
from minimappr.sim.geometry import regular_tetrahedron_offsets_m
from tests.helpers import shift_signal

SOUND_SPEED_MPS = 343.2
SAMPLE_RATE_HZ = 16_000
INTERPOLATION_FACTOR = 4


def _tetra(origin_m) -> dict[str, np.ndarray]:
    return {
        f"{tuple(origin_m)}:ch{index}": np.asarray(origin_m, dtype=np.float64) + np.asarray(offset)
        for index, offset in enumerate(regular_tetrahedron_offsets_m(0.05))
    }


def _measurements(positions, source_m, noise_std_s, rng) -> list[PairTdoaMeasurement]:
    rows = []
    for sensor_a, sensor_b in itertools.combinations(sorted(positions), 2):
        tdoa_s = (
            np.linalg.norm(source_m - positions[sensor_a]) - np.linalg.norm(source_m - positions[sensor_b])
        ) / SOUND_SPEED_MPS
        rows.append(
            PairTdoaMeasurement(
                sensor_a=sensor_a,
                sensor_b=sensor_b,
                tdoa_seconds=float(tdoa_s + rng.normal(0.0, noise_std_s)),
                correlation_peak=0.5,
                weight=0.5,
            )
        )
    return rows


def _solve(positions, measurements):
    sensor_ids = sorted(positions)
    reference_sensor = sensor_ids[0]
    windows = {sensor_id: np.ones(4) * (2.0 if sensor_id == reference_sensor else 1.0) for sensor_id in sensor_ids}
    reference_sensor, reference_tdoa_s = reference_tdoas(
        measurements=measurements, sensor_windows=windows, sensor_ids=sensor_ids
    )
    return solve_cartesian_tdoa(
        sensor_positions=positions,
        measurements=measurements,
        sound_speed_mps=SOUND_SPEED_MPS,
        sample_rate_hz=SAMPLE_RATE_HZ,
        interpolation_factor=INTERPOLATION_FACTOR,
        reference_sensor=reference_sensor,
        reference_tdoa_s=reference_tdoa_s,
    )


def _bearing_error_deg(origin_m, estimate_m, truth_m) -> float:
    estimate = np.asarray(estimate_m) - origin_m
    truth = np.asarray(truth_m) - origin_m
    cosine = float(estimate @ truth / (np.linalg.norm(estimate) * np.linalg.norm(truth)))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def test_single_tetra_far_source_no_longer_collapses_onto_the_node() -> None:
    rng = np.random.default_rng(3)
    origin_m = np.zeros(3)
    positions = _tetra(origin_m)
    source_m = np.asarray([6.0, 12.0, 2.0])
    for _ in range(5):
        solve = _solve(positions, _measurements(positions, source_m, 4e-6, rng))
        assert range_mode_is_unobservable(solve.range_projection_mode)
        assert np.linalg.norm(solve.position_m - origin_m) > 10.0
        assert _bearing_error_deg(origin_m, solve.position_m, source_m) < 10.0


def test_multi_node_near_field_fix_is_kept() -> None:
    rng = np.random.default_rng(4)
    positions = {**_tetra((0.0, 0.0, 0.0)), **_tetra((20.0, 0.0, 0.0)), **_tetra((10.0, 18.0, 0.0))}
    source_m = np.asarray([6.0, 12.0, 2.0])
    solve = _solve(positions, _measurements(positions, source_m, 4e-6, rng))
    assert solve.range_projection_mode == RANGE_REFINED
    assert np.linalg.norm(solve.position_m - source_m) < 1.0


def test_wide_arrays_are_never_offered_a_far_field_alternative() -> None:
    alternative = far_field_alternative_if_curvature_unsupported(
        centroid_m=np.zeros(3),
        near_field_position_m=np.asarray([0.5, 0.0, 0.0]),
        plane_wave_direction=np.asarray([1.0, 0.0, 0.0]),
        residual_function=lambda position_m: np.zeros(3),
        near_field_residual_rms_seconds=0.0,
        timing_noise_std_seconds=1e-5,
        far_field_radius_m=50.0,
        array_aperture_m=COMPACT_ARRAY_MAX_APERTURE_M * 2.0,
    )
    assert alternative is None


def test_near_field_with_strong_curvature_evidence_is_kept() -> None:
    # Residual is zero only at the near point; the far projection leaves a gap
    # far above the timing noise, so the near fix stands.
    near_point_m = np.asarray([0.2, 0.0, 0.0])
    alternative = far_field_alternative_if_curvature_unsupported(
        centroid_m=np.zeros(3),
        near_field_position_m=near_point_m,
        plane_wave_direction=np.asarray([1.0, 0.0, 0.0]),
        residual_function=lambda position_m: np.asarray([np.linalg.norm(position_m - near_point_m) * 1e-3]),
        near_field_residual_rms_seconds=0.0,
        timing_noise_std_seconds=1e-5,
        far_field_radius_m=50.0,
        array_aperture_m=0.05,
    )
    assert alternative is None


def test_compact_array_solve_without_curvature_evidence_is_replaced_at_any_range() -> None:
    # 6 apertures out, past the old 4-aperture zone: a near point that fits no
    # better than a plane wave is still a collapse, not a range measurement.
    alternative = far_field_alternative_if_curvature_unsupported(
        centroid_m=np.zeros(3),
        near_field_position_m=np.asarray([0.3, 0.0, 0.0]),
        plane_wave_direction=np.asarray([1.0, 0.0, 0.0]),
        residual_function=lambda position_m: np.zeros(3),
        near_field_residual_rms_seconds=0.0,
        timing_noise_std_seconds=1e-5,
        far_field_radius_m=50.0,
        array_aperture_m=0.05,
    )
    assert alternative is not None
    np.testing.assert_allclose(alternative.position_m, [50.0, 0.0, 0.0])


def test_single_tetra_bird_at_one_to_three_metres_keeps_its_bearing() -> None:
    # Release requirement: localization from 1 m out. One 5 cm tetra cannot
    # observe range at 1-3 m (curvature is below one interpolated sample), so the
    # contract is an accurate bearing and never a "refined" fix, wherever the
    # near-field basin lands (it used to slip through 4-6 apertures out).
    rng = np.random.default_rng(7)
    origin_m = np.zeros(3)
    positions = _tetra(origin_m)
    for range_m in (1.0, 2.0, 3.0):
        source_m = range_m * np.asarray([0.6, 0.7, 0.3824])
        for _ in range(20):
            solve = _solve(positions, _measurements(positions, source_m, 2e-6, rng))
            assert _bearing_error_deg(origin_m, solve.position_m, source_m) < 10.0
            assert range_mode_is_unobservable(solve.range_projection_mode)
            solved_range_m = float(np.linalg.norm(solve.position_m - np.mean(list(positions.values()), axis=0)))
            assert solved_range_m > range_m


# --- 2D (fixed-height) twin: LocalizationEngine.localize_2d ---------------
# Live Sirith tetra offsets; the 2D tier solved a 3-mic subset (ch0, ch1, ch3).
# Three mics give two TDOAs for two unknowns, so the near-field solve fits any
# plane-wave TDOA exactly a few cm from the node (live 2026-12-07: every fix
# landed on the node and fed node-centred tracks).
LIVE_TETRA_OFFSETS_M = {
    "tetra:ch0": (-0.016238, 0.025, -0.010205),
    "tetra:ch1": (0.027063, 0.0, -0.010205),
    "tetra:ch3": (0.005413, 0.0, 0.030615),
}
LIVE_GCC_TIMING_JITTER_S = 15e-6
LIVE_SAMPLE_RATE_HZ = 48_000
REALISTIC_MODEL_SELECTION = CompactArrayModelSelection(
    far_field_default_range_m=50.0,
    curvature_evidence_timing_floor_seconds=20e-6,
    minimum_near_field_range_apertures=3.0,
)


def _live_tetra_subset() -> dict[str, np.ndarray]:
    return {sensor_id: np.asarray(offset, dtype=np.float64) for sensor_id, offset in LIVE_TETRA_OFFSETS_M.items()}


def _horizontal_source(range_m: float, azimuth_deg: float) -> np.ndarray:
    azimuth_rad = np.radians(azimuth_deg)
    return range_m * np.asarray([np.cos(azimuth_rad), np.sin(azimuth_rad), 0.0])


def _planar_measurements(positions, source_m, noise_std_s, rng) -> PlanarTdoaMeasurements:
    reference_sensor = sorted(positions)[0]
    measurements = PlanarTdoaMeasurements(reference_sensor=reference_sensor)
    reference_distance_m = np.linalg.norm(source_m - positions[reference_sensor])
    for sensor_id in sorted(positions)[1:]:
        tdoa_s = (np.linalg.norm(source_m - positions[sensor_id]) - reference_distance_m) / SOUND_SPEED_MPS
        measurements.tdoa_seconds[sensor_id] = float(tdoa_s + rng.normal(0.0, noise_std_s))
        measurements.pair_weights[sensor_id] = 1.0
        measurements.pair_timing_uncertainty_seconds[sensor_id] = 0.0
        measurements.pair_qualities.append(0.8)
    return measurements


def _solve_planar(positions, measurements, model_selection=REALISTIC_MODEL_SELECTION):
    return solve_planar_tdoa(
        sensor_positions=positions,
        sensor_ids=sorted(positions),
        measurements=measurements,
        sound_speed_mps=SOUND_SPEED_MPS,
        sample_rate_hz=LIVE_SAMPLE_RATE_HZ,
        interpolation_factor=INTERPOLATION_FACTOR,
        model_selection=model_selection,
    )


def _azimuth_error_deg(centroid_m, position_m, azimuth_deg) -> float:
    offset = np.asarray(position_m) - centroid_m
    estimate_deg = float(np.degrees(np.arctan2(offset[1], offset[0])))
    return abs((estimate_deg - azimuth_deg + 180.0) % 360.0 - 180.0)


def test_single_tetra_2d_far_source_no_longer_collapses_onto_the_node() -> None:
    rng = np.random.default_rng(11)
    positions = _live_tetra_subset()
    centroid_m = np.mean(list(positions.values()), axis=0)
    # Well-conditioned azimuths for this subset: ch3 sits only 1.1 cm off the
    # ch0-ch1 line horizontally, so the bearing CRLB at 15 us is ~5-6 degrees
    # here and up to ~27 degrees near 150/330 (asserted for mode only below).
    for range_m in (2.0, 100.0):
        for azimuth_deg in (30.0, 60.0, 90.0, 210.0, 240.0, 270.0):
            source_m = _horizontal_source(range_m, azimuth_deg)
            azimuth_errors_deg = []
            for _ in range(25):
                result = _solve_planar(positions, _planar_measurements(positions, source_m, LIVE_GCC_TIMING_JITTER_S, rng))
                assert result.range_projection_mode == RANGE_ASYMPTOTIC
                assert np.linalg.norm(np.asarray(result.position_m) - centroid_m) > 10.0
                assert result.range_observability <= UNOBSERVABLE_RANGE_OBSERVABILITY_CAP
                assert spatial_display_mode_for_detection(
                    reporting_modality="beamformed",
                    feature_summary={
                        "localization_range_projection_mode": result.range_projection_mode,
                        "localization_range_observability": result.range_observability,
                    },
                ) == "bearing_only"
                azimuth_errors_deg.append(_azimuth_error_deg(centroid_m, result.position_m, azimuth_deg))
            assert float(np.median(azimuth_errors_deg)) < 6.0, (range_m, azimuth_deg, azimuth_errors_deg)


def test_single_tetra_2d_never_reports_a_range_at_any_azimuth() -> None:
    rng = np.random.default_rng(12)
    positions = _live_tetra_subset()
    centroid_m = np.mean(list(positions.values()), axis=0)
    for range_m in (2.0, 100.0):
        for azimuth_deg in range(0, 360, 30):
            source_m = _horizontal_source(range_m, float(azimuth_deg))
            clean = _solve_planar(positions, _planar_measurements(positions, source_m, 0.0, rng))
            assert clean.range_projection_mode == RANGE_ASYMPTOTIC
            assert _azimuth_error_deg(centroid_m, clean.position_m, float(azimuth_deg)) < 1.0
            for _ in range(10):
                noisy = _solve_planar(positions, _planar_measurements(positions, source_m, 3 * LIVE_GCC_TIMING_JITTER_S, rng))
                assert noisy.range_projection_mode == RANGE_ASYMPTOTIC


def test_localize_2d_clean_100m_source_is_a_bearing_not_a_fix_on_the_node() -> None:
    # The live repro end to end: a noise-free 100 m source at az 0, el 0 used to
    # come back 0.03 m from the node with zero residual and observability 1.0.
    rng = np.random.default_rng(13)
    positions = _live_tetra_subset()
    centroid_m = np.mean(list(positions.values()), axis=0)
    source_m = _horizontal_source(100.0, 0.0)
    signal = rng.normal(0.0, 0.3, size=int(0.4 * LIVE_SAMPLE_RATE_HZ))
    windows = {
        sensor_id: shift_signal(signal, LIVE_SAMPLE_RATE_HZ, float(np.linalg.norm(source_m - position)) / SOUND_SPEED_MPS - 0.25)
        for sensor_id, position in positions.items()
    }
    engine = LocalizationEngine(
        interp_factor=INTERPOLATION_FACTOR,
        curvature_evidence_timing_floor_seconds=REALISTIC_MODEL_SELECTION.curvature_evidence_timing_floor_seconds,
        compact_array_minimum_near_field_range_apertures=REALISTIC_MODEL_SELECTION.minimum_near_field_range_apertures,
    )
    result = engine.localize_2d(positions, windows, LIVE_SAMPLE_RATE_HZ, 20.0, 0.5)
    assert result.range_projection_mode == RANGE_ASYMPTOTIC
    assert np.linalg.norm(np.asarray(result.position_m) - centroid_m) == pytest.approx(50.0, rel=0.01)
    assert _azimuth_error_deg(centroid_m, result.position_m, 0.0) < 10.0


def test_wide_2d_layout_keeps_its_range_refined_fix() -> None:
    # Multi-node baselines observe curvature: the guard keys on aperture.
    positions = {
        "a:ch0": np.asarray([0.0, 0.0, 0.0]),
        "b:ch0": np.asarray([30.0, 0.0, 0.0]),
        "c:ch0": np.asarray([10.0, 25.0, 0.0]),
    }
    source_m = np.asarray([14.0, 9.0, 0.0])
    result = _solve_planar(positions, _planar_measurements(positions, source_m, 0.0, np.random.default_rng(14)))
    assert result.range_projection_mode == RANGE_REFINED
    np.testing.assert_allclose(result.position_m, source_m, atol=0.05)


def test_compact_array_fix_inside_minimum_near_field_range_is_replaced_despite_evidence() -> None:
    # An exactly determined solve always has a zero-residual point near the
    # array, so curvature "evidence" there is not trusted.
    near_point_m = np.asarray([0.1, 0.0, 0.0])
    alternative = far_field_alternative_if_curvature_unsupported(
        centroid_m=np.zeros(3),
        near_field_position_m=near_point_m,
        plane_wave_direction=np.asarray([1.0, 0.0, 0.0]),
        residual_function=lambda position_m: np.asarray([np.linalg.norm(position_m - near_point_m) * 1e-3]),
        near_field_residual_rms_seconds=0.0,
        timing_noise_std_seconds=1e-5,
        far_field_radius_m=50.0,
        array_aperture_m=0.05,
        minimum_near_field_range_apertures=3.0,
    )
    assert alternative is not None


def _strong_evidence_alternative(near_point_m, array_aperture_m):
    return far_field_alternative_if_curvature_unsupported(
        centroid_m=np.zeros(3),
        near_field_position_m=near_point_m,
        plane_wave_direction=np.asarray([1.0, 0.0, 0.0]),
        residual_function=lambda position_m: np.asarray([np.linalg.norm(position_m - near_point_m) * 1e-3]),
        near_field_residual_rms_seconds=0.0,
        timing_noise_std_seconds=1e-5,
        far_field_radius_m=50.0,
        array_aperture_m=array_aperture_m,
        minimum_near_field_range_apertures=3.0,
    )


def test_minimum_near_field_range_is_capped_for_wide_compact_arrays() -> None:
    # 0.4 m array: 3 apertures would be 1.2 m and block a real 0.8 m fix with
    # strong curvature; the cap keeps the minimum range at 0.5 m.
    assert COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M == 0.5
    assert _strong_evidence_alternative(np.asarray([0.8, 0.0, 0.0]), 0.4) is None
    assert _strong_evidence_alternative(np.asarray([0.4, 0.0, 0.0]), 0.4) is not None
    # A 5 cm tetra (3 apertures = 15 cm) is unaffected by the cap.
    assert _strong_evidence_alternative(np.asarray([0.12, 0.0, 0.0]), 0.05) is not None
    assert _strong_evidence_alternative(np.asarray([0.2, 0.0, 0.0]), 0.05) is None


def test_curvature_noise_floor_never_drops_below_the_sample_quantisation() -> None:
    assert curvature_evidence_timing_noise_std_seconds(5e-6, 20e-6) == 20e-6
    assert curvature_evidence_timing_noise_std_seconds(5e-6, 0.0) == 5e-6


def test_nan_handling_matches_the_rust_port() -> None:
    # Rust `f64::max` ignores a NaN on either side; builtin max would not.
    assert curvature_evidence_timing_noise_std_seconds(float("nan"), 20e-6) == 20e-6
    assert curvature_evidence_timing_noise_std_seconds(5e-6, float("nan")) == 5e-6
    # Rust `!(aperture <= 0.5)`: a NaN aperture keeps the solve, like a wide one.
    alternative = far_field_alternative_if_curvature_unsupported(
        centroid_m=np.zeros(3),
        near_field_position_m=np.asarray([0.3, 0.0, 0.0]),
        plane_wave_direction=np.asarray([1.0, 0.0, 0.0]),
        residual_function=lambda position_m: np.zeros(3),
        near_field_residual_rms_seconds=0.0,
        timing_noise_std_seconds=1e-5,
        far_field_radius_m=50.0,
        array_aperture_m=float("nan"),
    )
    assert alternative is None
