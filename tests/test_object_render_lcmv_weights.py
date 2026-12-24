"""Narrowband LCMV gates (probe C): distortionless, null depth, leakage, mismatch row.

Gating rows use the nominal manifold (true == model). The capsule-mismatch
row is reported (``-s`` / junit properties) and deliberately not gated.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.object_render.extractor_tuning import LcmvExtractorTuning, default_object_extraction_config
from minimappr.object_render.lcmv_weights import lcmv_weights_for_constraints, null_constraints_hold
from minimappr.object_render.noise_covariance import apply_trace_relative_loading
from minimappr.object_render.steering_vectors import near_field_steering_vectors
from minimappr.spatial_audio.geometry import SPEED_OF_SOUND_MPS
from tests.object_render_simulation import CENTRED_POSITIONS_M, source_position

GATE_FREQUENCIES_HZ = np.array([2000.0, 4000.0, 6000.0, 8000.0])
NULL_DEPTH_GATE_DB = 40.0
DISTORTIONLESS_GATE_DB = 0.1
INTERFERER_TO_DIFFUSE_DB = 30.0
SENSOR_NOISE_BELOW_DIFFUSE_DB = 10.0
DEFAULT_LOADING = default_object_extraction_config().diagonal_loading_trace_relative
LEAK_ROBUST_LOADING = default_object_extraction_config().leak_robust_diagonal_loading_trace_relative
MISMATCH_DRAWS = 40


def _steering(position: np.ndarray, positions: np.ndarray = CENTRED_POSITIONS_M, gains=None, phases=None) -> np.ndarray:
    steering = near_field_steering_vectors(position[None, :], GATE_FREQUENCIES_HZ, positions, SPEED_OF_SOUND_MPS)[0]
    if gains is not None:
        steering = steering * gains[None, :]
    if phases is not None:
        steering = steering * np.exp(1j * phases)[None, :]
    return steering


def _diffuse_coherence(positions: np.ndarray) -> np.ndarray:
    spacing = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    wavenumber = 2.0 * np.pi * GATE_FREQUENCIES_HZ / SPEED_OF_SOUND_MPS
    return np.sinc(wavenumber[:, None, None] * spacing[None] / np.pi)


def _outer(vectors: np.ndarray) -> np.ndarray:
    return np.einsum("fa,fb->fab", vectors, np.conj(vectors))


def _noise_covariance(interferer_true: np.ndarray, positions: np.ndarray, target_leak: np.ndarray | None = None, leak_db=None):
    interferer_power = 10.0 ** (INTERFERER_TO_DIFFUSE_DB / 10.0)
    sensor_power = 10.0 ** (-SENSOR_NOISE_BELOW_DIFFUSE_DB / 10.0)
    covariance = interferer_power * _outer(interferer_true) + _diffuse_coherence(positions) + sensor_power * np.eye(4)
    if target_leak is not None:
        covariance = covariance + interferer_power * 10.0 ** (leak_db / 10.0) * _outer(target_leak)
    return covariance


def _weights(covariance: np.ndarray, constraint_columns: list[np.ndarray], loading: float) -> np.ndarray:
    inverse = np.linalg.inv(apply_trace_relative_loading(covariance, loading))
    constraints = np.stack(constraint_columns, axis=-1)[None]
    return lcmv_weights_for_constraints(inverse, constraints, np.ones(GATE_FREQUENCIES_HZ.size, bool))[0]


def _response_db(weights: np.ndarray, steering: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.abs(np.einsum("fm,fm->f", np.conj(weights), steering)) + 1e-300)


@pytest.mark.parametrize("separation_deg", [15.0, 30.0, 60.0, 120.0])
@pytest.mark.parametrize("distance_m", [3.0, 1000.0])
def test_nominal_manifold_distortionless_and_null_depth(separation_deg: float, distance_m: float) -> None:
    target = _steering(source_position(10.0, 20.0, distance_m))
    interferer = _steering(source_position(10.0 + separation_deg, 20.0, distance_m))
    weights = _weights(_noise_covariance(interferer, CENTRED_POSITIONS_M), [target, interferer], DEFAULT_LOADING)
    target_response = _response_db(weights, target)
    null_depth = target_response - _response_db(weights, interferer)
    assert np.all(np.abs(target_response) <= DISTORTIONLESS_GATE_DB), target_response
    assert np.all(null_depth >= NULL_DEPTH_GATE_DB), null_depth


def test_mvdr_bins_keep_unit_gain_without_explicit_nulls() -> None:
    target = _steering(source_position(0.0, 0.0, 10.0))
    interferer = _steering(source_position(60.0, 0.0, 10.0))
    inverse = np.linalg.inv(apply_trace_relative_loading(_noise_covariance(interferer, CENTRED_POSITIONS_M), DEFAULT_LOADING))
    weights = lcmv_weights_for_constraints(
        inverse, np.stack([target, interferer], axis=-1)[None], np.zeros(GATE_FREQUENCIES_HZ.size, bool)
    )[0]
    np.testing.assert_allclose(_response_db(weights, target), 0.0, atol=1e-9)


def test_null_counts_as_applied_only_when_the_weights_hold_it() -> None:
    target, interferer = _steering(source_position(0.0, 0.0, 10.0)), _steering(source_position(60.0, 0.0, 10.0))
    constraints = np.stack([target, interferer], axis=-1)[None]
    inverse = np.broadcast_to(np.eye(4, dtype=complex), (GATE_FREQUENCIES_HZ.size, 4, 4))
    every_bin, no_bin = np.ones(GATE_FREQUENCIES_HZ.size, bool), np.zeros(GATE_FREQUENCIES_HZ.size, bool)
    limit_db = LcmvExtractorTuning().applied_null_max_response_db

    def holds(weights, bins=every_bin) -> bool:
        return bool(null_constraints_hold(weights, constraints, bins, limit_db)[0, 0])

    nulling = lcmv_weights_for_constraints(inverse, constraints, every_bin)
    assert holds(nulling)
    assert not holds(nulling, no_bin)  # no bin asked for the null
    assert not holds(lcmv_weights_for_constraints(inverse, constraints, no_bin))
    for broken_value in (np.nan, 1.0):
        one_bad_bin = nulling.copy()
        one_bad_bin[0, 2, 0] = broken_value
        assert not holds(one_bad_bin)


def _draw_capsule_mismatch(rng: np.random.Generator) -> dict:
    return {
        "gains": 10.0 ** (rng.uniform(-1.0, 1.0, 4) / 20.0),
        "phases": np.radians(rng.uniform(-5.0, 5.0, 4)),
        "positions": CENTRED_POSITIONS_M + rng.uniform(-2e-3, 2e-3, (4, 3)),
    }


def _mismatch_trial(rng, separation_deg: float, loading: float, leak_db: float | None) -> tuple[np.ndarray, np.ndarray]:
    """One draw: nominal-model constraints, true (perturbed) manifold. Returns (null depth, target gain) dB."""
    mismatch = _draw_capsule_mismatch(rng)
    azimuth = rng.uniform(-180.0, 180.0)
    target_position = source_position(azimuth, 20.0, 1000.0)
    interferer_position = source_position(azimuth + separation_deg, 20.0, 1000.0)
    target_true = _steering(target_position, mismatch["positions"], mismatch["gains"], mismatch["phases"])
    interferer_true = _steering(interferer_position, mismatch["positions"], mismatch["gains"], mismatch["phases"])
    covariance = _noise_covariance(
        interferer_true, mismatch["positions"], target_leak=target_true if leak_db is not None else None, leak_db=leak_db
    )
    weights = _weights(covariance, [_steering(target_position), _steering(interferer_position)], loading)
    target_gain = _response_db(weights, target_true)
    return target_gain - _response_db(weights, interferer_true), target_gain


def test_target_leak_into_noise_covariance_is_mitigated_by_leak_robust_loading(record_property) -> None:
    """Probe C C4: target in R + mismatch cancels the target at low loading."""
    rng_default, rng_robust = np.random.default_rng(7), np.random.default_rng(7)
    leak_db = -10.0
    default_gain = np.array([_mismatch_trial(rng_default, 30.0, DEFAULT_LOADING, leak_db)[1] for _ in range(MISMATCH_DRAWS)])
    robust_gain = np.array([_mismatch_trial(rng_robust, 30.0, LEAK_ROBUST_LOADING, leak_db)[1] for _ in range(MISMATCH_DRAWS)])
    default_median, robust_median = np.median(default_gain, axis=0), np.median(robust_gain, axis=0)
    record_property("leak_minus10dB_target_gain_median_default_db", default_median.round(2).tolist())
    record_property("leak_minus10dB_target_gain_median_leak_robust_db", robust_median.round(2).tolist())
    print(f"\nleak -10 dB target gain median 2/4/6/8 kHz: default {default_median.round(2)} leak-robust {robust_median.round(2)}")
    # Cancellation grows with frequency at 1e-3; the leak-robust tier must cut it substantially.
    assert default_median[-1] < -2.0
    assert np.all(np.abs(robust_median) < np.abs(default_median))
    assert np.all(np.abs(robust_median) < 2.0)


def test_capsule_mismatch_row_is_reported_not_gated(record_property) -> None:
    """Informational row (+/-1 dB, +/-5 deg, +/-2 mm; interferer in R; INR 30 dB)."""
    rng = np.random.default_rng(11)
    rows = {}
    for separation_deg in (30.0, 60.0):
        trials = [_mismatch_trial(rng, separation_deg, DEFAULT_LOADING, None) for _ in range(MISMATCH_DRAWS)]
        null_depth = np.array([trial[0] for trial in trials])
        target_gain = np.array([trial[1] for trial in trials])
        rows[separation_deg] = {
            "null_median_db": np.median(null_depth, axis=0).round(1).tolist(),
            "null_p10_db": np.percentile(null_depth, 10, axis=0).round(1).tolist(),
            "distortion_p90_db": np.percentile(np.abs(target_gain), 90, axis=0).round(2).tolist(),
        }
        record_property(f"mismatch_sep{int(separation_deg)}", rows[separation_deg])
        assert np.all(np.isfinite(null_depth)) and np.all(np.isfinite(target_gain))
    print(f"\ncapsule mismatch row (2/4/6/8 kHz): {rows}")
