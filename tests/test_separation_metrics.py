"""Analytic checks for SI-SDR and BSS-Eval SDR / SIR / SAR (minimappr.sim.separation)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from minimappr.sim.separation.projection_distortion_metrics import (
    SeparationMetricUndefinedError,
    project_onto_delayed_references,
)
from minimappr.sim.separation.separation_metrics import (
    BandLimitConfig,
    SeparationMetricConfig,
    apply_zero_phase_band_limit,
    bss_eval_metrics,
    scale_invariant_sdr_db,
)

SAMPLE_RATE_HZ = 48_000
SIGNAL_SAMPLES = 48_000
EXACT_TOLERANCE_DB = 1e-6
STATISTICAL_TOLERANCE_DB = 0.1
FILTERED_TOLERANCE_DB = 0.2
BSS_EVAL_V3_FILTER_TAPS = 512


def _energy(signal: np.ndarray) -> float:
    return float(np.sum(signal**2))


def _orthogonal_signals(count: int, seed: int = 0) -> list[np.ndarray]:
    """``count`` mutually exactly orthogonal white-noise signals (QR of a Gaussian matrix)."""
    rng = np.random.default_rng(seed)
    gaussian = rng.standard_normal((SIGNAL_SAMPLES, count))
    orthonormal, _ = np.linalg.qr(gaussian)
    return [orthonormal[:, i] * math.sqrt(SIGNAL_SAMPLES) * 0.1 for i in range(count)]


def _ratio_db(numerator_energy: float, denominator_energy: float) -> float:
    return 10.0 * math.log10(numerator_energy / denominator_energy)


def test_si_sdr_matches_closed_form_for_orthogonal_noise():
    target, noise = _orthogonal_signals(2)
    noise_gain = 0.25
    expected_db = _ratio_db(_energy(target), noise_gain**2 * _energy(noise))
    measured_db = scale_invariant_sdr_db(target + noise_gain * noise, target)
    assert measured_db == pytest.approx(expected_db, abs=EXACT_TOLERANCE_DB)


@pytest.mark.parametrize("gain", [1e-3, 0.5, -2.0, 1e3])
def test_si_sdr_is_gain_invariant(gain):
    target, noise = _orthogonal_signals(2, seed=1)
    estimate = target + 0.3 * noise
    reference_db = scale_invariant_sdr_db(estimate, target)
    assert scale_invariant_sdr_db(gain * estimate, target) == pytest.approx(reference_db, abs=EXACT_TOLERANCE_DB)
    # Scaling the reference does not change it either.
    assert scale_invariant_sdr_db(estimate, gain * target) == pytest.approx(reference_db, abs=EXACT_TOLERANCE_DB)


def test_si_sdr_of_exact_estimate_is_positive_infinity():
    (target,) = _orthogonal_signals(1, seed=2)
    assert scale_invariant_sdr_db(target.copy(), target) == math.inf


def test_si_sdr_with_independent_random_noise_within_statistical_tolerance():
    rng = np.random.default_rng(3)
    target = rng.standard_normal(SIGNAL_SAMPLES * 2)
    noise = rng.standard_normal(SIGNAL_SAMPLES * 2)
    noise_gain = 10 ** (-15 / 20)
    measured_db = scale_invariant_sdr_db(target + noise_gain * noise, target)
    assert measured_db == pytest.approx(15.0, abs=STATISTICAL_TOLERANCE_DB)


def test_sir_exact_for_target_plus_scaled_interferer():
    target, interferer = _orthogonal_signals(2, seed=4)
    interferer_gain = 0.2
    expected_db = _ratio_db(_energy(target), interferer_gain**2 * _energy(interferer))
    metrics = bss_eval_metrics(target + interferer_gain * interferer, target, [interferer])
    assert metrics.sir_db == pytest.approx(expected_db, abs=EXACT_TOLERANCE_DB)
    assert metrics.sdr_db == pytest.approx(expected_db, abs=EXACT_TOLERANCE_DB)
    assert metrics.sar_db > 200.0  # no artifact beyond float round-off


def test_sar_exact_for_target_plus_independent_noise():
    target, interferer, noise = _orthogonal_signals(3, seed=5)
    noise_gain = 0.15
    expected_db = _ratio_db(_energy(target), noise_gain**2 * _energy(noise))
    metrics = bss_eval_metrics(target + noise_gain * noise, target, [interferer])
    assert metrics.sar_db == pytest.approx(expected_db, abs=EXACT_TOLERANCE_DB)
    assert metrics.sdr_db == pytest.approx(expected_db, abs=EXACT_TOLERANCE_DB)
    assert metrics.sir_db > 200.0


def test_combined_interference_and_artifact_decompose_exactly():
    target, interferer, noise = _orthogonal_signals(3, seed=6)
    target_gain, interferer_gain, noise_gain = 0.7, 0.3, 0.1
    estimate = target_gain * target + interferer_gain * interferer + noise_gain * noise
    target_energy = target_gain**2 * _energy(target)
    interference_energy = interferer_gain**2 * _energy(interferer)
    artifact_energy = noise_gain**2 * _energy(noise)
    metrics = bss_eval_metrics(estimate, target, [interferer])
    assert metrics.sir_db == pytest.approx(_ratio_db(target_energy, interference_energy), abs=EXACT_TOLERANCE_DB)
    assert metrics.sar_db == pytest.approx(
        _ratio_db(target_energy + interference_energy, artifact_energy), abs=EXACT_TOLERANCE_DB
    )
    assert metrics.sdr_db == pytest.approx(
        _ratio_db(target_energy, interference_energy + artifact_energy), abs=EXACT_TOLERANCE_DB
    )


def test_no_interferers_gives_infinite_sir_and_sdr_equal_to_sar():
    target, noise = _orthogonal_signals(2, seed=7)
    metrics = bss_eval_metrics(target + 0.2 * noise, target, [])
    assert metrics.sir_db == math.inf
    assert metrics.sdr_db == pytest.approx(metrics.sar_db, abs=EXACT_TOLERANCE_DB)


def test_distortion_filter_forgives_delay_but_gain_only_does_not():
    rng = np.random.default_rng(8)
    target = rng.standard_normal(SIGNAL_SAMPLES)
    noise = rng.standard_normal(SIGNAL_SAMPLES)
    delay_samples = 7
    delayed_target = np.concatenate([np.zeros(delay_samples), target[:-delay_samples]])
    snr_db = 20.0
    estimate = delayed_target + 10 ** (-snr_db / 20) * noise

    gain_only = bss_eval_metrics(estimate, target, [])
    assert gain_only.filter_taps == 1
    assert gain_only.sdr_db < -10.0  # a delayed white-noise target is nearly orthogonal

    filtered = bss_eval_metrics(
        estimate, target, [], SeparationMetricConfig(distortion_filter_length_taps=BSS_EVAL_V3_FILTER_TAPS)
    )
    assert filtered.filter_taps == BSS_EVAL_V3_FILTER_TAPS
    assert filtered.sdr_db == pytest.approx(snr_db, abs=FILTERED_TOLERANCE_DB)


def test_filtered_sir_and_sar_with_random_signals_within_tolerance():
    # A 512-tap interferer subspace also absorbs ~512/n of the artifact noise (inherent to
    # BSS Eval), so use 4 s of audio to keep that bias near 0.05 dB.
    rng = np.random.default_rng(9)
    target, interferer, noise = rng.standard_normal((3, SIGNAL_SAMPLES * 4))
    estimate = target + 10 ** (-25 / 20) * interferer + 10 ** (-18 / 20) * noise
    metrics = bss_eval_metrics(
        estimate, target, [interferer], SeparationMetricConfig(distortion_filter_length_taps=BSS_EVAL_V3_FILTER_TAPS)
    )
    assert metrics.sir_db == pytest.approx(25.0, abs=FILTERED_TOLERANCE_DB)
    assert metrics.sar_db == pytest.approx(18.0, abs=FILTERED_TOLERANCE_DB)


def test_fft_projection_matches_explicit_delay_matrix_least_squares():
    rng = np.random.default_rng(10)
    sample_count, filter_taps = 400, 9
    references = rng.standard_normal((2, sample_count))
    estimate = rng.standard_normal(sample_count)
    columns = []
    for reference in references:
        for delay in range(filter_taps):
            delayed = np.zeros(sample_count + filter_taps - 1)
            delayed[delay : delay + sample_count] = reference
            columns.append(delayed)
    delay_matrix = np.stack(columns, axis=1)
    padded_estimate = np.concatenate([estimate, np.zeros(filter_taps - 1)])
    coefficients, *_ = np.linalg.lstsq(delay_matrix, padded_estimate, rcond=None)
    expected = delay_matrix @ coefficients
    measured = project_onto_delayed_references(references, estimate, filter_taps)
    np.testing.assert_allclose(measured, expected, atol=1e-9)


def test_linearly_dependent_references_still_project():
    target, noise = _orthogonal_signals(2, seed=11)
    for taps in (0, 16):
        metrics = bss_eval_metrics(
            target + 0.1 * noise, target, [2.0 * target], SeparationMetricConfig(distortion_filter_length_taps=taps)
        )
        assert math.isfinite(metrics.sar_db)
        assert metrics.sir_db > 100.0  # a duplicate of the target adds no interference subspace


def test_band_limited_metric_ignores_out_of_band_rumble():
    rng = np.random.default_rng(12)
    band = BandLimitConfig(low_hz=2000.0, high_hz=8000.0)
    target = apply_zero_phase_band_limit(rng.standard_normal(SIGNAL_SAMPLES), SAMPLE_RATE_HZ, band)
    rumble = apply_zero_phase_band_limit(
        rng.standard_normal(SIGNAL_SAMPLES), SAMPLE_RATE_HZ, BandLimitConfig(low_hz=20.0, high_hz=300.0)
    )
    rumble *= 30.0 * np.sqrt(_energy(target) / _energy(rumble))
    estimate = target + rumble
    full_band = SeparationMetricConfig()
    in_band = SeparationMetricConfig(band_limit=band)
    assert scale_invariant_sdr_db(estimate, target, full_band) < -25.0
    assert scale_invariant_sdr_db(estimate, target, in_band, SAMPLE_RATE_HZ) > 40.0
    metrics = bss_eval_metrics(estimate, target, [rumble], in_band, SAMPLE_RATE_HZ)
    assert metrics.sir_db > 40.0


def test_band_limited_si_sdr_matches_in_band_noise_level():
    rng = np.random.default_rng(13)
    band = BandLimitConfig(low_hz=2000.0, high_hz=8000.0)
    target = apply_zero_phase_band_limit(rng.standard_normal(SIGNAL_SAMPLES * 2), SAMPLE_RATE_HZ, band)
    noise = apply_zero_phase_band_limit(rng.standard_normal(SIGNAL_SAMPLES * 2), SAMPLE_RATE_HZ, band)
    noise *= 10 ** (-12 / 20) * np.sqrt(_energy(target) / _energy(noise))
    measured = scale_invariant_sdr_db(target + noise, target, SeparationMetricConfig(band_limit=band), SAMPLE_RATE_HZ)
    assert measured == pytest.approx(12.0, abs=FILTERED_TOLERANCE_DB)


def test_band_limit_requires_sample_rate_and_valid_band():
    (target,) = _orthogonal_signals(1, seed=14)
    with pytest.raises(ValueError, match="sample_rate_hz"):
        scale_invariant_sdr_db(target, target, SeparationMetricConfig(band_limit=BandLimitConfig()))
    with pytest.raises(ValueError, match="Nyquist"):
        scale_invariant_sdr_db(
            target, target, SeparationMetricConfig(band_limit=BandLimitConfig(2000.0, 30_000.0)), SAMPLE_RATE_HZ
        )


def test_silent_signals_raise_labelled_errors():
    (target,) = _orthogonal_signals(1, seed=15)
    silence = np.zeros_like(target)
    with pytest.raises(SeparationMetricUndefinedError) as silent_estimate:
        scale_invariant_sdr_db(silence, target)
    assert silent_estimate.value.reason == "silent_estimate"
    with pytest.raises(SeparationMetricUndefinedError) as silent_reference:
        bss_eval_metrics(target, silence, [])
    assert silent_reference.value.reason == "silent_target_reference"
    corrupted = target.copy()
    corrupted[10] = np.nan
    with pytest.raises(SeparationMetricUndefinedError) as non_finite:
        scale_invariant_sdr_db(corrupted, target)
    assert non_finite.value.reason == "non_finite_signal"


def test_silent_interferer_is_excluded_and_recorded():
    target, interferer, noise = _orthogonal_signals(3, seed=16)
    metrics = bss_eval_metrics(target + 0.2 * interferer + 0.1 * noise, target, [np.zeros_like(target), interferer])
    assert metrics.silent_interferer_indices == (0,)
    assert metrics.sir_db == pytest.approx(_ratio_db(_energy(target), 0.04 * _energy(interferer)), abs=EXACT_TOLERANCE_DB)


def test_shape_mismatches_raise():
    target, other = _orthogonal_signals(2, seed=17)
    with pytest.raises(ValueError, match="length"):
        scale_invariant_sdr_db(target[:-1], target)
    with pytest.raises(ValueError, match="length"):
        bss_eval_metrics(target, target, [other[:-5]])
    with pytest.raises(ValueError, match="1-D"):
        bss_eval_metrics(np.stack([target, other]), target, [])
    with pytest.raises(ValueError, match=">= 0"):
        bss_eval_metrics(target, target, [], SeparationMetricConfig(distortion_filter_length_taps=-1))
