"""The fast GCC-PHAT correlation paths equal the straightforward ones.

``upsampled_circular_correlation`` (polyphase native IFFTs) must equal the
single ``interp * n``-point ``irfft`` it replaces, and the sliced/partitioned
``peak_to_sidelobe_quality`` the index-arithmetic/full-sort definition it
replaces, so the Rust-pinned quality scale (chance ~0.53, refine gate 0.62)
cannot drift.
"""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.core.gcc_phat_quality import GCC_PHAT_SIDELOBE_COUNT, peak_to_sidelobe_quality
from minimappr.core.gcc_phat_upsampling import upsampled_circular_correlation
import minimappr.core.localization as localization_module
from minimappr.core.localization import gcc_phat


def _reference_peak_to_sidelobe_quality(magnitudes, peak_lag, search_lag_count, main_lobe_half_width_lags) -> float:
    magnitudes = np.asarray(magnitudes, dtype=np.float64)
    length = magnitudes.size
    if length == 0:
        return 0.0
    peak_value = float(magnitudes[peak_lag % length])
    if peak_value <= 0.0:
        return 0.0
    ring_half_width = min(search_lag_count + main_lobe_half_width_lags + GCC_PHAT_SIDELOBE_COUNT, (length - 1) // 2)
    ring_lags = np.arange(-ring_half_width, ring_half_width + 1)
    forward_distance = np.abs(ring_lags - peak_lag) % length
    circular_distance = np.minimum(forward_distance, length - forward_distance)
    candidates = magnitudes[ring_lags[circular_distance > main_lobe_half_width_lags] % length]
    if candidates.size == 0:
        return 0.0
    sidelobe_mean = float(np.mean(np.sort(candidates)[::-1][: min(candidates.size, GCC_PHAT_SIDELOBE_COUNT)]))
    if sidelobe_mean <= 0.0:
        return 1.0
    return float(np.clip(peak_value / (peak_value + sidelobe_mean), 0.0, 1.0))


@pytest.mark.parametrize("native_length", [2, 3, 16, 17, 1024, 1025, 48_000])
@pytest.mark.parametrize("interp", [1, 2, 3, 4, 8])
def test_polyphase_correlation_equals_the_zero_padded_irfft(native_length: int, interp: int) -> None:
    rng = np.random.default_rng(native_length * 10 + interp)
    bins = native_length // 2 + 1
    spectrum = rng.standard_normal(bins) + 1j * rng.standard_normal(bins)
    if interp > 1 and native_length % 2 == 0:
        spectrum[-1] *= 0.5  # the caller's Nyquist split, as gcc_phat does
    expected = np.fft.irfft(spectrum, n=interp * native_length)
    actual = upsampled_circular_correlation(spectrum, native_length, interp)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-13 * float(np.max(np.abs(expected))))


def test_quality_fast_path_equals_the_reference_definition() -> None:
    rng = np.random.default_rng(20261212)
    for _ in range(5000):
        length = int(rng.integers(1, 80))
        # Exact zeros exercise the all-zero-sidelobe and zero-peak results.
        magnitudes = np.abs(rng.standard_normal(length)) * (rng.random(length) < 0.8)
        search_lag_count = int(rng.integers(1, 50))
        main_lobe = int(rng.integers(1, 30))
        peak_lag = int(rng.integers(-search_lag_count, search_lag_count + 1))
        assert peak_to_sidelobe_quality(magnitudes, peak_lag, search_lag_count, main_lobe) == (
            _reference_peak_to_sidelobe_quality(magnitudes, peak_lag, search_lag_count, main_lobe)
        )


def test_kilometre_span_pair_keeps_lag_and_quality(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 2 s, +/-0.9 s pair: the polyphase path matches the single big irfft."""
    sample_rate_hz = 16_000
    rng = np.random.default_rng(11)
    source = rng.standard_normal(2 * sample_rate_hz)
    delay_samples = 9_137
    reference = source + rng.standard_normal(source.size)
    signal = np.roll(source, delay_samples) + rng.standard_normal(source.size)
    kwargs = dict(sample_rate_hz=sample_rate_hz, max_tau_s=0.9, interp=4, band_hz=(50.0, 3430.0), phat_beta=0.7)
    tau_s, quality = gcc_phat(signal, reference, **kwargs)
    assert tau_s == pytest.approx(delay_samples / sample_rate_hz, abs=0.25 / sample_rate_hz)
    monkeypatch.setattr(
        localization_module,
        "upsampled_circular_correlation",
        lambda spectrum, n, interp: np.fft.irfft(spectrum, n=interp * n),
    )
    reference_tau_s, reference_quality = gcc_phat(signal, reference, **kwargs)
    assert tau_s == pytest.approx(reference_tau_s, abs=1e-12)
    assert quality == pytest.approx(reference_quality, abs=1e-12)
