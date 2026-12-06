"""GCC-PHAT pair quality must track SNR (Rust twin:
``gcc_phat_quality::tests::quality_falls_with_snr_and_separates_noise_from_zero_db``).

Regression for the no-exclusion peak-to-sidelobe ratio, whose "sidelobes" were
the peak's own upsampled neighbours: it sat at ~0.51 from 40 dB to -10 dB and
scored uncorrelated noise above a 0 dB pair.
"""

from __future__ import annotations

import numpy as np

from minimappr.core.localization import gcc_phat

SAMPLE_RATE_HZ = 16_000
WINDOW_SAMPLES = 512
BAND_HZ = (50.0, 3_430.0)
MAX_TAU_S = 0.00105
FRACTIONAL_DELAY_SAMPLES = 3.3
TRIALS = 40
# (higher SNR, lower SNR, minimum quality drop). Points are spaced so each
# step clears its margin for every seed: over 10 seed bases the smallest
# measured drops were 0.065 (10->0 dB) and 0.159 (0->-10). Above ~10 dB the
# ratio saturates at the band's sidelobe ceiling (~0.81), so 40->10 dB
# (smallest drop 0.0075) is within trial noise and not asserted.
# -10 dB and uncorrelated noise are indistinguishable (~0.54 both), as they
# were for the old raw peak, so that pair is not asserted.
SNR_STEPS_WITH_MIN_DROP = ((10.0, 0.0, 0.04), (0.0, -10.0, 0.1))
# 0 dB ~0.72 vs uncorrelated 0.53-0.55 (smallest measured gap 0.168).
NOISE_BELOW_ZERO_DB_MARGIN = 0.1

def _band_limited_noise(rng: np.random.Generator, length: int) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(length))
    frequencies_hz = np.fft.rfftfreq(length, 1.0 / SAMPLE_RATE_HZ)
    spectrum[(frequencies_hz < BAND_HZ[0]) | (frequencies_hz > BAND_HZ[1])] = 0.0
    samples = np.fft.irfft(spectrum, n=length)
    return samples / np.sqrt(np.mean(samples**2))


def _fractionally_delayed(samples: np.ndarray, delay_samples: float) -> np.ndarray:
    frequencies_hz = np.fft.rfftfreq(samples.size, 1.0 / SAMPLE_RATE_HZ)
    phase = np.exp(-2j * np.pi * frequencies_hz * delay_samples / SAMPLE_RATE_HZ)
    return np.fft.irfft(np.fft.rfft(samples) * phase, n=samples.size)


def _mean_quality(snr_db: float | None) -> float:
    padded_length = 2 * WINDOW_SAMPLES
    window = slice(WINDOW_SAMPLES // 2, WINDOW_SAMPLES // 2 + WINDOW_SAMPLES)
    qualities = []
    for trial in range(TRIALS):
        rng = np.random.default_rng(1_000 + trial)
        source = _band_limited_noise(rng, padded_length)
        if snr_db is None:
            signal = _band_limited_noise(rng, padded_length)
            reference = _band_limited_noise(rng, padded_length)
        else:
            noise_gain = 10.0 ** (-snr_db / 20.0)
            signal = _fractionally_delayed(source, FRACTIONAL_DELAY_SAMPLES) + noise_gain * _band_limited_noise(rng, padded_length)
            reference = source + noise_gain * _band_limited_noise(rng, padded_length)
        _, quality = gcc_phat(signal[window], reference[window], SAMPLE_RATE_HZ, MAX_TAU_S, interp=4, band_hz=BAND_HZ)
        qualities.append(quality)
    return float(np.mean(qualities))


def test_quality_falls_with_snr_and_separates_noise_from_zero_db() -> None:
    quality_by_snr_db = {snr_db: _mean_quality(snr_db) for snr_db in (10.0, 0.0, -10.0)}
    for higher_snr_db, lower_snr_db, min_drop in SNR_STEPS_WITH_MIN_DROP:
        drop = quality_by_snr_db[higher_snr_db] - quality_by_snr_db[lower_snr_db]
        assert drop > min_drop, (higher_snr_db, lower_snr_db, quality_by_snr_db)
    uncorrelated = _mean_quality(None)
    assert uncorrelated < quality_by_snr_db[0.0] - NOISE_BELOW_ZERO_DB_MARGIN, (uncorrelated, quality_by_snr_db)
