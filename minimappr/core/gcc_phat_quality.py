"""GCC-PHAT pair quality, ported exactly from Rust ``gcc_phat::phat_correlation_from_spectra``.

Quality is ``peak / (peak + sidelobe_mean)``: scale-free, so it does not
depend on the IFFT length (the raw peak of an ``interp``-upsampled PHAT
correlation is capped at ``1 / interp``). Pinned against Rust by
``tests/fixtures/gcc_phat_quality_parity_cases.json``.
"""

from __future__ import annotations

import math

import numpy as np

# Rust takes the mean of the next-largest correlation magnitudes after the
# peak, over every lag in the search window (no exclusion around the peak).
GCC_PHAT_SIDELOBE_COUNT = 3


def gcc_phat_search_lag_count(max_tau_s: float, sample_rate_hz: int, interp: int, upsampled_length: int) -> int:
    """Half-width (in upsampled lags) of the correlation search window.

    Mirrors Rust: ``ceil(max(max_tau, 1/fs) * fs * interp)`` clamped to
    ``[1, upsampled_length / 2]``.
    """
    lag_count = math.ceil(max(max_tau_s, 1.0 / sample_rate_hz) * sample_rate_hz * interp)
    return max(1, min(lag_count, upsampled_length // 2))


def peak_to_sidelobe_quality(magnitudes: np.ndarray) -> float:
    """``peak / (peak + mean of the next GCC_PHAT_SIDELOBE_COUNT magnitudes)`` in [0, 1]."""
    if magnitudes.size == 0:
        return 0.0
    descending = np.sort(np.asarray(magnitudes, dtype=np.float64))[::-1]
    peak_value = float(descending[0])
    sidelobe_count = min(descending.size - 1, GCC_PHAT_SIDELOBE_COUNT)
    sidelobe_mean = float(np.mean(descending[1 : 1 + sidelobe_count])) if sidelobe_count > 0 else 0.0
    if peak_value > 0.0 and sidelobe_mean > 0.0:
        return float(np.clip(peak_value / (peak_value + sidelobe_mean), 0.0, 1.0))
    return 1.0 if peak_value > 0.0 else 0.0
