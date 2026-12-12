"""GCC-PHAT pair quality, ported exactly from Rust ``gcc_phat::peak_to_sidelobe_quality``.

Quality is ``peak / (peak + sidelobe_mean)``: scale-free, so it does not
depend on the IFFT length (the raw peak of an ``interp``-upsampled PHAT
correlation is capped at ``1 / interp``). Sidelobes are taken *outside the
peak's main lobe*: without that exclusion the "sidelobes" of an upsampled
correlation are the peak's own neighbours and the ratio sits near 0.5 at every
SNR. Pinned against Rust by ``tests/fixtures/gcc_phat_quality_parity_cases.json``.
"""

from __future__ import annotations

import math

import numpy as np

# Mean of this many largest out-of-main-lobe magnitudes is the sidelobe level.
GCC_PHAT_SIDELOBE_COUNT = 3
# PHAT divides each cross-spectrum bin by its magnitude; a bin at or below this
# magnitude is empty and whitens to exactly 0 (not counted by the PHAT-beta
# normalisation either). Rust ``phat_correlation_from_spectra`` ``EPSILON``.
GCC_PHAT_EMPTY_BIN_MAGNITUDE = 1e-9


def gcc_phat_search_lag_count(max_tau_s: float, sample_rate_hz: int, interp: int, upsampled_length: int) -> int:
    """Half-width (in upsampled lags) of the correlation search window.

    Mirrors Rust: ``ceil(max(max_tau, 1/fs) * fs * interp)`` clamped to
    ``[1, upsampled_length / 2]``.
    """
    lag_count = math.ceil(max(max_tau_s, 1.0 / sample_rate_hz) * sample_rate_hz * interp)
    return max(1, min(lag_count, upsampled_length // 2))


def gcc_phat_main_lobe_half_width_lags(
    sample_rate_hz: int, interp: int, effective_band_hz: tuple[float, float] | None
) -> int:
    """Main-lobe half-width of the PHAT correlation, in upsampled lags.

    PHAT whitens the kept band flat, so the correlation is the band's
    impulse response ``cos(pi (lo + hi) t) * sin(pi (hi - lo) t) / t``, whose
    first null is ``1 / (2 (lo + hi))`` seconds (the cosine always nulls
    first). That is one original-rate sample for a full band, and wider for a
    low ceiling. ``ceil`` of the null in upsampled lags also covers the up to
    half-lag offset of the discrete peak from the true one. ``effective_band_hz``
    is the ``normalize_band_hz`` output (``None`` = every bin, i.e. 0..Nyquist).
    Computed in f64 identically to Rust so the integer always matches.
    """
    low_hz, high_hz = effective_band_hz if effective_band_hz is not None else (0.0, 0.5 * float(sample_rate_hz))
    first_null_lags = (float(sample_rate_hz) * float(interp)) / (2.0 * (float(low_hz) + float(high_hz)))
    return max(1, math.ceil(first_null_lags))


def peak_to_sidelobe_quality(
    circular_magnitudes: np.ndarray,
    peak_lag: int,
    search_lag_count: int,
    main_lobe_half_width_lags: int,
) -> float:
    """``peak / (peak + mean of the GCC_PHAT_SIDELOBE_COUNT largest sidelobes)`` in [0, 1].

    ``circular_magnitudes`` is the whole ``|circular correlation|`` (index =
    lag mod length); ``peak_lag`` the signed lag of the search-window peak.

    Sidelobe candidates are the lags within ``search_lag_count +
    main_lobe_half_width_lags + GCC_PHAT_SIDELOBE_COUNT`` of zero (capped so
    no lag appears twice on the circle) whose circular distance from the peak
    exceeds the main-lobe half-width. The widening is unconditional, not a
    fallback: it guarantees every in-window peak at least
    ``GCC_PHAT_SIDELOBE_COUNT`` candidates even when the physical search window
    (e.g. a 5 cm intra-array pair) is no wider than the main lobe itself.

    Explicit results: ``0.0`` when the peak is zero or the correlation is too
    short to hold any lag outside the main lobe (quality unmeasurable);
    ``1.0`` when the peak is positive and every sidelobe is exactly zero.
    """
    magnitudes = np.asarray(circular_magnitudes, dtype=np.float64)
    length = magnitudes.size
    if length == 0:
        return 0.0
    peak_value = float(magnitudes[peak_lag % length])
    if peak_value <= 0.0:
        return 0.0
    ring_half_width = min(
        search_lag_count + main_lobe_half_width_lags + GCC_PHAT_SIDELOBE_COUNT,
        (length - 1) // 2,
    )
    # The ring is one contiguous circular run of lags (it never wraps onto
    # itself), so copy it with two slices and blank the main lobe in place:
    # a kilometre pair's ring holds ~1M lags, where index arithmetic and a
    # full sort dominated the whole correlation.
    ring_values = np.concatenate((magnitudes[length - ring_half_width :], magnitudes[: ring_half_width + 1]))
    main_lobe_offsets = np.arange(-main_lobe_half_width_lags, main_lobe_half_width_lags + 1)
    # Ring lag congruent to each main-lobe lag (at most one: ring width <= length).
    main_lobe_ring_lags = (peak_lag + main_lobe_offsets + ring_half_width) % length - ring_half_width
    main_lobe_ring_lags = np.unique(main_lobe_ring_lags[main_lobe_ring_lags <= ring_half_width])
    ring_values[main_lobe_ring_lags + ring_half_width] = -np.inf
    candidate_count = ring_values.size - main_lobe_ring_lags.size
    if candidate_count <= 0:
        return 0.0
    sidelobe_count = min(candidate_count, GCC_PHAT_SIDELOBE_COUNT)
    largest = np.partition(ring_values, ring_values.size - sidelobe_count)[ring_values.size - sidelobe_count :]
    sidelobe_mean = float(np.mean(np.sort(largest)[::-1]))
    if sidelobe_mean <= 0.0:
        return 1.0
    return float(np.clip(peak_value / (peak_value + sidelobe_mean), 0.0, 1.0))
