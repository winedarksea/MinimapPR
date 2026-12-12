"""Exact ``interp``-times upsampled GCC-PHAT correlation via native-length IFFTs.

``irfft(spectrum, n=interp * n)`` zero-pads the spectrum, so its sample
``j = interp * m + r`` is sample ``m`` of the native-length IFFT of the
spectrum fractionally shifted by ``r / interp`` samples
(``spectrum[k] * exp(2 pi i k r / (interp n))``). Computing the ``interp``
phases as ``n``-point IFFTs and interleaving them gives the same array to
rounding, ~5x faster on a kilometre pair (~1M points: the 4n-point IFFT
falls out of cache).

Why the whole grid and not only a neighbourhood of the native peak: the
pair quality (``gcc_phat_quality.peak_to_sidelobe_quality``) is the mean of
the three largest *upsampled* sidelobes, so a peak-local evaluation would
also have to locate those off-grid sidelobe maxima from native samples
(inexact where the band reaches Nyquist and lobes are ~1 sample wide). An
exact off-grid sample costs O(n) whatever the method (~15 ms per native
centre at a kilometre span, measured), more than one whole extra phase
(~10 ms), so evaluating the top few peak and sidelobe candidates locally
would be both slower and inexact. The polyphase grid has neither the
two-near-equal-peaks hazard nor any quality drift.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

# Twiddle tables are keyed by (n, interp); every pair of one solve shares n,
# and a few sizes cover the windows that alternate in a running process.
_TWIDDLE_CACHE_SIZE = 4


@lru_cache(maxsize=_TWIDDLE_CACHE_SIZE)
def _fractional_shift_twiddles(native_length: int, interp: int) -> tuple[np.ndarray, ...]:
    """``exp(2 pi i k r / (interp n)) / interp`` over the rfft bins, r = 0..interp-1.

    The ``1 / interp`` folds the upsampled IFFT's ``1 / (interp n)`` scale
    into the spectrum (``irfft(n)`` applies the ``1 / n``)."""
    bin_indices = np.arange(native_length // 2 + 1, dtype=np.float64)
    upsampled_length = float(interp * native_length)
    twiddles = tuple(
        np.exp(2j * np.pi * bin_indices * (phase / upsampled_length)) / float(interp) for phase in range(interp)
    )
    for twiddle in twiddles:
        twiddle.setflags(write=False)
    return twiddles


def upsampled_circular_correlation(spectrum: np.ndarray, native_length: int, interp: int) -> np.ndarray:
    """``np.fft.irfft(spectrum, n=interp * native_length)``, computed by polyphase.

    ``spectrum`` is the ``native_length``-point rfft-layout spectrum as the
    upsampling IFFT sees it (for even lengths the caller has already split
    the Nyquist bin across its mirrors, i.e. halved it).
    """
    if interp <= 1:
        return np.fft.irfft(spectrum, n=native_length)
    if spectrum.size != native_length // 2 + 1:
        raise ValueError(f"spectrum has {spectrum.size} bins, expected {native_length // 2 + 1}")
    twiddles = _fractional_shift_twiddles(native_length, interp)
    has_nyquist_bin = native_length % 2 == 0
    # Row m holds upsampled samples interp*m .. interp*m + interp - 1, so the
    # flattened array is already interleaved (no transpose copy).
    interleaved = np.empty((native_length, interp), dtype=np.float64)
    for phase in range(interp):
        shifted = spectrum * twiddles[phase]
        if has_nyquist_bin:
            # In the upsampled spectrum the (halved) Nyquist bin is interior,
            # weighted 2 Re(.) like every other bin; a native irfft weights
            # its Nyquist bin 1 Re(.), so hand it twice the real part.
            shifted[-1] = 2.0 * shifted[-1].real
        interleaved[:, phase] = np.fft.irfft(shifted, n=native_length)
    return interleaved.reshape(-1)
