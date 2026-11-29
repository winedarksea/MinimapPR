"""Simplified ITU-R BS.1770-4 integrated loudness and true peak for IAMF metadata."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from minimappr.recording_render.render_types import LoudnessMeasurement


def _measure_loudness(signal: NDArray, sample_rate_hz: int) -> LoudnessMeasurement:
    """Simplified BS.1770-4 integrated loudness and true peak.

    Uses K-weighting (two-stage filter chain) and a 400 ms gating window.
    Full broadcast-grade accuracy is not required here; results within ±1 LU
    of the spec are sufficient for IAMF metadata.
    """
    sig = np.asarray(signal, dtype=np.float64)

    sig_kw = _k_weight(sig, sample_rate_hz)

    block_len = max(1, int(0.4 * sample_rate_hz))
    hop = max(1, block_len // 4)
    n = len(sig_kw)
    mean_sq_blocks = []
    for start in range(0, n, hop):
        blk = sig_kw[start : start + block_len]
        if len(blk) == 0:
            continue
        ms = float(np.mean(blk ** 2))
        mean_sq_blocks.append(ms)

    if not mean_sq_blocks:
        return LoudnessMeasurement(integrated_lufs=-120.0, true_peak_dbfs=-120.0)

    abs_thresh_ms = 10 ** ((-70.0 - 0.691) / 10.0)
    gated = [ms for ms in mean_sq_blocks if ms > abs_thresh_ms]
    if not gated:
        gated = mean_sq_blocks

    integrated_ms = np.mean(gated)
    if integrated_ms <= 1e-12:
        lufs = -120.0
    else:
        lufs = float(-0.691 + 10.0 * math.log10(integrated_ms))

    true_peak_linear = float(np.max(np.abs(np.interp(
        np.linspace(0, len(sig) - 1, len(sig) * 4),
        np.arange(len(sig)),
        sig,
    ))))
    true_peak_dbfs = float(20.0 * math.log10(max(true_peak_linear, 1e-12)))

    return LoudnessMeasurement(integrated_lufs=lufs, true_peak_dbfs=true_peak_dbfs)


def _k_weight(sig: NDArray[np.float64], sr: int) -> NDArray[np.float64]:
    """Apply ITU-R BS.1770-4 K-weighting (two-stage filter, coefficients spec-derived)."""
    from scipy.signal import lfilter

    Vh = 1.58489319
    Vb = 1.25892541
    f0 = 1681.97441
    Q = 0.7071752
    K = math.tan(math.pi * f0 / sr)
    b0 = (Vh + Vb * K / Q + K ** 2) / (1 + K / Q + K ** 2)
    b1 = 2 * (K ** 2 - Vh) / (1 + K / Q + K ** 2)
    b2 = (Vh - Vb * K / Q + K ** 2) / (1 + K / Q + K ** 2)
    a1 = 2 * (K ** 2 - 1) / (1 + K / Q + K ** 2)
    a2 = (1 - K / Q + K ** 2) / (1 + K / Q + K ** 2)
    stage1 = lfilter([b0, b1, b2], [1.0, a1, a2], sig)

    f0_hp = 38.13547
    Q_hp = 0.5003270
    K2 = math.tan(math.pi * f0_hp / sr)
    b0h = 1.0 / (1 + K2 / Q_hp + K2 ** 2)
    a1h = 2 * (K2 ** 2 - 1) * b0h
    a2h = (1 - K2 / Q_hp + K2 ** 2) * b0h
    stage2 = lfilter([b0h, -2 * b0h, b0h], [1.0, a1h, a2h], stage1)

    return stage2
