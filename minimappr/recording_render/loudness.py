"""ITU-R BS.1770-4 loudness and peak measurement.

Two tiers live here:

* ``_measure_loudness``: the legacy whole-array approximation (absolute gate
  only, linear-interpolated "peak") used by the first-order IAMF path. Kept
  unchanged until that path is retired.
* ``StreamingIntegratedLoudnessMeter`` / ``StreamingTruePeakMeter``: blockwise
  meters for long third-order mixdowns. Filter state is carried across blocks,
  so feeding a 30-minute mix in pieces gives the same result as one call while
  memory stays bounded. Integrated loudness uses both BS.1770-4 gates (absolute
  -70 LKFS, relative -10 LU); true peak uses a polyphase oversampling FIR.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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

    (shelf_b, shelf_a), (highpass_b, highpass_a) = k_weighting_filter_coefficients(sr)
    stage1 = lfilter(shelf_b, shelf_a, sig)
    return lfilter(highpass_b, highpass_a, stage1)


def k_weighting_filter_coefficients(
    sample_rate_hz: int,
) -> tuple[tuple[list[float], list[float]], tuple[list[float], list[float]]]:
    """BS.1770-4 pre-filter (high shelf) and RLB high-pass biquads at ``sample_rate_hz``.

    The spec tabulates 48 kHz coefficients; these analogue-prototype parameters
    reproduce them at 48 kHz and extend to other rates.
    """
    Vh = 1.58489319
    Vb = 1.25892541
    f0 = 1681.97441
    Q = 0.7071752
    K = math.tan(math.pi * f0 / sample_rate_hz)
    b0 = (Vh + Vb * K / Q + K ** 2) / (1 + K / Q + K ** 2)
    b1 = 2 * (K ** 2 - Vh) / (1 + K / Q + K ** 2)
    b2 = (Vh - Vb * K / Q + K ** 2) / (1 + K / Q + K ** 2)
    a1 = 2 * (K ** 2 - 1) / (1 + K / Q + K ** 2)
    a2 = (1 - K / Q + K ** 2) / (1 + K / Q + K ** 2)

    f0_hp = 38.13547
    Q_hp = 0.5003270
    K2 = math.tan(math.pi * f0_hp / sample_rate_hz)
    b0h = 1.0 / (1 + K2 / Q_hp + K2 ** 2)
    a1h = 2 * (K2 ** 2 - 1) * b0h
    a2h = (1 - K2 / Q_hp + K2 ** 2) * b0h
    # BS.1770-4 tabulates the RLB high-pass numerator as exactly [1, -2, 1] (unnormalised).
    return ([b0, b1, b2], [1.0, a1, a2]), ([1.0, -2.0, 1.0], [1.0, a1h, a2h])


@dataclass(frozen=True, slots=True)
class LoudnessMeterConfig:
    """BS.1770-4 constants (spec values, not tuning knobs).

    gating_block_seconds / gating_step_seconds: 400 ms blocks, 75 % overlap.
    true_peak_oversampling_factor: 4x is the BS.1770-4 Annex 2 minimum at 48 kHz;
        1 measures sample peak only (reported as such by the caller).
    true_peak_filter_taps_per_phase: 12 taps per phase (48 taps at 4x), the
        Annex 2 reference length.
    """

    gating_block_seconds: float = 0.4
    gating_step_seconds: float = 0.1
    absolute_gate_lkfs: float = -70.0
    relative_gate_lu: float = -10.0
    loudness_offset_db: float = -0.691
    true_peak_oversampling_factor: int = 4
    true_peak_filter_taps_per_phase: int = 12


DEFAULT_LOUDNESS_METER_CONFIG = LoudnessMeterConfig()
_SILENCE_DB = -math.inf


class StreamingIntegratedLoudnessMeter:
    """Gated integrated loudness of a (channels, n) signal fed block by block.

    ``channel_weights`` are the BS.1770 per-channel weights G_i (1.0 for a
    single omni/W channel). Sub-block energies (100 ms) are kept, so memory is
    18 000 floats per 30 minutes.
    """

    def __init__(
        self,
        sample_rate_hz: int,
        channel_weights: tuple[float, ...],
        config: LoudnessMeterConfig = DEFAULT_LOUDNESS_METER_CONFIG,
    ) -> None:
        from scipy.signal import lfilter_zi

        if sample_rate_hz <= 0 or not channel_weights:
            raise ValueError("sample_rate_hz must be positive and channel_weights non-empty")
        self._config = config
        self._weights = np.asarray(channel_weights, dtype=np.float64)
        self._filters = k_weighting_filter_coefficients(sample_rate_hz)
        channel_count = self._weights.shape[0]
        self._filter_states = [
            np.zeros((channel_count, len(lfilter_zi(b, a)))) for b, a in self._filters
        ]
        self._step_samples = int(round(config.gating_step_seconds * sample_rate_hz))
        self._steps_per_block = int(round(config.gating_block_seconds / config.gating_step_seconds))
        self._pending_weighted_squares = np.zeros(0, dtype=np.float64)
        self._step_energy_sums: list[float] = []

    def feed(self, channels_first: NDArray[np.floating]) -> None:
        from scipy.signal import lfilter

        signal = np.asarray(channels_first, dtype=np.float64)
        if signal.ndim != 2 or signal.shape[0] != self._weights.shape[0]:
            raise ValueError(f"expected ({self._weights.shape[0]}, n) samples, got {signal.shape}")
        for stage, (b, a) in enumerate(self._filters):
            signal, self._filter_states[stage] = lfilter(b, a, signal, axis=-1, zi=self._filter_states[stage])
        weighted_squares = self._weights @ (signal * signal)
        pending = np.concatenate([self._pending_weighted_squares, weighted_squares])
        complete_steps = pending.shape[0] // self._step_samples
        used = complete_steps * self._step_samples
        if complete_steps:
            self._step_energy_sums.extend(pending[:used].reshape(complete_steps, self._step_samples).sum(axis=1))
        self._pending_weighted_squares = pending[used:]

    def gating_block_mean_squares(self) -> NDArray[np.float64]:
        steps = np.asarray(self._step_energy_sums, dtype=np.float64)
        block_count = steps.shape[0] - self._steps_per_block + 1
        if block_count <= 0:
            return np.zeros(0, dtype=np.float64)
        cumulative = np.concatenate([[0.0], np.cumsum(steps)])
        block_sums = cumulative[self._steps_per_block :] - cumulative[:block_count]
        return block_sums / (self._steps_per_block * self._step_samples)

    def integrated_loudness(self) -> tuple[float, int]:
        """(integrated LKFS, gated block count); ``-inf`` with 0 blocks when nothing passes the gates."""
        offset = self._config.loudness_offset_db
        blocks = self.gating_block_mean_squares()
        absolute_threshold = 10.0 ** ((self._config.absolute_gate_lkfs - offset) / 10.0)
        above_absolute = blocks[blocks > absolute_threshold]
        if above_absolute.shape[0] == 0:
            return _SILENCE_DB, 0
        relative_threshold = float(np.mean(above_absolute)) * 10.0 ** (self._config.relative_gate_lu / 10.0)
        gated = above_absolute[above_absolute > relative_threshold]
        return float(offset + 10.0 * math.log10(float(np.mean(gated)))), int(gated.shape[0])


class StreamingTruePeakMeter:
    """Per-channel true peak (oversampled |x|) fed block by block.

    Each block is interpolated with ``upfirdn`` (C polyphase, multichannel) after
    prepending the previous block's last ``taps_per_phase`` samples, so every
    oversampled output across a block boundary is computed from real history
    and only fully-supported outputs are kept.
    """

    def __init__(self, channel_count: int, config: LoudnessMeterConfig = DEFAULT_LOUDNESS_METER_CONFIG) -> None:
        from scipy.signal import firwin

        if channel_count <= 0 or config.true_peak_oversampling_factor < 1:
            raise ValueError("channel_count and true_peak_oversampling_factor must be positive")
        self._channel_count = channel_count
        self._oversampling = int(config.true_peak_oversampling_factor)
        self._peaks = np.zeros(channel_count, dtype=np.float64)
        taps_per_phase = int(config.true_peak_filter_taps_per_phase)
        self._interpolation_filter = (
            firwin(self._oversampling * taps_per_phase, 1.0 / self._oversampling) * self._oversampling
            if self._oversampling > 1
            else None
        )
        # Silence before the first sample is real signal history, so start from zeros.
        self._history = np.zeros((channel_count, taps_per_phase), dtype=np.float64)

    @property
    def oversampling_factor(self) -> int:
        return self._oversampling

    def feed(self, channels_first: NDArray[np.floating]) -> None:
        from scipy.signal import upfirdn

        signal = np.asarray(channels_first, dtype=np.float64)
        if signal.ndim != 2 or signal.shape[0] != self._channel_count:
            raise ValueError(f"expected ({self._channel_count}, n) samples, got {signal.shape}")
        if signal.shape[1] == 0:
            return
        self._peaks = np.maximum(self._peaks, np.max(np.abs(signal), axis=1))
        if self._interpolation_filter is None:
            return
        extended = np.concatenate([self._history, signal], axis=1)
        interpolated = upfirdn(self._interpolation_filter, extended, up=self._oversampling, axis=-1)
        first_supported = self._interpolation_filter.shape[0] - 1
        last_supported = (extended.shape[1] - 1) * self._oversampling
        supported = interpolated[:, first_supported : last_supported + 1]
        self._peaks = np.maximum(self._peaks, np.max(np.abs(supported), axis=1))
        self._history = extended[:, -self._history.shape[1] :]

    def per_channel_peak_linear(self) -> NDArray[np.float64]:
        return self._peaks.copy()

    def peak_dbfs(self) -> float:
        peak = float(np.max(self._peaks))
        return 20.0 * math.log10(peak) if peak > 0.0 else _SILENCE_DB
