"""Source-separation quality metrics: SI-SDR and BSS-Eval SDR / SIR / SAR, optionally band-limited.

Conventions
- All inputs are 1-D single-channel signals of equal length (no silent truncation).
- A silent estimate or reference raises ``SeparationMetricUndefinedError`` with a ``reason``
  label; ``separation_report`` turns that into a labelled NaN row.
- A component with exactly zero energy in the denominator yields ``+inf`` dB (a perfect
  estimate), never a clamped finite value.
- Band-limited variants apply the same zero-phase Butterworth band-pass to the estimate
  and every reference before measuring, so in-band quality is not masked by out-of-band
  energy (e.g. wind rumble below a 2-8 kHz bird band).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy import signal as scipy_signal

from minimappr.sim.separation.projection_distortion_metrics import (
    GAIN_ONLY_FILTER_LENGTH_TAPS,
    SeparationMetricUndefinedError,
    decompose_estimate,
    require_non_silent,
)

DECIBELS_PER_POWER_DECADE = 10.0

__all__ = [
    "BandLimitConfig",
    "BssEvalMetrics",
    "SeparationMetricConfig",
    "SeparationMetricUndefinedError",
    "apply_zero_phase_band_limit",
    "bss_eval_metrics",
    "energy_ratio_db",
    "scale_invariant_sdr_db",
]


@dataclass(frozen=True)
class BandLimitConfig:
    """Zero-phase Butterworth band-pass applied before measuring.

    ``butterworth_order`` is the designed order; forward-backward filtering squares the
    magnitude response (effective order doubles) and cancels phase.
    """

    low_hz: float = 2000.0
    high_hz: float = 8000.0
    butterworth_order: int = 6

    @property
    def label(self) -> str:
        return f"{self.low_hz:g}-{self.high_hz:g}Hz"


@dataclass(frozen=True)
class SeparationMetricConfig:
    """Metric options.

    - ``distortion_filter_length_taps``: 0 = gain-only projection (strict); 512 reproduces
      BSS Eval v3's allowed time-invariant distortion filter.
    - ``zero_energy_mean_square_floor``: mean square at or below which a signal counts as
      silent. 1e-20 is numerically zero (PCM16 quantisation noise alone is ~8e-11).
    - ``si_sdr_remove_mean``: subtract each signal's mean first (Le Roux et al. 2019 variant).
    - ``band_limit``: optional in-band evaluation.
    """

    distortion_filter_length_taps: int = GAIN_ONLY_FILTER_LENGTH_TAPS
    zero_energy_mean_square_floor: float = 1e-20
    si_sdr_remove_mean: bool = False
    band_limit: BandLimitConfig | None = None

    def with_band(self, band_limit: BandLimitConfig | None) -> SeparationMetricConfig:
        return replace(self, band_limit=band_limit)


@dataclass(frozen=True)
class BssEvalMetrics:
    """BSS-Eval energy ratios in dB plus the tap count the projection used."""

    sdr_db: float
    sir_db: float
    sar_db: float
    filter_taps: int
    silent_interferer_indices: tuple[int, ...] = ()


def energy_ratio_db(numerator: np.ndarray, denominator: np.ndarray) -> float:
    """``10 log10(||numerator||^2 / ||denominator||^2)``; ``+inf`` when the denominator is exactly zero."""
    numerator_energy = float(np.sum(np.square(numerator, dtype=np.float64)))
    denominator_energy = float(np.sum(np.square(denominator, dtype=np.float64)))
    if denominator_energy == 0.0:
        return math.inf
    if numerator_energy == 0.0:
        return -math.inf
    return DECIBELS_PER_POWER_DECADE * math.log10(numerator_energy / denominator_energy)


def apply_zero_phase_band_limit(audio: np.ndarray, sample_rate_hz: int, band: BandLimitConfig) -> np.ndarray:
    """Zero-phase band-pass ``audio`` (last axis is time)."""
    nyquist_hz = sample_rate_hz / 2.0
    if not 0.0 < band.low_hz < band.high_hz < nyquist_hz:
        raise ValueError(
            f"band {band.label} must satisfy 0 < low < high < Nyquist ({nyquist_hz:g} Hz)"
        )
    sections = scipy_signal.butter(
        band.butterworth_order, [band.low_hz, band.high_hz], btype="bandpass", fs=sample_rate_hz, output="sos"
    )
    return scipy_signal.sosfiltfilt(sections, np.asarray(audio, dtype=np.float64), axis=-1)


def _prepare(
    signals: list[np.ndarray], sample_rate_hz: int | None, config: SeparationMetricConfig
) -> list[np.ndarray]:
    prepared = [np.asarray(s, dtype=np.float64) for s in signals]
    for index, array in enumerate(prepared):
        if array.ndim != 1:
            raise ValueError(f"signal {index} must be 1-D (one channel); got shape {array.shape}")
        if array.shape != prepared[0].shape:
            raise ValueError(f"signal {index} length {array.shape[0]} != {prepared[0].shape[0]}")
    if config.band_limit is None:
        return prepared
    if sample_rate_hz is None:
        raise ValueError("a band-limited metric needs sample_rate_hz")
    return [apply_zero_phase_band_limit(array, sample_rate_hz, config.band_limit) for array in prepared]


def scale_invariant_sdr_db(
    estimate: np.ndarray,
    reference: np.ndarray,
    config: SeparationMetricConfig = SeparationMetricConfig(),
    sample_rate_hz: int | None = None,
) -> float:
    """Scale-invariant SDR (Le Roux et al. 2019): ``10 log10(||a s||^2 / ||y - a s||^2)`` with
    ``a = <y, s> / ||s||^2``. Invariant to any non-zero gain applied to the estimate."""
    estimate, reference = _prepare([estimate, reference], sample_rate_hz, config)
    if config.si_sdr_remove_mean:
        estimate = estimate - estimate.mean()
        reference = reference - reference.mean()
    floor = config.zero_energy_mean_square_floor
    require_non_silent(estimate, "estimate", floor)
    require_non_silent(reference, "target_reference", floor)
    optimal_gain = float(np.dot(estimate, reference) / np.dot(reference, reference))
    scaled_target = optimal_gain * reference
    return energy_ratio_db(scaled_target, estimate - scaled_target)


def bss_eval_metrics(
    estimate: np.ndarray,
    target_reference: np.ndarray,
    interferer_references: list[np.ndarray],
    config: SeparationMetricConfig = SeparationMetricConfig(),
    sample_rate_hz: int | None = None,
) -> BssEvalMetrics:
    """BSS-Eval SDR / SIR / SAR of ``estimate`` for ``target_reference`` against interferers.

    With no interferers SIR is ``+inf`` (nothing to leak) and SDR equals SAR. Interferers
    silent after band limiting are excluded and listed in ``silent_interferer_indices``.
    """
    estimate, target_reference, *interferers = _prepare(
        [estimate, target_reference, *interferer_references], sample_rate_hz, config
    )
    parts = decompose_estimate(
        estimate,
        target_reference,
        interferers,
        config.distortion_filter_length_taps,
        config.zero_energy_mean_square_floor,
    )
    target = parts.target_component
    interference = parts.interference_component
    artifact = parts.artifact_component
    return BssEvalMetrics(
        sdr_db=energy_ratio_db(target, interference + artifact),
        sir_db=energy_ratio_db(target, interference),
        sar_db=energy_ratio_db(target + interference, artifact),
        filter_taps=parts.filter_taps,
        silent_interferer_indices=parts.silent_interferer_indices,
    )
