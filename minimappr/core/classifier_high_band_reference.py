"""Reference-microphone high band for classifier renders (BEAMFORMED_RENDER_CONTRACT.md §2a).

Above the spatial alias cutoff a delay-and-sum beam cannot focus, and the plain
channel mean comb-filters: at those wavelengths the mics hear the source with
large relative phase, so the mean partially cancels high bird song. A single
microphone has no comb. These helpers pick that microphone deterministically
and build the non-steered complement of the band-split render from it.

Mirrored in Rust by ``minimappr-ingest-sidecar/src/birdnet_render/high_band_reference.rs``;
``tests/fixtures/classifier_high_band_reference_parity_cases.json`` pins both.

Reference choice:

- Steered render: the microphone nearest the steer position (steering delay 0).
  The steered band is phase-aligned to exactly that microphone's arrival time,
  so the crossover blends two in-phase signals and stays seamless. Geometry
  only, so f32 Rust and f64 Python pick the same channel (an SNR/level pick
  would flip between languages on a 5 cm array where channel levels are
  near-equal). Unit gain: for a coherent source the aligned mean and one mic
  have the same amplitude, so no level matching is needed.
- Unsteered render (continuous scan / no localization): no direction exists, so
  the channel with the most energy above the crossover is used (the least
  shadowed mic for the high band; full-band RMS would pick the windiest mic).
  Without a common time base, the mean is coherent for every direction only
  below ``c / (4·max_baseline)`` (max inter-mic phase ≤ π/2), i.e. half the
  alias cutoff, so the unsteered crossover sits there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from minimappr.spatial_audio.geometry import alias_cutoff_from_positions
from minimappr.core.sound_speed import LEGACY_FIXED_SOUND_SPEED_MPS

# Delays within this of the minimum count as tied "nearest"; the lowest channel
# index wins. 1 µs ≈ 0.34 mm of path, physically irrelevant, and above the f32
# delay quantisation (~0.24 µs) at kilometre steer ranges so Rust agrees.
REFERENCE_MIC_DELAY_TIE_TOLERANCE_S = 1e-6
# Channels within this relative high-band energy of the loudest count as tied.
UNSTEERED_REFERENCE_ENERGY_TIE_RELATIVE_TOLERANCE = 1e-3


def select_steered_reference_channel(steering_delays_s: np.ndarray) -> int:
    """Index of the microphone nearest the steer position (lowest index on ties)."""
    delays = np.asarray(steering_delays_s, dtype=np.float64)
    minimum_delay_s = float(np.min(delays))
    tied = np.flatnonzero(delays <= minimum_delay_s + REFERENCE_MIC_DELAY_TIE_TOLERANCE_S)
    return int(tied[0])


def select_unsteered_reference_channel(
    spectra: np.ndarray,
    freqs: np.ndarray,
    high_band_start_hz: float,
) -> int:
    """Index of the channel with the most energy at or above ``high_band_start_hz``."""
    high_band = np.asarray(freqs) >= high_band_start_hz
    energies = np.sum(np.abs(np.asarray(spectra)[:, high_band]) ** 2, axis=1)
    loudest_energy = float(np.max(energies))
    tied = np.flatnonzero(
        energies >= loudest_energy * (1.0 - UNSTEERED_REFERENCE_ENERGY_TIE_RELATIVE_TOLERANCE)
    )
    return int(tied[0])


def raised_cosine_rising_weights(freqs: np.ndarray, center_hz: float, width_hz: float) -> np.ndarray:
    """r(f) rising 0→1 across ``center_hz ± width_hz/2`` (contract §3 ramp shape)."""
    f = np.asarray(freqs, dtype=np.float64)
    start_hz = center_hz - width_hz / 2.0
    end_hz = center_hz + width_hz / 2.0
    if end_hz <= start_hz:
        return (f >= center_hz).astype(np.float64)
    x = np.clip((f - start_hz) / (end_hz - start_hz), 0.0, 1.0)
    return 0.5 * (1.0 - np.cos(np.pi * x))


def steered_render_complement_spectrum(
    omni_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
    freqs: np.ndarray,
    *,
    highpass_hz: float,
    low_crossover_width_hz: float,
) -> np.ndarray:
    """Non-steered part of the band-split render: omni mean below the highpass,
    reference mic above it.

    The switch reuses the steered band's low ramp, so it only matters where the
    steered weight is < 1: below the highpass (mean keeps low rumble, where it
    is coherent) and across/above the alias crossover (reference mic).
    """
    reference_weight = raised_cosine_rising_weights(freqs, highpass_hz, low_crossover_width_hz)
    return (1.0 - reference_weight) * omni_spectrum + reference_weight * reference_spectrum


@dataclass(slots=True)
class UnsteeredBandSplitRenderConfig:
    """Crossover for the unsteered (no localization) classifier render."""

    crossover_fraction_of_alias_cutoff: float = 0.5
    crossover_width_min_hz: float = 400.0
    crossover_width_fraction: float = 0.15
    sound_speed_mps: float = LEGACY_FIXED_SOUND_SPEED_MPS


@dataclass(slots=True)
class UnsteeredBandSplitRender:
    samples: np.ndarray
    reference_channel_index: int
    crossover_hz: float
    alias_cutoff_hz: float


def render_unsteered_band_split(
    channels: np.ndarray,
    mic_positions_m: np.ndarray,
    sample_rate_hz: int,
    config: UnsteeredBandSplitRenderConfig | None = None,
) -> UnsteeredBandSplitRender:
    """Channel mean below the unsteered crossover, reference mic above it.

    ``channels`` is (M, N) in the same order as ``mic_positions_m`` (M, 3).
    """
    cfg = config or UnsteeredBandSplitRenderConfig()
    x = np.asarray(channels, dtype=np.float64)
    positions = np.asarray(mic_positions_m, dtype=np.float64)
    alias_cutoff_hz = alias_cutoff_from_positions(positions, cfg.sound_speed_mps)
    crossover_hz = cfg.crossover_fraction_of_alias_cutoff * alias_cutoff_hz
    n_channels, n_samples = x.shape
    if n_channels == 1 or n_samples == 0:
        return UnsteeredBandSplitRender(
            samples=x[0].astype(np.float32) if n_channels else np.zeros(0, dtype=np.float32),
            reference_channel_index=0,
            crossover_hz=crossover_hz,
            alias_cutoff_hz=alias_cutoff_hz,
        )

    spectra = np.fft.rfft(x, axis=1)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate_hz)
    reference_index = select_unsteered_reference_channel(spectra, freqs, crossover_hz)
    crossover_width_hz = max(cfg.crossover_width_min_hz, cfg.crossover_width_fraction * crossover_hz)
    reference_weight = raised_cosine_rising_weights(freqs, crossover_hz, crossover_width_hz)
    blended = (1.0 - reference_weight) * np.mean(spectra, axis=0) + reference_weight * spectra[reference_index]
    return UnsteeredBandSplitRender(
        samples=np.fft.irfft(blended, n=n_samples).astype(np.float32),
        reference_channel_index=reference_index,
        crossover_hz=crossover_hz,
        alias_cutoff_hz=alias_cutoff_hz,
    )


__all__ = [
    "REFERENCE_MIC_DELAY_TIE_TOLERANCE_S",
    "UNSTEERED_REFERENCE_ENERGY_TIE_RELATIVE_TOLERANCE",
    "UnsteeredBandSplitRender",
    "UnsteeredBandSplitRenderConfig",
    "raised_cosine_rising_weights",
    "render_unsteered_band_split",
    "select_steered_reference_channel",
    "select_unsteered_reference_channel",
    "steered_render_complement_spectrum",
]
