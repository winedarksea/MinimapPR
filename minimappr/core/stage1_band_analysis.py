"""Python mirror of the Stage 1 band analyzer and gated noise floor
(``minimappr-core/src/stage1/{band_analyzer,noise_floor,configuration_at_sample_rate}.rs``).

Python ingest cannot call ``minimappr-core``, so the sustained narrowband
detector (``core/sustained_narrowband_detector.py``) carries this mirror.
Parity is checked against the live Rust code through the sidecar
``detector-family-oracle`` (``tests/test_sustained_narrowband_detector_parity.py``).

Only the fields the band analyzer and floor read are mirrored. Rounding
follows Rust ``f64::round`` (half away from zero), not Python's banker's
rounding, so derived hop/window lengths agree at every sample rate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

# Rust's `Stage1Configuration` is tuned at the device rate; other rates rescale from it.
STAGE1_BASE_SAMPLE_RATE_HZ = 48_000
# Band edges above this fraction of Nyquist are clamped: the anti-alias
# roll-off makes the top bins unreliable.
STAGE1_USABLE_NYQUIST_FRACTION = 0.95


class Stage1ConfigurationError(ValueError):
    """The configuration has no usable band at the requested sample rate."""


@dataclass(frozen=True, slots=True)
class Stage1BandAnalysisConfiguration:
    """Mirror of the `Stage1Configuration` fields the band analyzer and floor read."""

    input_sample_rate_hz: int
    hop_length_samples: int
    analysis_window_samples: int
    band_count: int
    history_lowest_band_edge_hz: float
    history_highest_band_edge_hz: float
    minimum_band_width_bins: int
    noise_floor_warmup_frames: int
    noise_floor_warmup_smoothing: float
    noise_floor_tracking_smoothing: float
    noise_floor_rise_while_active_smoothing: float
    noise_floor_fall_smoothing: float
    noise_floor_update_gate_db: float


def round_half_away_from_zero(value: float) -> int:
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def configuration_at_sample_rate(
    configuration: Stage1BandAnalysisConfiguration, sample_rate_hz: int
) -> Stage1BandAnalysisConfiguration:
    """Mirror of `Stage1Configuration::at_sample_rate`: same hop and window
    durations, same band edges in Hz, the top edge clamped below Nyquist."""
    if sample_rate_hz <= 0:
        raise Stage1ConfigurationError("sample rate must be > 0")
    scale = sample_rate_hz / configuration.input_sample_rate_hz
    usable_top_hz = STAGE1_USABLE_NYQUIST_FRACTION * sample_rate_hz / 2.0
    highest_edge_hz = min(configuration.history_highest_band_edge_hz, usable_top_hz)
    if configuration.history_lowest_band_edge_hz >= highest_edge_hz:
        raise Stage1ConfigurationError(
            f"lowest band edge {configuration.history_lowest_band_edge_hz} Hz is not below the usable top "
            f"{highest_edge_hz} Hz at {sample_rate_hz} Hz"
        )
    return replace(
        configuration,
        input_sample_rate_hz=int(sample_rate_hz),
        hop_length_samples=max(1, round_half_away_from_zero(configuration.hop_length_samples * scale)),
        analysis_window_samples=max(2, round_half_away_from_zero(configuration.analysis_window_samples * scale)),
        history_highest_band_edge_hz=highest_edge_hz,
    )


@dataclass(frozen=True, slots=True)
class SubBandLayout:
    low_edge_hz: float
    high_edge_hz: float
    first_bin: int
    end_bin: int


def log_spaced_band_layouts(configuration: Stage1BandAnalysisConfiguration) -> list[SubBandLayout]:
    """Mirror of `band_analyzer::log_spaced_band_layouts` (mel-like, never
    narrower than `minimum_band_width_bins`)."""
    bin_width_hz = configuration.input_sample_rate_hz / configuration.analysis_window_samples
    highest_usable_bin = configuration.analysis_window_samples // 2
    edge_ratio = configuration.history_highest_band_edge_hz / configuration.history_lowest_band_edge_hz
    minimum_band_width_hz = configuration.minimum_band_width_bins * bin_width_hz

    def band_edge_hz(edge_index: int) -> float:
        logarithmic_edge = configuration.history_lowest_band_edge_hz * edge_ratio ** (
            edge_index / configuration.band_count
        )
        linear_edge = configuration.history_lowest_band_edge_hz + edge_index * minimum_band_width_hz
        return max(logarithmic_edge, linear_edge)

    layouts = []
    for band_index in range(configuration.band_count):
        low_edge_hz = band_edge_hz(band_index)
        high_edge_hz = band_edge_hz(band_index + 1)
        first_bin = min(math.ceil(low_edge_hz / bin_width_hz), highest_usable_bin)
        end_bin = min(math.ceil(high_edge_hz / bin_width_hz), highest_usable_bin)
        if end_bin <= first_bin:
            centre_bin = round_half_away_from_zero(math.sqrt(low_edge_hz * high_edge_hz) / bin_width_hz)
            first_bin = min(centre_bin, highest_usable_bin - 1)
            end_bin = first_bin + 1
        layouts.append(SubBandLayout(low_edge_hz, high_edge_hz, first_bin, end_bin))
    return layouts


class SubBandEnergyAnalyzer:
    """Mirror of `SubBandEnergyAnalyzer`: per-band share of the frame mean
    square from one Hann-windowed (periodic) FFT. The window and windowed
    frame are float32 as in Rust; the FFT runs in float64 (agreement ~1e-6
    relative, far inside the parity tolerance)."""

    def __init__(self, configuration: Stage1BandAnalysisConfiguration) -> None:
        window_length = configuration.analysis_window_samples
        phase = 2.0 * np.pi * np.arange(window_length) / window_length
        self._hann_window = (0.5 - 0.5 * np.cos(phase)).astype(np.float32)
        window_energy = float(np.sum(self._hann_window.astype(np.float64) ** 2))
        self._energy_normalizer = 2.0 / (window_length * window_energy)
        self.band_layouts = log_spaced_band_layouts(configuration)
        self._first_bins = np.array([layout.first_bin for layout in self.band_layouts])
        self._end_bins = np.array([layout.end_bin for layout in self.band_layouts])

    def band_energies(self, frames: np.ndarray) -> np.ndarray:
        """`frames`: (channels, analysis_window_samples) float32 -> (channels, bands) float64."""
        windowed = np.asarray(frames, dtype=np.float32) * self._hann_window
        bin_power = np.abs(np.fft.rfft(windowed.astype(np.float64), axis=-1)) ** 2
        cumulative_power = np.concatenate(
            [np.zeros((bin_power.shape[0], 1)), np.cumsum(bin_power, axis=-1)], axis=-1
        )
        band_power = cumulative_power[:, self._end_bins] - cumulative_power[:, self._first_bins]
        return band_power * self._energy_normalizer


def energy_ratio_db(numerator_energy, denominator_energy):
    """`10 log10(numerator / denominator)`, safe for zeros (mirror of `noise_floor::energy_ratio_db`)."""
    tiny = np.finfo(np.float64).tiny
    return 10.0 * np.log10(np.maximum(numerator_energy, tiny) / np.maximum(denominator_energy, tiny))


class GatedNoiseFloorTracker:
    """Mirror of `GatedNoiseFloorTracker` (per-band gated EMA; the broadband
    mean-square floor is not mirrored: only noise fill reads it)."""

    def __init__(self, configuration: Stage1BandAnalysisConfiguration) -> None:
        self._configuration = configuration
        self.band_floor_energies = np.zeros(configuration.band_count)
        self.frames_observed = 0

    def update(self, band_energies: np.ndarray) -> None:
        configuration = self._configuration
        if self.frames_observed == 0:
            self.band_floor_energies = np.array(band_energies, dtype=np.float64)
        else:
            if self.frames_observed < configuration.noise_floor_warmup_frames:
                smoothing = np.full(configuration.band_count, configuration.noise_floor_warmup_smoothing)
            else:
                excess_db = energy_ratio_db(band_energies, self.band_floor_energies)
                gate_db = configuration.noise_floor_update_gate_db
                smoothing = np.where(
                    excess_db > gate_db,
                    configuration.noise_floor_rise_while_active_smoothing,
                    np.where(
                        excess_db < -gate_db,
                        configuration.noise_floor_fall_smoothing,
                        configuration.noise_floor_tracking_smoothing,
                    ),
                )
            self.band_floor_energies = self.band_floor_energies + smoothing * (
                band_energies - self.band_floor_energies
            )
        self.frames_observed += 1
