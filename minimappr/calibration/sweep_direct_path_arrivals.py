"""Per-mic direct-path arrival times from a recording of a known exponential sine sweep.

Each sweep is deconvolved into per-mic impulse responses (regularised inverse
filter), and only the first strong arrival is timed. Pink-noise GCC-PHAT in a
room carries reverb bias; the impulse response separates the direct path from
reflections, including reflections louder than the direct path.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks, resample_poly
from scipy.signal.windows import tukey

from minimappr.calibration.heading_calibration_config import BenchSweepStimulus, SweepImpulseResponseConfig

_DECIBEL_FLOOR = 1e-12


@dataclass(frozen=True, slots=True)
class SweepArrivalMeasurement:
    """Direct-path arrival times per sweep, relative to channel 0 (seconds)."""

    per_sweep_arrival_s: NDArray[np.float64]  # (sweeps, channels)
    per_sweep_direct_level_db: NDArray[np.float64]  # (sweeps, channels), rel. loudest channel

    @property
    def sweep_count(self) -> int:
        return int(self.per_sweep_arrival_s.shape[0])

    @property
    def median_arrival_s(self) -> NDArray[np.float64]:
        """Per-channel median over sweeps (NaN when no sweep was found)."""
        if self.sweep_count == 0:
            return np.full(self.per_sweep_arrival_s.shape[1], np.nan)
        return np.median(self.per_sweep_arrival_s, axis=0)

    @property
    def arrival_spread_s(self) -> NDArray[np.float64]:
        """Per-channel standard deviation across sweeps: large spread = unstable direct path."""
        return np.std(self.per_sweep_arrival_s, axis=0)

    @property
    def mean_direct_level_db(self) -> NDArray[np.float64]:
        return np.mean(self.per_sweep_direct_level_db, axis=0)


def exponential_sine_sweep(
    *,
    sample_rate_hz: int,
    duration_seconds: float,
    start_frequency_hz: float,
    end_frequency_hz: float,
    fade_seconds: float,
    amplitude: float,
) -> NDArray[np.float64]:
    """Farina exponential sweep with raised-cosine fades (the stimulus make_sweep.py writes)."""
    times = np.arange(int(duration_seconds * sample_rate_hz)) / sample_rate_hz
    sweep_rate_seconds = duration_seconds / np.log(end_frequency_hz / start_frequency_hz)
    sweep = np.sin(2.0 * np.pi * start_frequency_hz * sweep_rate_seconds * (np.exp(times / sweep_rate_seconds) - 1.0))
    fade_samples = int(fade_seconds * sample_rate_hz)
    window = np.ones_like(sweep)
    if fade_samples > 0:
        ramp = np.hanning(2 * fade_samples)
        window[:fade_samples] = ramp[:fade_samples]
        window[-fade_samples:] = ramp[fade_samples:]
    return sweep * window * amplitude


def _next_power_of_two(value: int) -> int:
    return 1 << int(np.ceil(np.log2(max(value, 1))))


def _reference_at_rate(reference_sweep: NDArray[np.float64], sample_rate_hz: int, config: SweepImpulseResponseConfig):
    if sample_rate_hz == config.reference_sample_rate_hz:
        return np.asarray(reference_sweep, dtype=np.float64)
    return resample_poly(np.asarray(reference_sweep, dtype=np.float64), sample_rate_hz, config.reference_sample_rate_hz)


def locate_sweep_starts(
    audio: NDArray[np.float64],
    reference_sweep: NDArray[np.float64],
    sample_rate_hz: int,
    config: SweepImpulseResponseConfig,
) -> NDArray[np.int64]:
    """Sample indices where each sweep starts (matched filter on the channel sum)."""
    total_length = _next_power_of_two(audio.shape[0] + reference_sweep.shape[0])
    matched = np.fft.irfft(
        np.fft.rfft(audio.sum(axis=1), total_length) * np.conj(np.fft.rfft(reference_sweep, total_length)),
        total_length,
    )[: audio.shape[0]]
    magnitude = np.abs(matched)
    if not np.any(magnitude > 0.0):
        return np.zeros(0, dtype=np.int64)
    peaks, _ = find_peaks(
        magnitude,
        height=config.sweep_detection_threshold_fraction * magnitude.max(),
        distance=max(int(config.minimum_sweep_separation_seconds * sample_rate_hz), 1),
    )
    return peaks.astype(np.int64)


def _parabolic_peak_index(values: NDArray[np.float64]) -> float:
    """Argmax refined by a 3-point parabola, below the upsampled grid's ~2 µs step."""
    peak = int(np.argmax(values))
    if peak == 0 or peak == values.shape[0] - 1:
        return float(peak)
    left, centre, right = values[peak - 1], values[peak], values[peak + 1]
    curvature = left - 2.0 * centre + right
    if curvature >= 0.0:
        return float(peak)
    return peak + 0.5 * (left - right) / curvature


def _quietest_block_rms(channel_magnitude: NDArray[np.float64], block_samples: int) -> float:
    block_count = channel_magnitude.shape[0] // block_samples
    if block_count == 0:
        return float(np.sqrt(np.mean(channel_magnitude**2)))
    blocks = channel_magnitude[: block_count * block_samples].reshape(block_count, block_samples)
    return float(np.sqrt(np.mean(blocks**2, axis=1)).min())


def _first_arrival_index(
    channel_magnitude: NDArray[np.float64],
    noise_floor_block_samples: int,
    peak_search_samples: int,
    config: SweepImpulseResponseConfig,
) -> int | None:
    """Index of a channel's first significant arrival (not its strongest); polarity-blind.

    None when nothing rises above the noise floor (no usable arrival in this sweep).
    """
    noise_floor = _quietest_block_rms(channel_magnitude, noise_floor_block_samples)
    threshold = max(
        config.first_arrival_noise_floor_factor * noise_floor,
        config.first_arrival_minimum_fraction_of_peak * float(channel_magnitude.max()),
    )
    above = np.flatnonzero(channel_magnitude >= threshold)
    if above.shape[0] == 0:
        return None
    crossing = int(above[0])
    return crossing + int(np.argmax(channel_magnitude[crossing : crossing + peak_search_samples]))


def _band_mask(frequencies: NDArray[np.float64], config: SweepImpulseResponseConfig) -> NDArray[np.float64]:
    """Tukey-windowed pass band: low arrival sidelobes, so pre-ringing is not an arrival."""
    in_band = np.flatnonzero(
        (frequencies > config.deconvolution_band_low_hz) & (frequencies < config.deconvolution_band_high_hz)
    )
    mask = np.zeros(frequencies.shape[0], dtype=np.float64)
    mask[in_band] = tukey(in_band.shape[0], config.deconvolution_band_tukey_alpha)
    return mask


def _direct_path_arrivals_for_segment(
    segment: NDArray[np.float64],
    inverse_filter: NDArray[np.complex128],
    sample_rate_hz: int,
    config: SweepImpulseResponseConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """(arrivals rel. ch0 in s, direct levels in dB), or None when a channel has no arrival."""
    segment_length = segment.shape[0]
    upsample = config.upsample_factor
    transfer = np.fft.rfft(segment, segment_length, axis=0) * inverse_filter[:, None]
    # Zero-padding the spectrum interpolates the impulse response onto a finer grid.
    impulse = np.fft.irfft(transfer, segment_length * upsample, axis=0)
    impulse = impulse[: int(config.impulse_response_search_seconds * sample_rate_hz) * upsample]
    # First arrival per channel (a summed envelope lets a reflection whose
    # channels line up in time outweigh a direct path spread across the
    # aperture); the gate centres on their median so the taper never clips an
    # edge channel and one blocked channel cannot drag the gate.
    magnitude = np.abs(impulse)
    noise_floor_block_samples = max(int(config.first_arrival_noise_floor_block_seconds * sample_rate_hz) * upsample, 1)
    peak_search_samples = max(int(config.first_arrival_peak_search_seconds * sample_rate_hz * upsample), 1)
    channel_first_indices = [
        _first_arrival_index(magnitude[:, channel], noise_floor_block_samples, peak_search_samples, config)
        for channel in range(magnitude.shape[1])
    ]
    if any(index is None for index in channel_first_indices):
        return None
    gate_centre = int(np.median(channel_first_indices))
    gate_half_width = int(config.direct_path_gate_half_width_seconds * sample_rate_hz * upsample)
    gate_start = max(gate_centre - gate_half_width, 0)
    gate_end = min(gate_centre + gate_half_width, impulse.shape[0])
    gated = impulse[gate_start:gate_end] * tukey(gate_end - gate_start, config.direct_path_gate_tukey_alpha)[:, None]
    gate_length = gated.shape[0]
    arrivals = np.zeros(gated.shape[1], dtype=np.float64)
    for channel in range(1, gated.shape[1]):
        # Peak lag = how much later channel 0 arrives than this channel.
        correlation = np.correlate(gated[:, 0], gated[:, channel], "full")
        lag = _parabolic_peak_index(correlation) - (gate_length - 1)
        arrivals[channel] = -lag / (upsample * sample_rate_hz)
    levels_db = 20.0 * np.log10(np.abs(gated).max(axis=0) + _DECIBEL_FLOOR)
    return arrivals, levels_db - levels_db.max()


def measure_direct_path_arrivals(
    audio: NDArray[np.float64],
    sample_rate_hz: int,
    reference_sweep: NDArray[np.float64],
    config: SweepImpulseResponseConfig,
) -> SweepArrivalMeasurement:
    """Time each mic's direct arrival for every sweep found in ``audio`` (samples x channels)."""
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 2 or audio.shape[1] < 2:
        raise ValueError("audio must be (samples, channels) with at least two channels")
    sweep = _reference_at_rate(reference_sweep, sample_rate_hz, config)
    segment_length = _next_power_of_two(sweep.shape[0] + int(config.impulse_response_tail_seconds * sample_rate_hz))
    sweep_spectrum = np.fft.rfft(sweep, segment_length)
    frequencies = np.fft.rfftfreq(segment_length, 1.0 / sample_rate_hz)
    band = _band_mask(frequencies, config)
    sweep_power = np.abs(sweep_spectrum) ** 2
    inverse_filter = (
        np.conj(sweep_spectrum) / (sweep_power + config.deconvolution_regularization_fraction * sweep_power.max())
    ) * band
    pre_margin = int(config.pre_sweep_margin_seconds * sample_rate_hz)
    arrivals: list[NDArray[np.float64]] = []
    levels: list[NDArray[np.float64]] = []
    for sweep_start in locate_sweep_starts(audio, sweep, sample_rate_hz, config):
        segment_start = max(int(sweep_start) - pre_margin, 0)
        segment = audio[segment_start : segment_start + segment_length]
        if segment.shape[0] < segment_length:
            continue
        timed = _direct_path_arrivals_for_segment(segment, inverse_filter, sample_rate_hz, config)
        if timed is None:
            continue
        sweep_arrivals, sweep_levels = timed
        arrivals.append(sweep_arrivals)
        levels.append(sweep_levels)
    channels = audio.shape[1]
    return SweepArrivalMeasurement(
        per_sweep_arrival_s=np.asarray(arrivals, dtype=np.float64).reshape(-1, channels),
        per_sweep_direct_level_db=np.asarray(levels, dtype=np.float64).reshape(-1, channels),
    )


def bench_reference_sweep(stimulus: BenchSweepStimulus = BenchSweepStimulus()) -> NDArray[np.float64]:
    """The single reference sweep of the bench stimulus, bit-identical to ``sweep_single.npy``."""
    return exponential_sine_sweep(
        sample_rate_hz=stimulus.sample_rate_hz,
        duration_seconds=stimulus.duration_seconds,
        start_frequency_hz=stimulus.start_frequency_hz,
        end_frequency_hz=stimulus.end_frequency_hz,
        fade_seconds=stimulus.fade_seconds,
        amplitude=stimulus.amplitude,
    )
