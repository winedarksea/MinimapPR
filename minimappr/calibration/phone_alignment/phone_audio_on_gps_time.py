"""Phone audio resampled onto an exact GPS-time grid at the tetras' sample rate.

Cross-node solves refuse pairs of different sample rates, and a phone's crystal
is tens of ppm off, so its samples are moved to where they belong instead of
relabelled. Nothing is invented: output frames that would need lost, untimed or
unwritten audio are left out of the frame table.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates
from scipy.signal import fftconvolve, firwin, resample_poly

from minimappr.calibration.phone_alignment.alignment_config import MergedBundleConfig, PhoneRecordingConfig
from minimappr.calibration.phone_alignment.capture_breaks import segment_sample_ranges
from minimappr.calibration.phone_alignment.clock_position_solve import PhoneClock
from minimappr.calibration.phone_alignment.prepared_phone import PreparedPhone

_ANTI_ALIAS_TAPS = 129
_ANTI_ALIAS_CUTOFF_OF_OUTPUT_NYQUIST = 0.92
_CLOCK_INVERSION_STEPS = 4  # each step shrinks the error by the rate offset (< 1e-3)


@dataclass(frozen=True, slots=True)
class PhoneAudioOnGpsTime:
    sample_rate_hz: int
    samples: NDArray[np.float32]  # sample n is at the grid start + n / rate
    frame_first_samples: tuple[int, ...]  # frames that hold only real, timed audio
    frame_clock_std_s: tuple[float, ...]  # stated clock error at the start of each
    frame_samples: int
    # Capture samples without a trustworthy time or never written, at the capture's own rate.
    untimed_capture_samples: int


def capture_samples_at_times(clock: PhoneClock, segment: int, times_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Inverse of ``PhoneClock.time_at_sample``."""
    nominal = times_s - clock.offset_s_by_segment[segment]
    for _ in range(_CLOCK_INVERSION_STEPS):
        error = times_s - clock.time_at_sample(nominal * clock.sample_rate_hz, segment)
        nominal = nominal + error
    return nominal * clock.sample_rate_hz


def _written_audio_mask(samples: NDArray[np.float32], minimum_run: int) -> NDArray[np.bool_]:
    """False inside long runs of exact zero: the app's WAV writer pads lost blocks with zeros."""
    is_zero = np.concatenate([[False], samples == 0.0, [False]])
    edges = np.flatnonzero(np.diff(is_zero.astype(np.int8)))
    written = np.ones(samples.shape[0], dtype=bool)
    for start, end in zip(edges[0::2], edges[1::2]):
        if end - start >= minimum_run:
            written[start:end] = False
    return written


def _interpolate(samples: NDArray[np.float32], positions: NDArray[np.float64], config: MergedBundleConfig):
    """Band-limited interpolation: oversample, then cubic spline between the dense samples."""
    margin = config.interpolation_margin_samples
    first = max(int(np.floor(positions[0])) - margin, 0)
    end = min(int(np.ceil(positions[-1])) + margin, samples.shape[0])
    dense = resample_poly(samples[first:end].astype(np.float64), config.interpolation_oversampling, 1)
    return map_coordinates(dense, [(positions - first) * config.interpolation_oversampling], order=3, mode="nearest")


def phone_audio_on_gps_time(
    phone: PreparedPhone,
    clock: PhoneClock,
    *,
    grid_start_s: float,
    grid_samples: int,
    sample_rate_hz: int,
    config: MergedBundleConfig,
    recording_config: PhoneRecordingConfig,
) -> PhoneAudioOnGpsTime:
    source = phone.run.samples
    source_rate = phone.run.sample_rate_hz
    written = _written_audio_mask(source, int(recording_config.missing_audio_zero_run_seconds * source_rate))
    if sample_rate_hz < source_rate:
        cutoff_hz = _ANTI_ALIAS_CUTOFF_OF_OUTPUT_NYQUIST * sample_rate_hz / 2.0
        source = fftconvolve(source, firwin(_ANTI_ALIAS_TAPS, cutoff_hz, fs=source_rate), mode="same")
    output = np.zeros(grid_samples, dtype=np.float32)
    filled = np.zeros(grid_samples, dtype=bool)
    frame_samples = int(round(config.output_frame_seconds * sample_rate_hz))
    frame_clock_std_s: dict[int, float] = {}
    timed_capture_samples = 0
    written_before = np.concatenate([[0], np.cumsum(written)])
    chunk = int(config.interpolation_chunk_seconds * sample_rate_hz)
    for segment, (first, end) in enumerate(segment_sample_ranges(phone.breaks, source.shape[0])):
        if segment not in clock.offset_s_by_segment or end - first < 2:
            continue
        timed_capture_samples += int(written_before[end] - written_before[first])
        start_s, stop_s = (float(clock.time_at_sample(edge, segment)) for edge in (first, end - 1))
        grid_first = max(int(np.ceil((start_s - grid_start_s) * sample_rate_hz)), 0)
        grid_end = min(int(np.floor((stop_s - grid_start_s) * sample_rate_hz)) + 1, grid_samples)
        for chunk_first in range(grid_first, grid_end, chunk):
            index = np.arange(chunk_first, min(chunk_first + chunk, grid_end))
            positions = capture_samples_at_times(clock, segment, grid_start_s + index / sample_rate_hz)
            for place in np.flatnonzero(index % frame_samples == 0):
                frame_clock_std_s[int(index[place])] = clock.std_at_sample(float(positions[place]), segment)
            output[index] = _interpolate(source[first:end], positions - first, config)
            low = np.clip(np.floor(positions).astype(np.int64), 0, written.shape[0] - 1)
            high = np.clip(low + 1, 0, written.shape[0] - 1)
            filled[index] = (written_before[high + 1] - written_before[low]) == high + 1 - low
    output[~filled] = 0.0
    frames = tuple(
        start for start in range(0, grid_samples - frame_samples + 1, frame_samples) if filled[start : start + frame_samples].all()
    )
    return PhoneAudioOnGpsTime(
        sample_rate_hz=sample_rate_hz,
        samples=output,
        frame_first_samples=frames,
        frame_clock_std_s=tuple(frame_clock_std_s[first] for first in frames),
        frame_samples=frame_samples,
        untimed_capture_samples=source.shape[0] - timed_capture_samples,
    )
