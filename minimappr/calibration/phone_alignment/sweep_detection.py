"""Coarse search for sweeps in one recording, judged against the local noise."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import find_peaks
from scipy.stats import chi2

from minimappr.calibration.phone_alignment.alignment_config import SweepDetectionConfig
from minimappr.calibration.phone_alignment.app_sweep_waveform import APP_SAMPLE_RATE_HZ, AppSweepSpec, app_sweep_samples


@dataclass(frozen=True, slots=True)
class CoarseDetection:
    first_sample: float  # where the sweep starts, to about a millisecond
    peak_to_noise: float


def reference_spectrum(spec: AppSweepSpec, sample_rate_hz: int, fft_length: int) -> NDArray[np.complex128]:
    """The sweep's spectrum on the bins of an ``fft_length`` transform at ``sample_rate_hz``.

    Evaluated from the 48 kHz samples the phone plays, so no resampling filter
    can shift it in time. Bins above the sweep's own Nyquist are zero.
    """
    samples = app_sweep_samples(spec).astype(np.float64)
    frequencies = np.fft.rfftfreq(fft_length, 1.0 / sample_rate_hz)
    dense_length = next_fast_len(16 * samples.shape[0])
    dense = np.fft.rfft(samples, dense_length)
    dense_frequencies = np.fft.rfftfreq(dense_length, 1.0 / APP_SAMPLE_RATE_HZ)
    # Interpolated with the sweep's mid-point delay removed, where the spectrum is smooth.
    middle_seconds = 0.5 * samples.shape[0] / APP_SAMPLE_RATE_HZ
    centred = dense * np.exp(2j * np.pi * dense_frequencies * middle_seconds)
    interpolated = np.interp(frequencies, dense_frequencies, centred.real, right=0.0) + 1j * np.interp(
        frequencies, dense_frequencies, centred.imag, right=0.0
    )
    return interpolated * np.exp(-2j * np.pi * frequencies * middle_seconds)


def _matched_filter_energy(
    channels: NDArray[np.float32], sample_rate_hz: int, spec: AppSweepSpec, config: SweepDetectionConfig
) -> NDArray[np.float64]:
    """Mean over channels of the squared filter output (overlap-save)."""
    sweep_samples = int(np.ceil(spec.duration_s * sample_rate_hz)) + 1
    # At least half of each block must be output, or a long sweep would leave none.
    block = max(config.fft_block_samples, next_fast_len(2 * sweep_samples))
    hop = block - sweep_samples
    spectrum = reference_spectrum(spec, sample_rate_hz, block)
    frequencies = np.fft.rfftfreq(block, 1.0 / sample_rate_hz)
    in_band = (frequencies >= spec.band_low_hz) & (frequencies <= spec.band_high_hz)
    # An even band keeps low-frequency wind noise from dominating. A hyperbolic
    # sweep's spectrum falls as 1/f, so f evens it out (a linear one is even
    # already). Dividing by the magnitude would not do: it has nulls where the up
    # and down halves cancel, and the filter then rings for half a second around
    # every loud sweep.
    evening = np.ones_like(frequencies) if spec.kind == "lfm" else frequencies
    response = np.where(in_band, np.conj(spectrum) * evening, 0.0).astype(np.complex64)
    total = channels.shape[1]
    energy = np.zeros(total, dtype=np.float64)
    for start in range(0, total, hop):
        for channel in channels:
            output = irfft(rfft(channel[start : start + block], block) * response, block)
            stop = min(hop, total - start)
            energy[start : start + stop] += output[:stop].astype(np.float64) ** 2
    return energy / channels.shape[0]


def _without_side_lobes(
    peaks: NDArray[np.int64], amplitudes: NDArray[np.float64], sweep_samples: float, side_lobe_fraction: float
) -> NDArray[np.int64]:
    """Peaks that a louder sweep nearby cannot have caused.

    Far above the noise a sweep's side lobes, up to one sweep length either
    side, pass the noise threshold; the leading ones would pass for an earlier
    direct sound.
    """
    kept = [
        amplitude >= side_lobe_fraction * amplitudes[np.abs(peaks - peak) <= sweep_samples].max()
        for peak, amplitude in zip(peaks, amplitudes, strict=True)
    ]
    return peaks[np.asarray(kept, dtype=bool)]


def detect_sweeps(
    channels: NDArray[np.float32], sample_rate_hz: int, spec: AppSweepSpec, config: SweepDetectionConfig
) -> list[CoarseDetection]:
    """Every sweep-like sound in a (channels, samples) recording, faint ones included."""
    if channels.shape[1] == 0:
        return []
    energy = _matched_filter_energy(channels, sample_rate_hz, spec, config)
    block_samples = max(int(config.noise_block_seconds * sample_rate_hz), 1)
    # Past ``whole_sweeps`` the recording ends inside the sweep and the filter output
    # fades: a floor taken there would turn plain noise into sweeps, so the last
    # block with whole sweeps reaches to the end.
    whole_sweeps = max(energy.shape[0] - int(spec.duration_s * sample_rate_hz), 1)
    block_starts = np.arange(max(whole_sweeps // block_samples, 1)) * block_samples
    block_ends = np.append(block_starts[1:], whole_sweeps)
    # The median ignores the sweeps themselves; the chi-square ratio turns it into a mean.
    median_to_mean = chi2.median(channels.shape[0]) / channels.shape[0]
    noise = np.asarray(
        [np.median(energy[start:end]) for start, end in zip(block_starts, block_ends, strict=True)]
    ) / median_to_mean
    positive = noise[noise > 0.0]
    if positive.size == 0:
        return []
    # A block of digital silence has no noise floor of its own.
    noise = np.where(noise > 0.0, noise, np.median(positive))
    ratio = np.sqrt(energy / np.repeat(noise, np.diff(block_starts, append=energy.shape[0])))
    peaks, _ = find_peaks(
        ratio,
        height=config.minimum_peak_to_noise_ratio,
        distance=max(int(config.minimum_separation_seconds * sample_rate_hz), 1),
    )
    peaks = _without_side_lobes(
        peaks, np.sqrt(energy[peaks]), spec.duration_s * sample_rate_hz, config.side_lobe_fraction_of_peak
    )
    return [CoarseDetection(float(peak), float(ratio[peak])) for peak in peaks]
