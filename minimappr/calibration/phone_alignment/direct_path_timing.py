"""Absolute start time of one sweep in one channel, from its direct path only.

``sweep_direct_path_arrivals`` times microphones against each other on a wide
band; here one channel is timed against the sample clock on a 0.4-3.2 kHz sweep,
whose impulse response is ~0.7 ms wide, so a ground reflection overlaps the
direct path. The direct path is therefore fitted together with the reflections
that overlap it. Path amplitudes are complex: a phone speaker rotates the phase,
which must not be read as delay.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal.windows import tukey

from minimappr.calibration.phone_alignment.alignment_config import ArrivalTimingConfig
from minimappr.calibration.phone_alignment.app_sweep_waveform import AppSweepSpec
from minimappr.calibration.phone_alignment.sweep_detection import reference_spectrum

_SEGMENT_QUANTUM_SECONDS = 0.01  # whole samples at every rate that is a multiple of 100 Hz


@dataclass(frozen=True, slots=True)
class DirectPathArrival:
    first_sample: float  # fractional sample at which the sweep starts
    std_samples: float
    path_count: int


@dataclass(frozen=True, slots=True)
class _PathFit:
    delays_s: NDArray[np.float64]
    amplitudes: NDArray[np.complex128]
    misfit: NDArray[np.complex128]

    @property
    def misfit_energy(self) -> float:
        return float(np.mean(np.abs(self.misfit) ** 2))


class DirectPathTimer:
    """Times sweeps of one waveform in recordings of one sample rate."""

    def __init__(self, spec: AppSweepSpec, sample_rate_hz: int, config: ArrivalTimingConfig) -> None:
        self._config = config
        self._sample_rate_hz = sample_rate_hz
        self._lead_samples = int(round(config.search_before_seconds * sample_rate_hz))
        span_seconds = (
            config.search_before_seconds
            + config.search_after_seconds
            + spec.duration_s
            + config.segment_padding_seconds
        )
        self._segment_seconds = np.ceil(span_seconds / _SEGMENT_QUANTUM_SECONDS) * _SEGMENT_QUANTUM_SECONDS
        self._segment_samples = int(round(self._segment_seconds * sample_rate_hz))
        frequencies = np.fft.rfftfreq(self._segment_samples, 1.0 / sample_rate_hz)
        self._in_band = np.flatnonzero((frequencies > spec.band_low_hz) & (frequencies < spec.band_high_hz))
        self._frequencies = frequencies[self._in_band]
        reference = reference_spectrum(spec, sample_rate_hz, self._segment_samples)[self._in_band]
        # The 48 kHz DFT sums 48000 samples per second, this one sample_rate_hz.
        reference = reference * (sample_rate_hz / 48_000.0)
        power = np.abs(reference) ** 2
        band = tukey(self._in_band.shape[0], config.band_tukey_alpha)
        self._inverse_filter = (
            np.conj(reference) / (power + config.deconvolution_regularization_fraction * power.max()) * band
        )
        self._pulse_spectrum = self._inverse_filter * reference
        self._pulse_spectrum = self._pulse_spectrum / np.sum(self._pulse_spectrum.real)
        self._inverse_filter = self._inverse_filter / np.sum((self._inverse_filter * reference).real)
        step = 1.0 / config.impulse_response_sample_rate_hz
        self._window_times = np.arange(-config.fit_before_seconds, config.fit_after_seconds + 0.5 * step, step)
        self._window_basis = np.exp(2j * np.pi * np.outer(self._window_times, self._frequencies))
        self._noise_whitening_covariance = self._window_noise_covariance()

    def _window_noise_covariance(self) -> NDArray[np.float64]:
        """Real-stacked covariance of filtered white noise on the window, for unit complex variance."""
        weight = np.abs(self._inverse_filter) ** 2
        weight = weight / weight.sum()
        complex_covariance = (self._window_basis * weight) @ np.conj(self._window_basis.T)
        real, imaginary = 0.5 * complex_covariance.real, 0.5 * complex_covariance.imag
        return np.block([[real, -imaginary], [imaginary, real]])

    def _pulses(self, delays_s: NDArray[np.float64]) -> NDArray[np.complex128]:
        shifted = self._pulse_spectrum[:, None] * np.exp(-2j * np.pi * np.outer(self._frequencies, delays_s))
        return self._window_basis @ shifted

    def _pulse_slopes(self, delays_s: NDArray[np.float64]) -> NDArray[np.complex128]:
        """d(pulse)/d(delay)."""
        spectrum = -2j * np.pi * self._frequencies * self._pulse_spectrum
        return self._window_basis @ (spectrum[:, None] * np.exp(-2j * np.pi * np.outer(self._frequencies, delays_s)))

    def _fit_paths(self, window: NDArray[np.complex128], initial_delays_s: list[float]) -> _PathFit:
        """Gauss-Newton on the delays alone; amplitudes are linear and solved exactly at each step."""

        def evaluate(delays_s: NDArray[np.float64]):
            pulses = self._pulses(delays_s)
            inverse = np.linalg.pinv(pulses)
            amplitudes = inverse @ window
            misfit = window - pulses @ amplitudes
            return pulses, inverse, amplitudes, misfit, float(np.sum(np.abs(misfit) ** 2))

        delays = np.asarray(initial_delays_s, dtype=np.float64)
        pulses, inverse, amplitudes, misfit, cost = evaluate(delays)
        for _ in range(self._config.maximum_fit_iterations):
            slopes = self._pulse_slopes(delays) * amplitudes
            slopes = slopes - pulses @ (inverse @ slopes)
            step = np.linalg.lstsq(
                np.concatenate([slopes.real, slopes.imag]), np.concatenate([misfit.real, misfit.imag]), rcond=1e-6
            )[0]
            improved = False
            for _ in range(self._config.maximum_step_halvings):
                trial = np.clip(delays + step, self._window_times[0], self._window_times[-1])
                evaluated = evaluate(trial)
                if evaluated[-1] < cost:
                    improved = True
                    break
                step = 0.5 * step
            if not improved:
                break
            moved_s = float(np.max(np.abs(trial - delays)))
            delays, (pulses, inverse, amplitudes, misfit, cost) = trial, evaluated
            if moved_s < self._config.delay_convergence_seconds:
                break
        order = np.argsort(delays)
        return _PathFit(delays[order], amplitudes[order], misfit)

    def _direct_delay_std_s(self, fit: _PathFit, direct_index: int, noise_variance: float) -> float:
        """Least-squares error propagation with the window's coloured noise."""
        pulses = self._pulses(fit.delays_s)
        slopes = self._pulse_slopes(fit.delays_s)
        columns = np.concatenate([slopes * fit.amplitudes, pulses, 1j * pulses], axis=1)
        jacobian = np.concatenate([columns.real, columns.imag], axis=0)
        gain = np.linalg.pinv(jacobian)[direct_index]
        return float(np.sqrt(max(gain @ self._noise_whitening_covariance @ gain, 0.0) * noise_variance))

    def time_sweep(self, samples: NDArray[np.float32], approximate_first_sample: float) -> DirectPathArrival | None:
        """None when the recording does not cover the sweep or nothing rises above its noise."""
        config = self._config
        segment_start = int(round(approximate_first_sample)) - self._lead_samples
        if segment_start < 0 or segment_start + self._segment_samples > samples.shape[0]:
            return None
        segment = samples[segment_start : segment_start + self._segment_samples].astype(np.float64)
        response = np.fft.rfft(segment)[self._in_band] * self._inverse_filter
        rate = config.impulse_response_sample_rate_hz
        grid_length = int(round(self._segment_seconds * rate))
        spectrum = np.zeros(grid_length, dtype=np.complex128)
        spectrum[self._in_band] = response
        envelope = np.abs(np.fft.ifft(spectrum) * grid_length)
        search = envelope[: int((config.search_before_seconds + config.search_after_seconds) * rate)]
        peak_value = float(search.max())
        # Quietest quarter of the search span: the span may hold early reflections.
        quarters = np.array_split(search**2, 4)
        noise_variance = min(float(np.mean(quarter)) for quarter in quarters)
        threshold = max(
            config.first_arrival_noise_factor * np.sqrt(noise_variance),
            config.first_arrival_fraction_of_peak * peak_value,
        )
        is_peak = np.r_[False, (search[1:-1] >= search[:-2]) & (search[1:-1] > search[2:]), False]
        candidates = np.flatnonzero(is_peak & (search >= threshold))
        if candidates.size == 0:
            return None
        window_centre_s = float(candidates[0]) / rate
        window = self._window_basis @ (response * np.exp(2j * np.pi * self._frequencies * window_centre_s))
        fit = self._fit_paths(window, [0.0])
        while (
            fit.delays_s.shape[0] < config.maximum_paths
            and fit.misfit_energy > config.misfit_to_noise_ratio_for_extra_path**2 * noise_variance
        ):
            next_delay = float(self._window_times[int(np.argmax(np.abs(fit.misfit)))])
            extended = self._fit_paths(window, [*fit.delays_s, next_delay])
            if extended.misfit_energy > (1.0 - config.minimum_misfit_reduction_fraction) * fit.misfit_energy:
                break
            fit = extended
        magnitude = np.abs(fit.amplitudes)
        direct_index = int(np.flatnonzero(magnitude >= config.first_arrival_fraction_of_peak * magnitude.max())[0])
        std_s = np.hypot(
            self._direct_delay_std_s(fit, direct_index, noise_variance), config.arrival_std_floor_seconds
        )
        first_sample = segment_start + (window_centre_s + fit.delays_s[direct_index]) * self._sample_rate_hz
        return DirectPathArrival(float(first_sample), float(std_s * self._sample_rate_hz), int(fit.delays_s.shape[0]))
