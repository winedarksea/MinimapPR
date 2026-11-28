"""Synthetic noise backgrounds shared by the faint-call admission sweep and the
long-range ladder gate (moved from ``tests/faint_admission_sweep_fixtures.py``,
which still re-exports every name).

``quiet`` is MEMS self-noise (steady). ``rain`` is a louder steady floor plus
independent per-microphone raindrop clicks: impulsive and fluctuating, the
hard case for any trigger that looks at short blocks or the strongest channel.
``docs/faint_call_admission_results.md`` (77 false triggers/h in rain) was
measured on exactly these models, so gates that reuse that number must reuse
them too. Levels are linear full-scale amplitudes (what the server decodes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

DEFAULT_SAMPLE_RATE_HZ = 48_000


@dataclass(frozen=True)
class Background:
    name: str
    broadband_noise_rms: float
    raindrop_rate_per_second: float = 0.0
    raindrop_median_amplitude: float = 0.0
    raindrop_amplitude_log_sigma: float = 0.0
    raindrop_decay_seconds: float = 0.0
    seed: int = 0


QUIET_BACKGROUND = Background(name="quiet", broadband_noise_rms=2.5e-5, seed=41)
# Steady floor at a normal site's level plus ~150 raindrop clicks/s per microphone.
RAIN_BACKGROUND = Background(
    name="rain",
    broadband_noise_rms=1.0e-4,
    raindrop_rate_per_second=150.0,
    raindrop_median_amplitude=3.5e-4,
    raindrop_amplitude_log_sigma=0.6,
    raindrop_decay_seconds=0.0015,
    seed=43,
)
BACKGROUNDS = (QUIET_BACKGROUND, RAIN_BACKGROUND)


def render_background(
    background: Background,
    channel_count: int,
    sample_count: int,
    rng: np.random.Generator,
    *,
    sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ,
) -> np.ndarray:
    """Channels-first float64. Raindrops: an exponentially decaying envelope
    (one-pole over a sparse impulse train) times white noise, per microphone."""
    channels = background.broadband_noise_rms * rng.standard_normal((channel_count, sample_count))
    if background.raindrop_rate_per_second <= 0.0:
        return channels
    decay_per_sample = float(np.exp(-1.0 / (background.raindrop_decay_seconds * sample_rate_hz)))
    drop_probability = background.raindrop_rate_per_second / sample_rate_hz
    for channel in channels:
        impulses = np.zeros(sample_count)
        drop_indices = np.flatnonzero(rng.random(sample_count) < drop_probability)
        impulses[drop_indices] = background.raindrop_median_amplitude * np.exp(
            background.raindrop_amplitude_log_sigma * rng.standard_normal(drop_indices.size)
        )
        envelope = lfilter([1.0], [1.0, -decay_per_sample], impulses)
        channel += envelope * rng.standard_normal(sample_count)
    return channels


def in_band_rms(
    channels: np.ndarray, band_hz: tuple[float, float], *, sample_rate_hz: int = DEFAULT_SAMPLE_RATE_HZ
) -> float:
    """Mean over channels of the RMS inside ``band_hz`` (Parseval on the rfft)."""
    spectrum = np.fft.rfft(channels, axis=1)
    frequencies_hz = np.fft.rfftfreq(channels.shape[1], d=1.0 / sample_rate_hz)
    in_band = (frequencies_hz >= band_hz[0]) & (frequencies_hz <= band_hz[1])
    power = 2.0 * np.sum(np.abs(spectrum[:, in_band]) ** 2, axis=1) / channels.shape[1] ** 2
    return float(np.mean(np.sqrt(power)))
