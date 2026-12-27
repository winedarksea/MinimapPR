"""A model of the recorded outdoor background of one tetra node (noise kind ``matched``).

``outdoor_scene_sounds`` makes every microphone hear the same distant road at all pitches, and that
ranked bearing methods wrongly (docs/localization_research_review.md, section 2). In the recordings the
microphones share the low frequencies and are mostly unrelated above about 1.5 kHz. Here

* a sound field from all directions and independent noise share the power by frequency;
* passing sources change their level and direction within a second, because methods that
  learn the noise beforehand are flattered by steady noise;
* channel 2 hears shared sound about 20 dB lower than the others, as the recorded one does, and
  has noise of its own that is louder than the background above 300 Hz.

``INDEPENDENT_TO_SHARED_DB`` was fitted to the captures of ``recorded_outdoor_noise``'s
"recorded" set and is checked against the "recorded check" set, which chose nothing.
"""

from __future__ import annotations

import math

import numpy as np

from tests.helpers import SIRITH_TETRA_SENSOR_OFFSETS_M
from tests.outdoor_scene_sounds import background_power, plane_waves
from tests.recorded_outdoor_noise import CHANNEL_READINGS

NOISE_KIND = "matched"
FIT_FREQUENCY_HZ = (170.0, 460.0, 1020.0, 2120.0, 4240.0)
INDEPENDENT_TO_SHARED_DB = (-14.0, -9.0, -2.7, 4.2, 4.2)
SHARED_WAVE_COUNT = 24
# A passing source against the background at the same pitch, and how it moves.
PASSING_SOURCE_COUNT = 2
PASSING_LEVEL_DB = (-18.0, -3.0)
PASSING_KNOT_SECONDS = 0.25
PASSING_LEVEL_STEP_DB = 4.0
PASSING_TURN_DEG_PER_KNOT = 10.0
# From the "recorded" set: gain for shared sound in loud moments (drawn log-evenly) and own noise
# against the other channels' background in quiet ones, at ``FIT_FREQUENCY_HZ``.
WEAK_CHANNEL = 2
WEAK_CHANNEL_SENSITIVITY = (0.07, 0.14)
WEAK_CHANNEL_NOISE_DB = (-3.0, 2.0, 6.0, 9.0, 9.0)
OTHER_SENSITIVITY_STD = 0.05


def _power_ratio(frequencies_hz: np.ndarray, fitted_db: tuple[float, ...]) -> np.ndarray:
    level_db = np.interp(np.log(np.maximum(frequencies_hz, 1.0)), np.log(FIT_FREQUENCY_HZ), fitted_db)
    return 10.0 ** (level_db / 10.0)


def shared_power_fraction(frequencies_hz: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + _power_ratio(frequencies_hz, INDEPENDENT_TO_SHARED_DB))


def _coloured_spectra(count: int, amplitude: np.ndarray, samples: int, rng: np.random.Generator) -> np.ndarray:
    return np.fft.rfft(rng.standard_normal((count, samples)), axis=1) * amplitude


def _directions(count: int, rng: np.random.Generator) -> np.ndarray:
    directions = rng.standard_normal((count, 3))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)


def _passing_source(
    positions_m: np.ndarray, samples: int, sample_rate_hz: int, sound_speed_mps: float, rng: np.random.Generator
) -> np.ndarray:
    """One source on the horizon; between knots its level and direction fade into the next ones."""
    frequencies_hz = np.fft.rfftfreq(samples, 1.0 / sample_rate_hz)
    wave = _coloured_spectra(1, np.sqrt(background_power(frequencies_hz)), samples, rng)
    knot_samples = PASSING_KNOT_SECONDS * sample_rate_hz
    knot_count = math.ceil(samples / knot_samples) + 1
    azimuths = rng.uniform(0.0, 2.0 * np.pi) + np.radians(PASSING_TURN_DEG_PER_KNOT) * rng.choice((-1.0, 1.0)) * np.arange(knot_count)
    levels_db = rng.uniform(*PASSING_LEVEL_DB) + PASSING_LEVEL_STEP_DB * rng.standard_normal(knot_count)
    knot_position = np.arange(samples) / knot_samples
    received = np.zeros((len(positions_m), samples))
    for knot, (azimuth, level_db) in enumerate(zip(azimuths, levels_db)):
        direction = np.array([[np.cos(azimuth), np.sin(azimuth), 0.0]])
        fade = np.maximum(1.0 - np.abs(knot_position - knot), 0.0)
        spectrum = plane_waves(wave, direction, positions_m, frequencies_hz, sound_speed_mps)
        received += 10.0 ** (level_db / 20.0) * fade * np.fft.irfft(spectrum, n=samples, axis=1)
    return received


def background(
    samples: int, sample_rate_hz: int, sound_speed_mps: float, channel_reading: str, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """(four channels, each one's sensitivity) in the order of ``channel_reading``."""
    positions_m = np.asarray(SIRITH_TETRA_SENSOR_OFFSETS_M, dtype=np.float64)
    weak = CHANNEL_READINGS[channel_reading].index(WEAK_CHANNEL)
    frequencies_hz = np.fft.rfftfreq(samples, 1.0 / sample_rate_hz)
    power = background_power(frequencies_hz)
    shared = shared_power_fraction(frequencies_hz)

    sensitivity = 1.0 + OTHER_SENSITIVITY_STD * rng.standard_normal(len(positions_m))
    sensitivity[weak] = math.exp(rng.uniform(*np.log(WEAK_CHANNEL_SENSITIVITY)))
    waves = _coloured_spectra(SHARED_WAVE_COUNT, np.sqrt(power * shared / SHARED_WAVE_COUNT), samples, rng)
    spectrum = plane_waves(waves, _directions(SHARED_WAVE_COUNT, rng), positions_m, frequencies_hz, sound_speed_mps)
    heard = np.fft.irfft(spectrum, n=samples, axis=1)
    for _ in range(PASSING_SOURCE_COUNT):
        heard += _passing_source(positions_m, samples, sample_rate_hz, sound_speed_mps, rng)

    own_power = np.tile(power * (1.0 - shared), (len(positions_m), 1))
    own_power[weak] = power * _power_ratio(frequencies_hz, WEAK_CHANNEL_NOISE_DB)
    own = np.fft.irfft(_coloured_spectra(len(positions_m), np.sqrt(own_power), samples, rng), n=samples, axis=1)
    return heard * sensitivity[:, None] + own, sensitivity
