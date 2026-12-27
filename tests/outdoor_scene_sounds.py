"""Low-pitched sources and low-frequency outdoor noise for ``tests/pair_weight_scenes.py``.

The background levels follow the quiet parts of eight four-channel recordings of
the outdoor tetra node (2026-12-08): about 30 dB louder at 60 Hz than at 3 kHz,
and coherent between microphones 4-5 cm apart (0.8-0.99 from 100 to 600 Hz)
because most of it is distant traffic. In one recording wind took over below
about 200 Hz, and that part is independent between microphones.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

# Median spectrum of the recorded background, dB per Hz.
BACKGROUND_FREQUENCY_HZ = (30.0, 60.0, 90.0, 125.0, 175.0, 250.0, 350.0, 500.0, 800.0, 1250.0, 1800.0, 2700.0, 4500.0)
BACKGROUND_LEVEL_DB = (-104.0, -103.0, -103.0, -106.0, -114.0, -117.0, -120.0, -122.0, -123.0, -126.0, -130.0, -132.0, -133.0)
MICROPHONE_HISS_DB = -138.0
# Traffic is a stretch of road: plane waves from a sector, the same ones for every node.
ROAD_WAVE_COUNT = 8
ROAD_SECTOR_DEG = 40.0
DIFFUSE_WAVE_COUNT = 12
DIFFUSE_LEVEL_DB = -6.0
# Wind level against the background at 125 Hz, and its fall per octave.
WIND_REFERENCE_HZ = 125.0
WIND_LEVEL_DB = {"road": (-30.0, -15.0), "wind": (3.0, 14.0)}
WIND_FALL_DB_PER_OCTAVE = 12.0
WIND_CORNER_HZ = 40.0
NOISE_KINDS = tuple(WIND_LEVEL_DB)


def _power(level_db: np.ndarray | float) -> np.ndarray:
    return 10.0 ** (np.asarray(level_db) / 10.0)


def _background_level_db(frequencies_hz: np.ndarray) -> np.ndarray:
    return np.interp(np.log(np.maximum(frequencies_hz, 1.0)), np.log(BACKGROUND_FREQUENCY_HZ), BACKGROUND_LEVEL_DB)


def background_power(frequencies_hz: np.ndarray) -> np.ndarray:
    """Median power spectrum of the recorded background."""
    return _power(_background_level_db(frequencies_hz))


def _coloured(shape: tuple[int, ...], amplitude: np.ndarray, samples: int, rng: np.random.Generator) -> np.ndarray:
    return np.fft.rfft(rng.standard_normal((*shape, samples)), axis=-1) * amplitude


def plane_waves(
    waves: np.ndarray, directions: np.ndarray, positions_m: np.ndarray, frequencies_hz: np.ndarray, sound_speed_mps: float
) -> np.ndarray:
    delays_s = -(positions_m @ directions.T) / sound_speed_mps
    return np.stack([np.sum(waves * np.exp(-2j * np.pi * frequencies_hz * row[:, None]), axis=0) for row in delays_s])


def background(
    kind: str,
    positions_m: np.ndarray,
    node_index: np.ndarray,
    samples: int,
    sample_rate_hz: int,
    sound_speed_mps: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Road and diffuse sound (coherent), plus wind and hiss (independent per microphone)."""
    frequencies_hz = np.fft.rfftfreq(samples, 1.0 / sample_rate_hz)
    level_db = _background_level_db(frequencies_hz)
    coherent = np.sqrt(_power(level_db))

    azimuths = rng.uniform(0.0, 2.0 * np.pi) + np.radians(ROAD_SECTOR_DEG) * rng.uniform(-0.5, 0.5, ROAD_WAVE_COUNT)
    road = np.column_stack((np.cos(azimuths), np.sin(azimuths), np.zeros(ROAD_WAVE_COUNT)))
    spectrum = plane_waves(
        _coloured((ROAD_WAVE_COUNT,), coherent / np.sqrt(ROAD_WAVE_COUNT), samples, rng),
        road, positions_m, frequencies_hz, sound_speed_mps,
    )
    diffuse_amplitude = coherent * np.sqrt(_power(DIFFUSE_LEVEL_DB) / DIFFUSE_WAVE_COUNT)
    for node in np.unique(node_index):
        members = np.flatnonzero(node_index == node)
        directions = rng.standard_normal((DIFFUSE_WAVE_COUNT, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        waves = _coloured((DIFFUSE_WAVE_COUNT,), diffuse_amplitude, samples, rng)
        spectrum[members] += plane_waves(waves, directions, positions_m[members], frequencies_hz, sound_speed_mps)

    wind_db = (
        float(_background_level_db(np.array([WIND_REFERENCE_HZ]))[0])
        + rng.uniform(*WIND_LEVEL_DB[kind])
        - WIND_FALL_DB_PER_OCTAVE * np.log2(np.maximum(frequencies_hz, WIND_CORNER_HZ) / WIND_REFERENCE_HZ)
    )
    independent = np.sqrt(_power(wind_db) + _power(MICROPHONE_HISS_DB))
    spectrum += _coloured((len(positions_m),), independent, samples, rng)
    return np.fft.irfft(spectrum, n=samples, axis=1)


def _harmonics(pitch_hz: np.ndarray, levels: tuple[float, ...], sample_rate_hz: int) -> np.ndarray:
    phase = 2.0 * np.pi * np.cumsum(pitch_hz) / sample_rate_hz
    return sum(level * np.sin((order + 1) * phase) for order, level in enumerate(levels))


def _times(sample_rate_hz: int, low_s: float, high_s: float, rng: np.random.Generator) -> np.ndarray:
    return np.arange(int(rng.uniform(low_s, high_s) * sample_rate_hz)) / sample_rate_hz


def coyote(sample_rate_hz: int, rng: np.random.Generator) -> np.ndarray:
    """Yip or howl with strong harmonics, pitch gliding between 500 and 1400 Hz."""
    times = _times(sample_rate_hz, 0.12, 0.5, rng)
    knots_hz = rng.uniform(500.0, 1400.0, 3)
    return _harmonics(np.interp(times / times[-1], (0.0, 0.5, 1.0), knots_hz), (1.0, 0.5, 0.25, 0.12), sample_rate_hz)


def distant_howl(sample_rate_hz: int, rng: np.random.Generator) -> np.ndarray:
    """A howl whose overtones have mostly been absorbed: 280-450 Hz, slow glide."""
    times = _times(sample_rate_hz, 0.3, 0.6, rng)
    glide = 1.0 + rng.uniform(-0.15, 0.15) * times / times[-1]
    return _harmonics(rng.uniform(280.0, 450.0) * glide, (1.0, 0.15, 0.03), sample_rate_hz)


def low_owl(sample_rate_hz: int, rng: np.random.Generator) -> np.ndarray:
    """Great horned owl hoot: 220-360 Hz, almost a pure tone."""
    times = _times(sample_rate_hz, 0.2, 0.45, rng)
    pitch_hz = rng.uniform(220.0, 360.0) * (1.0 + 0.03 * np.sin(np.pi * times / times[-1]))
    return _harmonics(pitch_hz, (1.0, 0.08, 0.02), sample_rate_hz)


def drone(sample_rate_hz: int, rng: np.random.Generator) -> np.ndarray:
    """Four rotors: blade-pass harmonics of 90-220 Hz, plus 1-6 kHz blade noise."""
    times = _times(sample_rate_hz, 0.5, 0.6, rng)
    levels = tuple(1.0 / (1.0 + 0.25 * order) for order in range(25))
    blade_pass_hz = rng.uniform(90.0, 220.0)
    tones = sum(
        _harmonics(np.full(times.size, blade_pass_hz * rng.uniform(0.95, 1.05)), levels, sample_rate_hz) for _ in range(4)
    )
    frequencies_hz = np.fft.rfftfreq(times.size, 1.0 / sample_rate_hz)
    in_band = (frequencies_hz >= 1_000.0) & (frequencies_hz <= 6_000.0)
    hiss = np.fft.irfft(np.fft.rfft(rng.standard_normal(times.size)) * in_band, n=times.size)
    return tones / np.std(tones) + 0.5 * hiss / np.std(hiss)


SOURCES: dict[str, Callable[[int, np.random.Generator], np.ndarray]] = {
    "coyote": coyote,
    "distant howl": distant_howl,
    "low owl": low_owl,
    "drone": drone,
}
