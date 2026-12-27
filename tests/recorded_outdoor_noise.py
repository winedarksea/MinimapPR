"""Real four-channel outdoor background for ``tests/pair_weight_scenes.py`` (noise kinds in ``NOISE_SETS``).

The captures come from one tetra node (localization_dataset/README.md). A scene gets one unbroken stretch: the
history before its window and the window itself. A stretch is used only if no audio is missing in
it (lost packets are zeros, which look like silence shared by all microphones) and if it is no
louder than its capture usually is, so that the history is background and not another event.

One node only: the same recording on several nodes would be a perfect false match between them.
"""

from __future__ import annotations

import functools
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

SCENE_RATE_HZ = 48_000
# Bundle in tests/fixtures/field_bundles.toml and the number of captures it must hold.
NOISE_SETS = {"recorded": ("outdoor_noise_4ch_first8", 8), "recorded check": ("outdoor_noise_4ch_other17", 17)}
# The recordings end at 16 kHz; a call must not have a noise-free band above that.
CALL_CEILING_HZ = 15_000.0
LEVEL_BLOCK_SECONDS = 0.08
# Blocks this far above the capture's median level hold an event.
LOUD_BLOCK_DB = 10.0
# Resampling smears the edge of a gap over neighbouring samples.
GAP_MARGIN_SECONDS = 0.002
# A microphone's sensitivity shows only in sound that all microphones hear: channel 2 is about 20 dB
# less sensitive but has the loudest noise of its own, so its plain level says "healthy" on quiet days.
SENSITIVITY_BAND_HZ = (700.0, 1_500.0)
SENSITIVITY_FRAME_SAMPLES = 512
SENSITIVITY_LOUDEST_FRACTION = 0.05
MINIMUM_SENSITIVITY_COHERENCE = 0.5
# How the four recorded channels map to the microphones. The node's firmware is not known to have
# the corrected order, so the last two may be exchanged: every result needs both readings.
CHANNEL_READINGS = {"as stored": (0, 1, 2, 3), "2 and 3 swapped": (0, 1, 3, 2)}


@dataclass(frozen=True)
class RecordedCapture:
    name: str
    samples: np.ndarray  # channels x samples at ``SCENE_RATE_HZ``, zero mean
    # Samples that were really received.
    present: np.ndarray
    usable_blocks: np.ndarray
    # Gain of each channel for the same sound against the median channel; None if the capture has
    # no moment that shows it.
    channel_sensitivity: np.ndarray | None

    def stretch_starts(self, sample_count: int) -> np.ndarray:
        """Blocks from which ``sample_count`` samples stay usable, wherever in the block they begin."""
        block = _block_samples()
        needed = -(-sample_count // block) + 1
        if needed > self.usable_blocks.size:
            return np.empty(0, dtype=int)
        runs = np.convolve(self.usable_blocks, np.ones(needed, dtype=int), mode="valid")
        return np.flatnonzero(runs == needed)


def _block_samples() -> int:
    return int(round(LEVEL_BLOCK_SECONDS * SCENE_RATE_HZ))


def shared_sound_sensitivity(samples: np.ndarray, present: np.ndarray) -> np.ndarray | None:
    """Gain of each channel relative to the median one, from the loudest frames.

    Only cross-spectra of two different channels are used, because noise that one microphone alone
    has averages out of them. Their size is the product of the two gains, so six pairs give four.
    """
    frame = SENSITIVITY_FRAME_SAMPLES
    count = samples.shape[1] // frame
    frames = samples[:, : count * frame].reshape(len(samples), count, frame)
    frames = frames[:, present[: count * frame].reshape(count, frame).all(axis=1)]
    power = np.mean(frames[0] ** 2, axis=1)
    frames = frames[:, power >= np.quantile(power, 1.0 - SENSITIVITY_LOUDEST_FRACTION)]
    frequencies_hz = np.fft.rfftfreq(frame, 1.0 / SCENE_RATE_HZ)
    inside = (frequencies_hz >= SENSITIVITY_BAND_HZ[0]) & (frequencies_hz < SENSITIVITY_BAND_HZ[1])
    spectra = np.fft.rfft(frames * np.hanning(frame), axis=2)[:, :, inside]
    channel_power = np.sum(np.abs(spectra) ** 2, axis=1)
    pairs = list(itertools.combinations(range(len(samples)), 2))
    cross = np.array([np.abs(np.sum(spectra[a] * spectra[b].conj(), axis=0)) for a, b in pairs])
    coherence = [np.mean(row / np.sqrt(channel_power[a] * channel_power[b])) for (a, b), row in zip(pairs, cross)]
    if min(coherence) < MINIMUM_SENSITIVITY_COHERENCE:
        return None
    memberships = np.array([[channel in pair for channel in range(len(samples))] for pair in pairs], dtype=np.float64)
    gain = np.exp(np.linalg.lstsq(memberships, np.log(np.mean(cross, axis=1)), rcond=None)[0])
    return gain / np.median(gain)


def read_capture(wav_path: Path) -> RecordedCapture:
    description = json.loads(wav_path.with_suffix(".json").read_text(encoding="utf-8"))
    rate_hz, stored = wavfile.read(wav_path)
    expected = (description["sample_count"], len(description["channel_sensor_ids"]))
    if stored.shape != expected or rate_hz != description["sample_rate_hz"]:
        raise RuntimeError(f"{wav_path.name}: read {stored.shape} at {rate_hz} Hz, expected {expected}")
    divisor = np.gcd(SCENE_RATE_HZ, rate_hz)
    samples = resample_poly(stored.T.astype(np.float64), SCENE_RATE_HZ // divisor, rate_hz // divisor, axis=1)
    samples -= samples.mean(axis=1, keepdims=True)

    block = _block_samples()
    block_count = samples.shape[1] // block
    present = np.ones(block_count, dtype=bool)
    for first, end in description["missing_audio_samples"]:
        first_s, end_s = first / rate_hz - GAP_MARGIN_SECONDS, end / rate_hz + GAP_MARGIN_SECONDS
        present[max(0, int(first_s / LEVEL_BLOCK_SECONDS)) : int(end_s / LEVEL_BLOCK_SECONDS) + 1] = False
    power = np.mean(samples[:, : block_count * block].reshape(len(samples), block_count, block) ** 2, axis=(0, 2))
    quiet = power < np.median(power[present]) * 10.0 ** (LOUD_BLOCK_DB / 10.0)
    present_samples = np.append(np.repeat(present, block), np.zeros(samples.shape[1] - block_count * block, dtype=bool))
    sensitivity = shared_sound_sensitivity(samples, present_samples)
    return RecordedCapture(wav_path.stem[:8], samples, present_samples, present & quiet, sensitivity)


@functools.lru_cache(maxsize=None)
def load_captures(noise_set: str) -> tuple[RecordedCapture, ...]:
    """All captures of a set. Call it once before starting worker processes: parallel reads over a
    network mount came back short, and a capture that is silently missing changes the result."""
    from tests.field_audio_fixtures import require_field_bundle

    bundle_name, expected_count = NOISE_SETS[noise_set]
    wav_paths = sorted(require_field_bundle(bundle_name).glob("*.wav"))
    if len(wav_paths) != expected_count:
        raise RuntimeError(f"{bundle_name}: {len(wav_paths)} captures, expected {expected_count}")
    return tuple(read_capture(path) for path in wav_paths)


@functools.lru_cache(maxsize=None)
def capture_sensitivity(noise_set: str, name: str) -> np.ndarray:
    """The capture's own, or the median of its set: one node on two days keeps its microphones."""
    captures = {capture.name: capture.channel_sensitivity for capture in load_captures(noise_set)}
    if captures[name] is not None:
        return captures[name]
    return np.median([sensitivity for sensitivity in captures.values() if sensitivity is not None], axis=0)


def captures_with_stretch(noise_set: str, sample_count: int) -> list[RecordedCapture]:
    return [capture for capture in load_captures(noise_set) if capture.stretch_starts(sample_count).size]


def draw_stretch(
    noise_set: str, sample_count: int, channel_reading: str, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, str]:
    """(four channels of background, each microphone's sensitivity, capture name)."""
    captures = captures_with_stretch(noise_set, sample_count)
    if not captures:
        raise RuntimeError(f"no capture of {noise_set!r} has {sample_count} usable samples in a row")
    capture = captures[int(rng.integers(len(captures)))]
    first = int(rng.choice(capture.stretch_starts(sample_count))) * _block_samples() + int(rng.integers(_block_samples()))
    channels = list(CHANNEL_READINGS[channel_reading])
    samples = capture.samples[channels, first : first + sample_count]
    return samples - samples.mean(axis=1, keepdims=True), capture_sensitivity(noise_set, capture.name)[channels], capture.name
