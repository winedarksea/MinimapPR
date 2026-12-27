"""How much a tetra's microphones share of the background, by frequency band."""

from __future__ import annotations

import itertools

import numpy as np

COHERENCE_BANDS_HZ = ((100.0, 300.0), (300.0, 700.0), (700.0, 1_500.0), (1_500.0, 3_000.0), (3_000.0, 6_000.0))
FRAME_SECONDS = 0.0107
FRAMES_PER_LEVEL_BLOCK = 8
# "Quiet": blocks at most this far above the median level.
QUIET_BLOCK_DB = 3.0
# Channel 2 of the recorded node is 15-20 dB less sensitive than the others.
HEALTHY_CHANNELS = (0, 1, 3)


def quiet_coherence(samples: np.ndarray, sample_rate_hz: int, present: np.ndarray | None = None) -> np.ndarray:
    """Mean coherence magnitude over the pairs of ``samples``' channels, per band, in quiet blocks.

    ``present`` marks the samples to use at all; blocks with any sample missing are left out."""
    frame = int(round(FRAME_SECONDS * sample_rate_hz))
    block = frame * FRAMES_PER_LEVEL_BLOCK
    block_count = samples.shape[1] // block
    blocks = samples[:, : block_count * block].reshape(len(samples), block_count, block)
    if present is not None:
        blocks = blocks[:, present[: block_count * block].reshape(block_count, block).all(axis=1)]
    level_db = 10.0 * np.log10(np.mean(blocks**2, axis=(0, 2)))
    quiet = blocks[:, level_db < np.median(level_db) + QUIET_BLOCK_DB]
    spectra = np.fft.rfft(quiet.reshape(len(samples), -1, frame) * np.hanning(frame), axis=2)
    frequencies_hz = np.fft.rfftfreq(frame, 1.0 / sample_rate_hz)
    bands = []
    for low_hz, high_hz in COHERENCE_BANDS_HZ:
        inside = spectra[:, :, (frequencies_hz >= low_hz) & (frequencies_hz < high_hz)]
        power = np.sum(np.abs(inside) ** 2, axis=1)
        bands.append(np.mean([
            np.abs(np.sum(inside[a] * inside[b].conj(), axis=0)) / np.sqrt(power[a] * power[b])
            for a, b in itertools.combinations(range(len(samples)), 2)
        ]))
    return np.array(bands)
