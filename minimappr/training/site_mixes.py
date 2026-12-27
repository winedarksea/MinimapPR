"""Training clips of drones and coyotes heard in the site's own background noise.

Reviewed "no" clips alone teach the head that the site's wind means "nothing here", and it then misses
real sounds in that wind. So positives are also mixed into those same backgrounds. Only sources whose
group is in the training part are used, so no held-out night or recording leaks into training.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from minimappr.training.augment import mix_into_background
from minimappr.training.embedding_cache import SAMPLE_RATE, EmbeddingCache, YamnetEmbedder
from minimappr.training.wav_dataset import WavExample

logger = logging.getLogger(__name__)

SITE_MIX_SECONDS = 4.0
DEFAULT_SITE_MIX_SNR_RANGE_DB = (-6.0, 18.0)
# A cut from a long recording is redrawn when it falls into a pause: silence labelled "coyote" teaches the wind.
_MIN_CUT_TO_RECORDING_RMS = 0.3
_MAX_CUT_DRAWS = 20
_MIN_SOURCE_RMS = 1.0e-4
_EMBED_BATCH_CLIPS = 16

ReadAudio = Callable[[Path], np.ndarray]


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0.0


def _cut(samples: np.ndarray, length: int, generator: np.random.Generator) -> np.ndarray:
    if samples.size < length:
        return np.resize(samples, length)
    start = int(generator.integers(0, samples.size - length + 1))
    return samples[start : start + length]


def _draw_signal(paths: Sequence[Path], read: ReadAudio, length: int, generator: np.random.Generator) -> np.ndarray:
    """One cut of a long recording, or several short ones end to end (most drone clips last half a second)."""
    pieces: list[np.ndarray] = []
    collected = 0
    for _ in range(_MAX_CUT_DRAWS + length // (SAMPLE_RATE // 4)):
        samples = read(paths[int(generator.integers(len(paths)))])
        recording_rms = _rms(samples)
        if recording_rms < _MIN_SOURCE_RMS:
            continue
        if samples.size >= length:
            loudest = _cut(samples, length, generator)
            for _ in range(_MAX_CUT_DRAWS - 1):
                if _rms(loudest) >= _MIN_CUT_TO_RECORDING_RMS * recording_rms:
                    return loudest
                loudest = max(loudest, _cut(samples, length, generator), key=_rms)
            if _rms(loudest) >= _MIN_CUT_TO_RECORDING_RMS * recording_rms:
                return loudest
            # Almost all pause: another recording is better than silence labelled as a call.
            continue
        pieces.append(samples)
        collected += samples.size
        if collected >= length:
            return np.concatenate(pieces)[:length]
    raise ValueError("no usable audio among the recordings to mix")


def embed_site_mixes(
    counts: Mapping[str, int],
    signals: Mapping[str, Sequence[WavExample]],
    backgrounds: Sequence[WavExample],
    *,
    read: ReadAudio,
    embedder: YamnetEmbedder,
    cache: EmbeddingCache,
    snr_range_db: tuple[float, float],
    seed: int,
) -> dict[str, np.ndarray]:
    """``counts[label]`` mixes of each label, as frames per label. Sources must come from the training part."""
    length = int(SITE_MIX_SECONDS * SAMPLE_RATE)
    background_paths = sorted({example.path for example in backgrounds})
    if not background_paths:
        raise ValueError("site mixes need reviewed negative clips (--promoted-dir) in the training part")
    # The few site recordings are read again and again; the many drone clips are not worth keeping.
    background_audio = {path: read(path) for path in background_paths}
    frames_by_label: dict[str, np.ndarray] = {}
    for label_index, (label, count) in enumerate(sorted(counts.items())):
        paths = sorted({example.path for example in signals.get(label, ())})
        if not paths:
            raise ValueError(f"no recordings of {label!r} in the training part to mix")
        frames: list[np.ndarray] = []
        for start in range(0, count, _EMBED_BATCH_CLIPS):
            mixes = []
            for index in range(start, min(count, start + _EMBED_BATCH_CLIPS)):
                generator = np.random.default_rng([seed, label_index, index])
                signal = _draw_signal(paths, read, length, generator)
                background = _cut(background_audio[background_paths[int(generator.integers(len(background_paths)))]], length, generator)
                mixes.append(mix_into_background(signal, background, float(generator.uniform(*snr_range_db))))
            digest = hashlib.sha256(b"".join(mix.tobytes() for mix in mixes)).hexdigest()[:16]
            key = cache.make_key(digest, variant="site-mix-batch")
            frames.append(cache.get_or_compute(key, lambda: np.concatenate(embedder.embed_many(mixes))))
        frames_by_label[label] = np.concatenate(frames)
        logger.info("Mixed %d %s clips into %d site recordings", count, label, len(background_paths))
    return frames_by_label


__all__ = ["DEFAULT_SITE_MIX_SNR_RANGE_DB", "SITE_MIX_SECONDS", "embed_site_mixes"]
