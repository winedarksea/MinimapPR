"""Site mixes: level, sources and embeddings of positives heard in the site's own noise."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from minimappr.training.augment import MIX_SNR_BAND_HZ, fft_bandpass_filter, mix_into_background
from minimappr.training.embedding_cache import EMBEDDING_DIM, EmbeddingCache, YamnetEmbedder
from minimappr.training.site_mixes import _draw_signal, embed_site_mixes
from minimappr.training.wav_dataset import WavExample

RATE_HZ = 16_000


def _tone(seconds: float, frequency_hz: float, level: float) -> np.ndarray:
    return (level * np.sin(2 * np.pi * frequency_hz * np.arange(int(seconds * RATE_HZ)) / RATE_HZ)).astype(np.float32)


def test_mix_sets_the_level_within_the_call_band_and_ignores_rumble_below_it():
    noise = 0.02 * np.random.default_rng(0).standard_normal(4 * RATE_HZ).astype(np.float32)
    background = noise + _tone(4.0, 50.0, 0.3)
    added = mix_into_background(_tone(4.0, 1000.0, 0.5), background, 6.0) - background
    in_band = [fft_bandpass_filter(part, RATE_HZ, *MIX_SNR_BAND_HZ) for part in (added, background)]
    level_db = 20 * np.log10(np.sqrt(np.mean(in_band[0] ** 2)) / np.sqrt(np.mean(in_band[1] ** 2)))
    assert level_db == pytest.approx(6.0, abs=0.1)


def test_mix_refuses_silence():
    with pytest.raises(ValueError, match="energy"):
        mix_into_background(np.zeros(RATE_HZ, np.float32), _tone(1.0, 1000.0, 0.1), 0.0)


class _LoudestSampleEmbedder:
    """Stands in for YAMNet: one frame per clip."""

    def embed_many(self, waveforms):
        return [np.full((1, EMBEDDING_DIM), np.abs(w).max(), np.float32) for w in waveforms]


def test_mixes_read_only_the_given_recordings_and_repeat_exactly(tmp_path):
    audio = {
        Path("wind.wav"): 0.01 * np.random.default_rng(1).standard_normal(10 * RATE_HZ).astype(np.float32),
        Path("call.wav"): _tone(8.0, 900.0, 0.4),
        **{Path(f"drone{i}.wav"): _tone(0.5, 400.0 + 50 * i, 0.4) for i in range(3)},
    }
    read_paths: set[Path] = set()

    def read(path: Path) -> np.ndarray:
        read_paths.add(path)
        return audio[path]

    def example(name: str, label: str) -> WavExample:
        return WavExample(Path(name), label, name, 0.0, 4.0, "wav")

    def run(cache_name: str) -> dict[str, np.ndarray]:
        with EmbeddingCache(tmp_path / cache_name) as cache:
            return embed_site_mixes(
                {"coyote": 5, "drone": 20},
                {"coyote": [example("call.wav", "coyote")], "drone": [example(f"drone{i}.wav", "drone") for i in range(3)]},
                [example("wind.wav", "ambient")],
                read=read, embedder=_LoudestSampleEmbedder(), cache=cache, snr_range_db=(0.0, 10.0), seed=3,
            )

    first, second = run("a"), run("b")
    assert {label: len(frames) for label, frames in first.items()} == {"coyote": 5, "drone": 20}
    assert all(np.array_equal(first[label], second[label]) for label in first)
    assert read_paths == set(audio)


def test_mixes_need_a_site_background(tmp_path):
    with EmbeddingCache(tmp_path) as cache, pytest.raises(ValueError, match="promoted-dir"):
        embed_site_mixes(
            {"coyote": 1}, {}, [], read=lambda path: np.zeros(1), embedder=_LoudestSampleEmbedder(), cache=cache,
            snr_range_db=(0.0, 1.0), seed=0,
        )


def test_embedding_many_clips_at_once_equals_one_at_a_time():
    embedder = YamnetEmbedder()
    generator = np.random.default_rng(2)
    clips = [0.05 * generator.standard_normal(n).astype(np.float32) for n in (8000, 15_600, 15_601, 23_280, 64_000)]
    for alone, together in zip((embedder.embed(clip) for clip in clips), embedder.embed_many(clips), strict=True):
        assert alone.shape == together.shape
        np.testing.assert_allclose(alone, together, atol=1e-4)


def test_a_sparse_recording_never_gives_a_silent_cut():
    sparse = np.full(120 * RATE_HZ, 1.0e-5, np.float32)
    sparse[60 * RATE_HZ : 61 * RATE_HZ] = _tone(1.0, 900.0, 0.5)
    recordings = {Path("sparse.wav"): sparse, Path("dense.wav"): _tone(20.0, 900.0, 0.05)}
    for seed in range(50):
        cut = _draw_signal(list(recordings), recordings.__getitem__, 4 * RATE_HZ, np.random.default_rng(seed))
        assert np.sqrt(np.mean(cut**2)) > 0.01
