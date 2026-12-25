"""Writes ``tests/fixtures/cross_channel_similarity_parity_cases.json``: windows
and the Python reference's decisions, read by both languages' parity tests.

Regenerate after changing a band, a threshold or the score in
``minimappr/core/cross_channel_similarity.py`` (and its Rust twin):

    python scripts/build_cross_channel_similarity_parity_cases.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from minimappr.core.cross_channel_similarity import (
    SIMILARITY_WINDOW_SECONDS,
    decide_same_sound,
    pair_max_lag_seconds,
    similarity_window_bounds,
)
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M

FIXTURE_PATH = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "cross_channel_similarity_parity_cases.json"
SAMPLE_RATE_HZ = 16_000
PCM16_FULL_SCALE = 32768.0
NOISE_RMS = 0.01


def _window(rng: np.random.Generator, offsets_m: np.ndarray, snr: float, tone_hz: float, sample_rate_hz: int) -> np.ndarray:
    """Independent noise plus one short tone arriving along +x."""
    samples = int(SIMILARITY_WINDOW_SECONDS * sample_rate_hz)
    times = np.arange(samples) / sample_rate_hz
    delays = (offsets_m[:, 0] - offsets_m[:, 0].min()) / 343.0
    burst = [np.exp(-(((times - 0.045 - delay) / 0.008) ** 2)) * np.sin(2 * np.pi * tone_hz * (times - delay)) for delay in delays]
    return NOISE_RMS * (rng.standard_normal((len(offsets_m), samples)) + snr * np.array(burst))


def _received(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pcm = np.clip(np.round(audio * PCM16_FULL_SCALE), -32768, 32767).astype("<i2")
    return pcm, (pcm / PCM16_FULL_SCALE).astype(np.float32)


def _encoded(pcm: np.ndarray) -> list[str]:
    return [base64.b64encode(channel.tobytes()).decode() for channel in pcm]


def build_window_cases() -> list[dict]:
    """Where the scored window lies for frames shorter and longer than it."""
    sample_rate_hz = 4_000
    rng = np.random.default_rng(20261225)
    audio = NOISE_RMS * rng.standard_normal((4, 2_400))
    for channel, delay in enumerate([0, 20, 45, 70]):
        audio[channel, 900 + delay : 948 + delay] += 0.05 * np.sin(2 * np.pi * 900.0 * np.arange(48) / sample_rate_hz)
    # A click on one microphone, and a dead one: neither may attract the window.
    audio[1, 1_700:1_710] += 0.5
    with_dead = audio.copy()
    with_dead[2] = 0.0
    cases = []
    for name, samples, loud_start, loud_end, hold_seconds in [
        ("frame_shorter_than_the_window", audio, 2_320, 2_400, 0.0),
        ("short_frame_held_while_the_sound_crosses", audio, 2_100, 2_356, 0.02),
        ("short_frame_followed_by_audio_past_the_crossing_time", audio, 820, 900, 0.02),
        ("long_frame", audio, 700, 2_400, 0.0),
        ("long_frame_wide_array", audio, 700, 2_000, 0.0175),
        ("long_frame_loudest_at_its_start", audio, 890, 2_300, 0.0175),
        ("long_frame_loudest_past_its_end", audio, 300, 890, 0.0175),
        ("long_frame_one_dead_mic", with_dead, 700, 2_400, 0.0175),
        ("long_frame_all_dead", 0.0 * audio, 0, 2_400, 0.0),
    ]:
        pcm, decoded = _received(samples)
        start, end = similarity_window_bounds(decoded, sample_rate_hz, loud_start, loud_end, hold_seconds)
        cases.append(
            {
                "name": name,
                "sample_rate_hz": sample_rate_hz,
                "loud_start": loud_start,
                "loud_end": loud_end,
                "hold_seconds": hold_seconds,
                "pcm16le_b64_by_channel": _encoded(pcm),
                "expected_start": start,
                "expected_end": end,
            }
        )
    return cases


def build_cases() -> list[dict]:
    rng = np.random.default_rng(20261224)
    tetra = np.asarray(SIRITH_MIC_POSITIONS_M)
    ring = np.array([[np.cos(a), np.sin(a), 0.0] for a in 2 * np.pi * np.arange(6) / 6])
    dead = _window(rng, tetra, 3.0, 2000.0, SAMPLE_RATE_HZ)
    dead[1] = 0.0
    lone = np.zeros_like(dead)
    lone[2] = dead[2]
    loud_fault = 0.05 * _window(rng, tetra, 0.0, 2000.0, SAMPLE_RATE_HZ)
    loud_fault[0] *= 1000.0
    flickering = _window(rng, tetra, 3.0, 2000.0, SAMPLE_RATE_HZ)
    flickering[[0, 3]] = (rng.random(flickering[:2].shape) < 0.02) / PCM16_FULL_SCALE
    windows = [
        ("noise_four_mics", tetra, _window(rng, tetra, 0.0, 2000.0, SAMPLE_RATE_HZ), SAMPLE_RATE_HZ),
        ("call_four_mics", tetra, _window(rng, tetra, 3.0, 2000.0, SAMPLE_RATE_HZ), SAMPLE_RATE_HZ),
        ("call_one_dead_mic", tetra, dead, SAMPLE_RATE_HZ),
        ("one_live_mic", tetra, lone, SAMPLE_RATE_HZ),
        ("noise_beside_one_very_loud_mic", tetra, loud_fault, SAMPLE_RATE_HZ),
        ("call_two_mics_with_a_flickering_last_bit", tetra, flickering, SAMPLE_RATE_HZ),
        ("call_three_mics", tetra[:3], _window(rng, tetra[:3], 3.0, 2000.0, SAMPLE_RATE_HZ), SAMPLE_RATE_HZ),
        ("two_mics_are_not_compared", tetra[:2], _window(rng, tetra[:2], 0.0, 2000.0, SAMPLE_RATE_HZ), SAMPLE_RATE_HZ),
        ("owl_one_metre_ring", 0.5 * ring, _window(rng, 0.5 * ring, 2.0, 330.0, SAMPLE_RATE_HZ), SAMPLE_RATE_HZ),
        ("call_six_metre_ring", 3.0 * ring, _window(rng, 3.0 * ring, 3.0, 1500.0, SAMPLE_RATE_HZ), SAMPLE_RATE_HZ),
        ("noise_ten_mics", 0.1 * np.repeat(ring, 2, axis=0)[:10], None, SAMPLE_RATE_HZ),
        ("call_low_rate", tetra, _window(rng, tetra, 3.0, 500.0, 1600), 1600),
    ]
    cases = []
    for name, offsets_m, window, sample_rate_hz in windows:
        if window is None:
            window = _window(rng, offsets_m, 0.0, 2000.0, sample_rate_hz)
        pcm, decoded = _received(window)
        decision = decide_same_sound(decoded, sample_rate_hz, pair_max_lag_seconds(offsets_m))
        cases.append(
            {
                "name": name,
                "sample_rate_hz": sample_rate_hz,
                "sensor_offsets_m": np.asarray(offsets_m).tolist(),
                "pcm16le_b64_by_channel": _encoded(pcm),
                "expected": {
                    "same_sound": decision.same_sound,
                    "live_channel_count": decision.live_channel_count,
                    "band_scores": list(decision.band_scores),
                    "band_thresholds": list(decision.band_thresholds),
                },
            }
        )
    return cases


if __name__ == "__main__":
    FIXTURE_PATH.write_text(json.dumps({"cases": build_cases(), "window_cases": build_window_cases()}, indent=1) + "\n", encoding="utf-8")
    print(FIXTURE_PATH)
