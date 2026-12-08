"""Streaming filters must treat a 1-2 sample frame like any other: firmware cuts
packets at UTC second boundaries, and a skipped short frame leaked raw DC into
the stream as a click every second."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.audio_processing.stages import (
    BandpassFilterStage,
    DCBlockStage,
    HighpassFilterStage,
    LowpassFilterStage,
)

SAMPLE_RATE_HZ = 32_000
# Mirrors the live tetra stream: 512-sample blocks re-cut at second boundaries.
CHUNK_SIZES = [512, 256, 2, 512, 512, 1, 257, 512, 3, 509]


@pytest.mark.parametrize(
    "stage_factory",
    [
        lambda: HighpassFilterStage(cutoff_hz=50.0),
        lambda: LowpassFilterStage(cutoff_hz=3_000.0),
        lambda: BandpassFilterStage(low_hz=50.0, high_hz=3_000.0),
        lambda: DCBlockStage(),
    ],
)
def test_chunked_stream_matches_one_pass_including_tiny_frames(stage_factory) -> None:
    rng = np.random.default_rng(7)
    # A large DC offset is what a skipped frame would expose.
    signal = (0.0075 + 0.001 * rng.standard_normal(sum(CHUNK_SIZES))).astype(np.float32)

    one_pass = stage_factory().process(signal, SAMPLE_RATE_HZ)

    streaming = stage_factory()
    pieces, start = [], 0
    for size in CHUNK_SIZES:
        pieces.append(streaming.process(signal[start : start + size], SAMPLE_RATE_HZ))
        start += size
    chunked = np.concatenate(pieces)

    np.testing.assert_allclose(chunked, one_pass, rtol=0, atol=1e-6)


def test_short_isolated_window_is_filtered_not_passed_through() -> None:
    window = np.full(2, 0.0075, dtype=np.float32)
    filtered = HighpassFilterStage(cutoff_hz=50.0).process_window(window, SAMPLE_RATE_HZ)
    # Steady-state start on a constant input: the high-pass output is ~0, not the raw DC.
    assert np.max(np.abs(filtered)) < 1e-4
