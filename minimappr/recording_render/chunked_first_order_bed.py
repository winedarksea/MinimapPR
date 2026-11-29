"""A-to-B of the microphone-domain residual, in time chunks, into a memmap.

``atob_foa`` holds two float64 ``(4, n)`` working arrays for the whole input
(~2.8 GB for 30 minutes at 48 kHz). It is a frame overlap-add on a fixed grid
(frames start at multiples of ``hop``, window-squared normalisation), so a chunk
processed with ``block_size`` samples of context on both sides, starting on a
multiple of ``hop``, receives contributions from exactly the frames the whole-
signal call would use: the chunked output equals ``atob_foa`` to float
rounding. Memory is bounded by the chunk; the bed lands in a ``(4, n)`` float32
``np.memmap`` (or an ndarray when no path is given, for short renders/tests).

One deliberate difference: ``atob_foa``'s first frame starts at sample 0, so the
first few samples are normalised by a vanishing window-square sum and blow up to
the clip level (measured: the bed hit 1.0 at sample 2 of a capture peaking at
0.23, which then dragged the third-order mix's common gain down 6 dB). Here the
signal is preceded by one block of zeros, so every sample has full overlap; from
sample ``block_size`` on the output is identical to ``atob_foa``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from minimappr.spatial_audio.linear_atob import atob_foa

FIRST_ORDER_BED_CHANNEL_COUNT = 4


@dataclass(frozen=True, slots=True)
class ChunkedFirstOrderBedConfig:
    """``chunk_samples``: output samples per A-to-B call (rounded down to a multiple of the
    hop). 30 s at 48 kHz keeps the working set near 100 MB. ``block_size`` is the A-to-B FFT
    size; R8's default so the zero-object bed equals the plain A-to-B bed."""

    chunk_samples: int = 1_440_000
    block_size: int = 4096

    def __post_init__(self) -> None:
        if self.block_size <= 0 or self.block_size & (self.block_size - 1):
            raise ValueError("block_size must be a positive power of two")
        if self.chunk_samples < self.block_size:
            raise ValueError("chunk_samples must be >= block_size")


DEFAULT_CHUNKED_FIRST_ORDER_BED_CONFIG = ChunkedFirstOrderBedConfig()


def chunked_first_order_bed(
    microphone_signals: NDArray[np.floating],
    sample_rate_hz: int,
    microphone_positions_m: NDArray[np.float64],
    *,
    output_path: Path | None = None,
    config: ChunkedFirstOrderBedConfig = DEFAULT_CHUNKED_FIRST_ORDER_BED_CONFIG,
) -> NDArray[np.float32]:
    """``atob_foa(signals, rate, block_size=config.block_size, mic_positions_m=...)`` without its start transient."""
    signals = microphone_signals
    sample_count = int(signals.shape[1])
    hop = config.block_size // 2  # atob_foa's default hop
    chunk = max(hop, (config.chunk_samples // hop) * hop)
    margin = config.block_size
    shape = (FIRST_ORDER_BED_CHANNEL_COUNT, sample_count)
    if output_path is None:
        bed: NDArray[np.float32] = np.zeros(shape, dtype=np.float32)
    else:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        bed = np.lib.format.open_memmap(Path(output_path), mode="w+", dtype=np.float32, shape=shape)
    for chunk_start in range(0, sample_count, chunk):
        chunk_stop = min(chunk_start + chunk, sample_count)
        context_start = chunk_start - margin  # negative for the first chunk: leading zeros
        context_stop = min(sample_count, chunk_stop + margin)
        context = np.asarray(signals[:, max(0, context_start) : context_stop], dtype=np.float32)
        if context_start < 0:
            context = np.concatenate((np.zeros((context.shape[0], -context_start), dtype=np.float32), context), axis=1)
        encoded = atob_foa(
            context, int(sample_rate_hz), block_size=config.block_size, mic_positions_m=microphone_positions_m
        )
        bed[:, chunk_start:chunk_stop] = encoded[:, chunk_start - context_start : chunk_stop - context_start]
    if isinstance(bed, np.memmap):
        bed.flush()
    return bed
