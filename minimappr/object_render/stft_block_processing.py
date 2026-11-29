"""Block-streamed STFT analysis / weighted-overlap-add synthesis for the extractor.

Why a custom WOLA instead of ``scipy.signal.stft``: the extractor must run on
30-minute recordings without materialising the whole spectrogram, and the
stem, its re-projection and the residual must share one exact frame grid.

Frame grid contract (shared by every object_render module):
* The signal is virtually zero-padded by ``stft_size - stft_hop`` samples on the
  left, so frame ``t`` covers real samples ``[t*hop - (size - hop), t*hop + hop)``.
* ``stft_size % stft_hop == 0`` and the sqrt-periodic-Hann analysis/synthesis
  pair then sums to a constant envelope at every real sample, so analysis
  followed by synthesis reproduces the input to float precision.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

# Envelope must be flat to this relative tolerance for perfect reconstruction.
_ENVELOPE_FLATNESS_RELATIVE_TOLERANCE = 1e-9


@dataclass(frozen=True, slots=True)
class StftFrameGrid:
    """Frame layout of one signal of ``sample_count`` samples."""

    stft_size: int
    stft_hop: int
    sample_count: int

    def __post_init__(self) -> None:
        if self.stft_size < 2 or self.stft_hop <= 0 or self.stft_hop > self.stft_size:
            raise ValueError(f"invalid STFT size/hop {self.stft_size}/{self.stft_hop}")
        if self.stft_size % self.stft_hop != 0:
            raise ValueError("stft_size must be a multiple of stft_hop for exact WOLA reconstruction")
        if self.stft_size // self.stft_hop < 2:
            raise ValueError("sqrt-Hann WOLA needs at least 50% overlap (size >= 2*hop)")
        if self.sample_count < 0:
            raise ValueError("sample_count must be >= 0")

    @property
    def left_padding_samples(self) -> int:
        return self.stft_size - self.stft_hop

    @property
    def frame_count(self) -> int:
        if self.sample_count == 0:
            return 0
        return (self.left_padding_samples + self.sample_count - 1) // self.stft_hop + 1

    @property
    def bin_count(self) -> int:
        return self.stft_size // 2 + 1

    def frame_start_samples(self, frame_indices: NDArray[np.int64]) -> NDArray[np.int64]:
        """First real sample index (may be negative) each frame covers."""
        return np.asarray(frame_indices, dtype=np.int64) * self.stft_hop - self.left_padding_samples

    def frame_center_samples(self, frame_indices: NDArray[np.int64]) -> NDArray[np.float64]:
        return self.frame_start_samples(frame_indices).astype(np.float64) + self.stft_size / 2.0

    def bin_frequencies_hz(self, sample_rate_hz: float) -> NDArray[np.float64]:
        return np.fft.rfftfreq(self.stft_size, d=1.0 / float(sample_rate_hz))


def sqrt_periodic_hann_window(stft_size: int) -> NDArray[np.float64]:
    sample_index = np.arange(stft_size, dtype=np.float64)
    return np.sqrt(0.5 - 0.5 * np.cos(2.0 * np.pi * sample_index / stft_size))


def wola_synthesis_window(grid: StftFrameGrid) -> NDArray[np.float64]:
    """Synthesis window already divided by the (flat) overlap envelope."""
    window = sqrt_periodic_hann_window(grid.stft_size)
    squared = window * window
    envelope = squared.reshape(grid.stft_size // grid.stft_hop, grid.stft_hop).sum(axis=0)
    if np.ptp(envelope) > _ENVELOPE_FLATNESS_RELATIVE_TOLERANCE * float(envelope.mean()):
        raise ValueError("analysis/synthesis envelope is not flat for this size/hop")
    return window / float(envelope.mean())


def _frame_block_samples(
    signals: NDArray[np.floating],
    grid: StftFrameGrid,
    first_frame: int,
    block_frame_count: int,
) -> NDArray[np.float64]:
    """Real-sample span of a frame block, zero-filled outside the signal: (channels, span)."""
    span_start = int(grid.frame_start_samples(np.array([first_frame]))[0])
    span_length = (block_frame_count - 1) * grid.stft_hop + grid.stft_size
    block = np.zeros((signals.shape[0], span_length), dtype=np.float64)
    copy_start = max(span_start, 0)
    copy_end = min(span_start + span_length, grid.sample_count)
    if copy_end > copy_start:
        block[:, copy_start - span_start : copy_end - span_start] = signals[:, copy_start:copy_end]
    return block


def analyse_frame_block(
    signals: NDArray[np.floating],
    grid: StftFrameGrid,
    first_frame: int,
    block_frame_count: int,
) -> NDArray[np.complex128]:
    """STFT of frames ``[first_frame, first_frame + block_frame_count)``: (channels, frames, bins)."""
    block = _frame_block_samples(signals, grid, first_frame, block_frame_count)
    frame_offsets = np.arange(block_frame_count)[:, None] * grid.stft_hop + np.arange(grid.stft_size)[None, :]
    framed = block[:, frame_offsets] * sqrt_periodic_hann_window(grid.stft_size)[None, None, :]
    return np.fft.rfft(framed, axis=-1)


def iterate_frame_blocks(grid: StftFrameGrid, frames_per_block: int) -> Iterator[tuple[int, int]]:
    """Yield ``(first_frame, block_frame_count)`` covering the whole grid."""
    if frames_per_block <= 0:
        raise ValueError("frames_per_block must be > 0")
    for first_frame in range(0, grid.frame_count, frames_per_block):
        yield first_frame, min(frames_per_block, grid.frame_count - first_frame)


def overlap_add_frame_block(
    spectra: NDArray[np.complex128],
    grid: StftFrameGrid,
    first_frame: int,
    output: NDArray[np.floating],
    *,
    subtract: bool = False,
) -> None:
    """Synthesise ``spectra`` (channels, frames, bins) and add (or subtract) into ``output``.

    Overlapping tails of neighbouring blocks accumulate directly in ``output``,
    so blocks may be processed in any order and memory stays one block.
    """
    block_frame_count = spectra.shape[1]
    frames = np.fft.irfft(spectra, n=grid.stft_size, axis=-1) * wola_synthesis_window(grid)[None, None, :]
    span_length = (block_frame_count - 1) * grid.stft_hop + grid.stft_size
    span = np.zeros((spectra.shape[0], span_length), dtype=np.float64)
    for frame_offset in range(grid.stft_size // grid.stft_hop):
        # Frames sharing a residue class never overlap each other: one strided add per class.
        selected = frames[:, frame_offset :: grid.stft_size // grid.stft_hop, :]
        if selected.shape[1] == 0:
            continue
        stride = grid.stft_size
        start = frame_offset * grid.stft_hop
        length = selected.shape[1] * stride
        span[:, start : start + length] += selected.reshape(spectra.shape[0], length)
    span_start = int(grid.frame_start_samples(np.array([first_frame]))[0])
    copy_start = max(span_start, 0)
    copy_end = min(span_start + span_length, grid.sample_count)
    if copy_end <= copy_start:
        return
    contribution = span[:, copy_start - span_start : copy_end - span_start]
    if subtract:
        output[:, copy_start:copy_end] -= contribution.astype(output.dtype, copy=False)
    else:
        output[:, copy_start:copy_end] += contribution.astype(output.dtype, copy=False)
