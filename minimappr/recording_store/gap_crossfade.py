"""Gap detection and raised-cosine fades at gap edges.

A gap (lost packets, a node that stopped sending) is rendered as silence. A
hard cut between audio and silence clicks, so the covered audio is faded out
over ``fade_samples`` before each gap and faded back in after it with a
raised-cosine ramp: the signal crossfades with the silence. Fades only happen
at real coverage transitions inside the array; array ends are not gap edges,
so a caller rendering a block with ``fade_samples`` of margin on each side
gets exactly the gains of the whole-recording result. A covered run shorter
than two fades gets the product of both ramps.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class CoverageGap(NamedTuple):
    """A run of uncovered samples, as array indices ``[start_index, start_index + sample_count)``."""

    start_index: int
    sample_count: int


def find_coverage_gaps(coverage: np.ndarray) -> list[CoverageGap]:
    """Runs of ``False`` in a boolean coverage mask."""
    coverage = np.asarray(coverage, dtype=np.bool_)
    if coverage.size == 0:
        return []
    padded_missing = np.concatenate(([False], ~coverage, [False])).astype(np.int8)
    edges = np.diff(padded_missing)
    gap_starts = np.flatnonzero(edges == 1)
    gap_ends = np.flatnonzero(edges == -1)
    return [CoverageGap(int(start), int(end - start)) for start, end in zip(gap_starts, gap_ends, strict=True)]


def raised_cosine_ramp(fade_samples: int) -> np.ndarray:
    """Rising gains in (0, 1), sampled at half-sample offsets so neither end is exactly 0 or 1."""
    sample_positions = (np.arange(fade_samples, dtype=np.float64) + 0.5) / fade_samples
    return (0.5 * (1.0 - np.cos(np.pi * sample_positions))).astype(np.float32)


def gap_edge_fade_gains(coverage: np.ndarray, fade_samples: int) -> np.ndarray:
    """Per-sample gain: 0 inside gaps, ramps beside them, 1 elsewhere."""
    coverage = np.asarray(coverage, dtype=np.bool_)
    gains = coverage.astype(np.float32)
    if fade_samples <= 0 or coverage.size == 0:
        return gains
    ramp = raised_cosine_ramp(fade_samples)
    for gap in find_coverage_gaps(coverage):
        gap_end = gap.start_index + gap.sample_count
        fade_out_start = max(0, gap.start_index - fade_samples)
        if gap.start_index > 0:
            fade_out_length = gap.start_index - fade_out_start
            gains[fade_out_start : gap.start_index] *= ramp[::-1][fade_samples - fade_out_length :]
        if gap_end < coverage.size:
            fade_in_end = min(coverage.size, gap_end + fade_samples)
            gains[gap_end:fade_in_end] *= ramp[: fade_in_end - gap_end]
    return gains


def apply_gap_crossfades(samples: np.ndarray, coverage: np.ndarray, fade_samples: int) -> np.ndarray:
    """``samples`` (``(channels, n)`` or ``(n,)``) with gaps silenced and their edges faded."""
    samples = np.asarray(samples, dtype=np.float32)
    gains = gap_edge_fade_gains(coverage, fade_samples)
    if gains.shape[-1] != samples.shape[-1]:
        raise ValueError("coverage length must match the sample axis")
    return samples * gains
