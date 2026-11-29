"""Microphone-domain residual: ``x_res = x - sum_k d_k * s_k``.

Each stem is re-projected to the capsules through its own per-frame
steering vector, bin by bin on the extractor's STFT grid, and subtracted from
the capture. The residual is then A-to-B'd into the bed by the renderer.

Which stem estimate is re-projected: the *delivered* stem (after the Wiener
post-filter and the activity gate with fades), not the raw LCMV output. That
choice makes ``residual + sum_k reprojection_k == x`` hold by construction to
float precision: whatever the post-filter or gate removed from an object stays
in the bed, so no energy is lost or duplicated between bed and objects (plan:
"bed + objects reproduce the capture by construction"). With zero stems the
residual is the input unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from minimappr.object_render.steering_vectors import ArraySteeringGeometry
from minimappr.object_render.stft_block_processing import (
    StftFrameGrid,
    analyse_frame_block,
    iterate_frame_blocks,
    overlap_add_frame_block,
)


@dataclass(frozen=True, slots=True, eq=False)
class StemReprojectionInput:
    """A delivered mono stem and the centroid-relative source position per STFT frame."""

    samples: NDArray[np.float32]
    source_positions_per_frame: NDArray[np.float64]


def _reproject_into(
    stem: StemReprojectionInput,
    grid: StftFrameGrid,
    geometry: ArraySteeringGeometry,
    frames_per_block: int,
    output: NDArray[np.floating],
    *,
    subtract: bool,
) -> None:
    if stem.samples.shape != (grid.sample_count,):
        raise ValueError(f"stem length {stem.samples.shape} does not match {grid.sample_count} samples")
    if stem.source_positions_per_frame.shape != (grid.frame_count, 3):
        raise ValueError("source_positions_per_frame must be (frame_count, 3)")
    mono = stem.samples[None, :]
    for first_frame, block_frame_count in iterate_frame_blocks(grid, frames_per_block):
        stem_spectra = analyse_frame_block(mono, grid, first_frame, block_frame_count)[0]
        if not np.any(stem_spectra):
            continue
        positions = stem.source_positions_per_frame[first_frame : first_frame + block_frame_count]
        steering = geometry.steering_per_frame(positions)
        microphone_spectra = np.transpose(steering, (2, 0, 1)) * stem_spectra[None, :, :]
        overlap_add_frame_block(microphone_spectra, grid, first_frame, output, subtract=subtract)


def reprojected_stem_microphone_signals(
    stem: StemReprojectionInput,
    grid: StftFrameGrid,
    geometry: ArraySteeringGeometry,
    frames_per_block: int,
) -> NDArray[np.float32]:
    """``d_k * s_k`` at the capsules, shape (M, samples). Diagnostic / test use."""
    output = np.zeros((geometry.channel_count, grid.sample_count), dtype=np.float32)
    _reproject_into(stem, grid, geometry, frames_per_block, output, subtract=False)
    return output


def microphone_domain_residual(
    microphone_signals: NDArray[np.floating],
    stems: Sequence[StemReprojectionInput],
    grid: StftFrameGrid,
    geometry: ArraySteeringGeometry,
    frames_per_block: int,
) -> NDArray[np.float32]:
    """Residual (M, samples) float32; streamed block by block, one copy of the input."""
    signals = np.asarray(microphone_signals)
    if signals.shape != (geometry.channel_count, grid.sample_count):
        raise ValueError(f"microphone signals {signals.shape} do not match geometry/grid")
    residual = np.array(signals, dtype=np.float32, copy=True)
    for stem in stems:
        _reproject_into(stem, grid, geometry, frames_per_block, residual, subtract=True)
    return residual
