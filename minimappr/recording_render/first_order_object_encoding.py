"""Encode rendered object stems into the first-order residual bed (interim scene).

Until R9's third-order mixdown is wired (R13), the IAMF/AmbiX outputs carry one
first-order scene: residual bed + every stem panned along its listener-frame
trajectory. Because the residual already had each stem's microphone image
removed, bed + encoded objects keep every source exactly once, now at a
point-source direction instead of smeared across the bed.

The stems are already activity-gated (with the extractor's fade), so only the
direction is applied here; gains are interpolated linearly between block
centres to avoid zipper noise on moving sources.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from minimappr.recording_render.single_node_object_render import RenderedSourceObject
from minimappr.spatial_audio.ambisonic_convention import (
    ambisonic_channel_count_for_order,
    ambisonic_encoding_gains_for_direction_vector,
)

FIRST_ORDER = 1
NANOSECONDS_PER_SECOND = 1_000_000_000


def encode_objects_into_first_order_scene(
    residual_bed_ambix: NDArray[np.float32],
    objects: Sequence[RenderedSourceObject],
    *,
    sample_rate_hz: int,
    start_time_ns: int,
) -> NDArray[np.float32]:
    """``residual_bed + sum_k Y1(direction_k(t)) * s_k(t)`` as float32 (4, n)."""
    channel_count = ambisonic_channel_count_for_order(FIRST_ORDER)
    bed = np.asarray(residual_bed_ambix, dtype=np.float64)
    if bed.ndim != 2 or bed.shape[0] != channel_count:
        raise ValueError(f"residual bed must be ({channel_count}, samples), got {bed.shape}")
    scene = bed.copy()
    sample_count = bed.shape[1]
    sample_times_ns = start_time_ns + np.arange(sample_count, dtype=np.float64) * (NANOSECONDS_PER_SECOND / sample_rate_hz)
    for rendered in objects:
        stem = np.asarray(rendered.stem.samples, dtype=np.float64)
        if stem.shape != (sample_count,):
            raise ValueError(f"stem {rendered.source_id!r} has {stem.shape}, expected ({sample_count},)")
        directions = rendered.block_directions
        block_gains = ambisonic_encoding_gains_for_direction_vector(directions.listener_unit_direction, FIRST_ORDER)
        block_times = directions.block_times_ns.astype(np.float64)
        for channel in range(channel_count):
            scene[channel] += np.interp(sample_times_ns, block_times, block_gains[:, channel]) * stem
    return scene.astype(np.float32)
