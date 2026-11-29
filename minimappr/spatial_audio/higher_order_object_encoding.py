"""Encode a mono object stem along a trajectory into AmbiX up to order 3.

Gains are evaluated at block edges (direction slerped between waypoints) and
linearly interpolated per sample inside each block. Evaluating spherical
harmonics only at block edges keeps a 30-minute 48 kHz stem cheap while the
per-sample gain ramp avoids zipper noise on moving sources.

Trajectory waypoints are ``(sample_index, direction_xyz)`` pairs in the
listener frame of :mod:`ambisonic_convention`. The direction is held before
the first and after the last waypoint.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from minimappr.spatial_audio.ambisonic_convention import (
    ambisonic_channel_count_for_order,
    real_sn3d_spherical_harmonics_from_unit_direction,
)

DirectionWaypoint = tuple[int, tuple[float, float, float]]


@dataclass(frozen=True, slots=True)
class ObjectEncodingConfig:
    """Object encoder settings.

    ambisonic_order: 3 -> 16 ACN channels (the third-order export target).
    gain_interpolation_block_samples: 256 samples = 5.3 ms at 48 kHz, well
        below the rate at which tracked birds change bearing audibly.
    processing_chunk_blocks: blocks rendered per vectorised chunk; bounds
        peak memory to chunk * block * channels float64 values (~33 MB).
    """

    ambisonic_order: int = 3
    gain_interpolation_block_samples: int = 256
    processing_chunk_blocks: int = 1024


DEFAULT_OBJECT_ENCODING_CONFIG = ObjectEncodingConfig()

_SLERP_LINEAR_DOT_THRESHOLD = 0.9995


def encode_mono_stem_along_trajectory(
    mono: NDArray[np.floating],
    waypoints: Sequence[DirectionWaypoint],
    *,
    n_samples: int | None = None,
    config: ObjectEncodingConfig = DEFAULT_OBJECT_ENCODING_CONFIG,
) -> NDArray[np.float32]:
    """Return ``((order+1)**2, n_samples)`` AmbiX rows for one moving object.

    Raises ``ValueError`` on an empty trajectory or a zero-length direction:
    an object without a direction must not be placed anywhere by default.
    """
    if config.gain_interpolation_block_samples <= 0:
        raise ValueError("gain_interpolation_block_samples must be positive")
    if config.processing_chunk_blocks <= 0:
        raise ValueError("processing_chunk_blocks must be positive")
    signal = np.asarray(mono, dtype=np.float64).reshape(-1)
    total_samples = signal.shape[0] if n_samples is None else int(n_samples)
    channel_count = ambisonic_channel_count_for_order(config.ambisonic_order)
    waypoint_samples, waypoint_directions = _validated_waypoints(waypoints)

    output = np.zeros((channel_count, total_samples), dtype=np.float32)
    usable_samples = min(total_samples, signal.shape[0])
    if usable_samples <= 0:
        return output

    block = int(config.gain_interpolation_block_samples)
    edge_samples = np.arange(0, usable_samples, block, dtype=np.int64)
    edge_samples = np.append(edge_samples, usable_samples)
    edge_directions = directions_at_samples(edge_samples, waypoint_samples, waypoint_directions)
    edge_gains = real_sn3d_spherical_harmonics_from_unit_direction(
        edge_directions, config.ambisonic_order
    )

    chunk_samples = block * int(config.processing_chunk_blocks)
    for chunk_start in range(0, usable_samples, chunk_samples):
        chunk_end = min(chunk_start + chunk_samples, usable_samples)
        sample_index = np.arange(chunk_start, chunk_end, dtype=np.int64)
        block_index = sample_index // block
        block_start = edge_samples[block_index]
        block_length = edge_samples[block_index + 1] - block_start
        fraction = (sample_index - block_start) / block_length
        gains = (
            edge_gains[block_index] * (1.0 - fraction)[:, np.newaxis]
            + edge_gains[block_index + 1] * fraction[:, np.newaxis]
        )
        output[:, chunk_start:chunk_end] = (gains * signal[chunk_start:chunk_end, np.newaxis]).T
    return output


def directions_at_samples(
    query_samples: NDArray[np.integer],
    waypoint_samples: NDArray[np.int64],
    waypoint_directions: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Slerp the waypoint directions to each query sample (held at the ends)."""
    queries = np.asarray(query_samples, dtype=np.float64)
    if waypoint_samples.shape[0] == 1:
        return np.repeat(waypoint_directions, queries.shape[0], axis=0)
    segment = np.clip(
        np.searchsorted(waypoint_samples, queries, side="right") - 1,
        0,
        waypoint_samples.shape[0] - 2,
    )
    span = (waypoint_samples[segment + 1] - waypoint_samples[segment]).astype(np.float64)
    fraction = np.clip((queries - waypoint_samples[segment]) / span, 0.0, 1.0)
    return slerp_unit_vector_arrays(
        waypoint_directions[segment], waypoint_directions[segment + 1], fraction
    )


def slerp_unit_vector_arrays(
    start: NDArray[np.float64],
    end: NDArray[np.float64],
    fraction: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Row-wise great-circle interpolation of unit vectors ``(N, 3)``.

    Antipodal pairs have no unique great circle; they are rejected upstream
    by :func:`_validated_waypoints`.
    """
    dot = np.clip(np.sum(start * end, axis=1), -1.0, 1.0)
    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    near_parallel = dot > _SLERP_LINEAR_DOT_THRESHOLD
    safe_sin = np.where(near_parallel, 1.0, sin_theta)
    start_weight = np.where(near_parallel, 1.0 - fraction, np.sin((1.0 - fraction) * theta) / safe_sin)
    end_weight = np.where(near_parallel, fraction, np.sin(fraction * theta) / safe_sin)
    blended = start * start_weight[:, np.newaxis] + end * end_weight[:, np.newaxis]
    return blended / np.linalg.norm(blended, axis=1, keepdims=True)


def _validated_waypoints(
    waypoints: Sequence[DirectionWaypoint],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    if not waypoints:
        raise ValueError("object trajectory has no waypoints")
    ordered = sorted(((int(sample), tuple(direction)) for sample, direction in waypoints), key=lambda item: item[0])
    samples = np.asarray([sample for sample, _ in ordered], dtype=np.int64)
    if np.any(np.diff(samples) <= 0):
        raise ValueError("object trajectory waypoints must have distinct sample indices")
    directions = np.asarray([direction for _, direction in ordered], dtype=np.float64)
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("object trajectory contains a zero-length direction")
    directions = directions / norms
    if directions.shape[0] > 1 and np.any(np.sum(directions[:-1] * directions[1:], axis=1) <= -1.0 + 1e-9):
        raise ValueError("consecutive trajectory waypoints are antipodal; slerp path is undefined")
    return samples, directions
