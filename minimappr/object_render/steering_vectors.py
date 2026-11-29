"""Near-field steering vectors in the node-local frame.

Reference point: the capsule centroid (the same origin the A-to-B bed uses,
``spatial_audio.geometry.centroid_corrected_positions``). Node-local source
positions from ``SourceTrajectory`` samples (already rotated into the node
frame with ``world_to_node_local`` by R5) are interpreted relative to that
centroid. A steering vector maps the source signal *as it would arrive at the
centroid* to each capsule:

    d_m(f) = (r_0 / r_m) * exp(-j 2 pi f (r_m - r_0) / c)

so ``d = 1`` on every capsule for a source at the centroid's distance, and a
distortionless beamformer (``w^H d = 1``) outputs the centroid pressure. This
matches the probe-C model (``probe_null_onset/lcmv_common.py``).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from minimappr.object_render.types import SourceTrajectory
from minimappr.spatial_audio.ambisonic_convention import unit_direction_from_azimuth_elevation
from minimappr.spatial_audio.geometry import centroid_corrected_positions

_NANOSECONDS_PER_SECOND = 1_000_000_000


def centroid_relative_microphone_positions(microphone_positions_m: NDArray[np.float64]) -> NDArray[np.float64]:
    positions = np.asarray(microphone_positions_m, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 2:
        raise ValueError(f"microphone positions must be (M>=2, 3), got {positions.shape}")
    centred, _ = centroid_corrected_positions(positions)
    return centred


def near_field_steering_vectors(
    source_positions_m: NDArray[np.float64],
    frequencies_hz: NDArray[np.float64],
    centred_microphone_positions_m: NDArray[np.float64],
    speed_of_sound_mps: float,
) -> NDArray[np.complex128]:
    """Steering for ``P`` centroid-relative source positions: shape (P, F, M)."""
    sources = np.atleast_2d(np.asarray(source_positions_m, dtype=np.float64))
    reference_distance = np.linalg.norm(sources, axis=1)
    if np.any(reference_distance <= 0.0):
        raise ValueError("source position coincides with the array centroid")
    capsule_distance = np.linalg.norm(sources[:, None, :] - centred_microphone_positions_m[None, :, :], axis=2)
    amplitude = reference_distance[:, None] / capsule_distance
    excess_delay_s = (capsule_distance - reference_distance[:, None]) / speed_of_sound_mps
    phase = -2j * np.pi * np.asarray(frequencies_hz, dtype=np.float64)[None, :, None] * excess_delay_s[:, None, :]
    return amplitude[:, None, :] * np.exp(phase)


def _trajectory_sample_arrays(trajectory: SourceTrajectory) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not trajectory.samples:
        raise ValueError(f"trajectory {trajectory.source_id!r} has no direction samples")
    ordered = sorted(trajectory.samples, key=lambda sample: sample.time_ns)
    times_ns = np.array([sample.time_ns for sample in ordered], dtype=np.float64)
    azimuth = np.radians([sample.node_local_azimuth_deg for sample in ordered])
    elevation = np.radians([sample.node_local_elevation_deg for sample in ordered])
    distance = np.array([sample.node_local_distance_m for sample in ordered], dtype=np.float64)
    if np.any(~np.isfinite(distance)) or np.any(distance <= 0.0):
        raise ValueError(f"trajectory {trajectory.source_id!r} has a non-positive distance")
    positions = unit_direction_from_azimuth_elevation(azimuth, elevation) * distance[:, None]
    return times_ns, positions


def source_positions_at_times(
    trajectory: SourceTrajectory,
    query_times_ns: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Node-local (centroid-relative) source positions at ``query_times_ns``: (Q, 3).

    Direction and distance are interpolated separately (direction as a
    renormalised chord, distance linearly) and held constant beyond the first
    and last samples.
    """
    times_ns, positions = _trajectory_sample_arrays(trajectory)
    query = np.asarray(query_times_ns, dtype=np.float64)
    distance = np.linalg.norm(positions, axis=1)
    directions = positions / distance[:, None]
    if times_ns.size == 1:
        return np.broadcast_to(positions[0], (query.size, 3)).copy()
    interpolated_direction = np.stack(
        [np.interp(query, times_ns, directions[:, axis]) for axis in range(3)], axis=1
    )
    norms = np.linalg.norm(interpolated_direction, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError(f"trajectory {trajectory.source_id!r} interpolates through antipodal samples")
    interpolated_distance = np.interp(query, times_ns, distance)
    return interpolated_direction / norms[:, None] * interpolated_distance[:, None]


def frame_center_times_ns(
    frame_center_samples: NDArray[np.float64],
    start_time_ns: int,
    sample_rate_hz: int,
) -> NDArray[np.float64]:
    return float(start_time_ns) + frame_center_samples * (_NANOSECONDS_PER_SECOND / float(sample_rate_hz))


def angular_separation_deg(first_positions_m: NDArray[np.float64], second_positions_m: NDArray[np.float64]) -> NDArray[np.float64]:
    """Great-circle angle between two sets of positions seen from the centroid."""
    first = np.atleast_2d(first_positions_m)
    second = np.atleast_2d(second_positions_m)
    cosine = np.sum(first * second, axis=1) / (np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


class ArraySteeringGeometry:
    """Capsule layout + STFT bin frequencies: per-frame steering lookups for one node."""

    def __init__(
        self,
        microphone_positions_node_local_m: NDArray[np.float64],
        frequencies_hz: NDArray[np.float64],
        speed_of_sound_mps: float,
    ) -> None:
        self.centred_microphone_positions_m = centroid_relative_microphone_positions(microphone_positions_node_local_m)
        self.frequencies_hz = np.asarray(frequencies_hz, dtype=np.float64)
        self.speed_of_sound_mps = float(speed_of_sound_mps)

    @property
    def channel_count(self) -> int:
        return int(self.centred_microphone_positions_m.shape[0])

    def steering(self, source_positions_m: NDArray[np.float64]) -> NDArray[np.complex128]:
        """(P, F, M) for (P, 3) positions."""
        return near_field_steering_vectors(
            source_positions_m, self.frequencies_hz, self.centred_microphone_positions_m, self.speed_of_sound_mps
        )

    def steering_per_frame(self, positions_per_frame: NDArray[np.float64]) -> NDArray[np.complex128]:
        """(B, F, M) for (B, 3) per-frame positions; identical positions are computed once."""
        unique_positions, inverse = np.unique(positions_per_frame, axis=0, return_inverse=True)
        return self.steering(unique_positions)[np.asarray(inverse).reshape(-1)]
