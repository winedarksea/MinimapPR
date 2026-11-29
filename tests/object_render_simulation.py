"""Shared simulation helpers for the object_render extractor tests.

Scenes are rendered with the *nominal* manifold (the same near-field
steering model the extractor uses), applied as an exact frequency-domain
filter over the whole zero-padded signal. That is probe C's "nominal = true"
condition the R4 gates are defined on.
"""

from __future__ import annotations

import numpy as np

from minimappr.object_render.extractor_tuning import default_object_extraction_config
from minimappr.object_render.steering_vectors import centroid_relative_microphone_positions, near_field_steering_vectors
from minimappr.object_render.types import (
    ActivityInterval,
    SourceDirectionSample,
    SourceTrajectory,
    TrajectoryOrigin,
)
from minimappr.spatial_audio.ambisonic_convention import unit_direction_from_azimuth_elevation
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M, SPEED_OF_SOUND_MPS

SAMPLE_RATE_HZ = 48_000
NODE_ID = "node-a"
START_TIME_NS = 1_700_000_000_000_000_000
NANOSECONDS_PER_SECOND = 1_000_000_000
MICROPHONE_POSITIONS_M = SIRITH_MIC_POSITIONS_M
CENTRED_POSITIONS_M = centroid_relative_microphone_positions(SIRITH_MIC_POSITIONS_M)


def source_position(azimuth_deg: float, elevation_deg: float, distance_m: float) -> np.ndarray:
    return unit_direction_from_azimuth_elevation(np.radians(azimuth_deg), np.radians(elevation_deg)) * distance_m


def render_source_to_microphones(
    dry_signal: np.ndarray,
    position_m: np.ndarray,
    microphone_positions_centred_m: np.ndarray = CENTRED_POSITIONS_M,
    *,
    capsule_gains: np.ndarray | None = None,
    capsule_phases_rad: np.ndarray | None = None,
) -> np.ndarray:
    """(M, n) capsule signals of a static source; ``dry_signal`` is the centroid pressure."""
    sample_count = dry_signal.size
    fft_size = 1 << int(np.ceil(np.log2(sample_count + 4096)))
    spectrum = np.fft.rfft(dry_signal, n=fft_size)
    frequencies = np.fft.rfftfreq(fft_size, d=1.0 / SAMPLE_RATE_HZ)
    steering = near_field_steering_vectors(position_m[None, :], frequencies, microphone_positions_centred_m, SPEED_OF_SOUND_MPS)[0]
    if capsule_gains is not None:
        steering = steering * capsule_gains[None, :]
    if capsule_phases_rad is not None:
        steering = steering * np.exp(1j * capsule_phases_rad)[None, :]
    return np.fft.irfft(steering.T * spectrum[None, :], n=fft_size, axis=1)[:, :sample_count]


def band_limited_noise(rng: np.random.Generator, sample_count: int, low_hz: float, high_hz: float) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(sample_count))
    frequencies = np.fft.rfftfreq(sample_count, d=1.0 / SAMPLE_RATE_HZ)
    spectrum[(frequencies < low_hz) | (frequencies > high_hz)] = 0.0
    signal = np.fft.irfft(spectrum, n=sample_count)
    return signal / np.std(signal)


def gated_signal(signal: np.ndarray, active_spans_s: list[tuple[float, float]]) -> np.ndarray:
    gate = np.zeros(signal.size)
    for start_s, end_s in active_spans_s:
        gate[int(start_s * SAMPLE_RATE_HZ) : int(end_s * SAMPLE_RATE_HZ)] = 1.0
    return signal * gate


def static_trajectory(
    source_id: str,
    azimuth_deg: float,
    elevation_deg: float,
    distance_m: float,
    active_spans_s: list[tuple[float, float]],
    *,
    node_id: str = NODE_ID,
) -> SourceTrajectory:
    sample = SourceDirectionSample(
        time_ns=START_TIME_NS,
        node_local_azimuth_deg=azimuth_deg,
        node_local_elevation_deg=elevation_deg,
        node_local_distance_m=distance_m,
        listener_azimuth_deg=azimuth_deg,
        listener_elevation_deg=elevation_deg,
        listener_distance_m=distance_m,
        distance_observed=True,
    )
    intervals = tuple(
        ActivityInterval(
            START_TIME_NS + int(start_s * NANOSECONDS_PER_SECOND), START_TIME_NS + int(end_s * NANOSECONDS_PER_SECOND)
        )
        for start_s, end_s in active_spans_s
    )
    return SourceTrajectory(
        source_id=source_id,
        track_id=None,
        node_id=node_id,
        origin=TrajectoryOrigin.OFFLINE_ONSET_LOCALIZER,
        samples=(sample,),
        activity_intervals=intervals,
    )


def extraction_config(**overrides):
    from dataclasses import replace

    return replace(default_object_extraction_config(), **overrides)


def energy_db(signal: np.ndarray) -> float:
    return 10.0 * np.log10(float(np.mean(np.square(signal, dtype=np.float64))) + 1e-30)
