"""Shared builders for the third-order mixdown / conditioning / IAMF tests."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from minimappr.export.third_order_mixdown import (
    ArrayFirstOrderBedSource,
    ThirdOrderMixdown,
    ThirdOrderMixdownRenderConfig,
    ThirdOrderMixdownTimeline,
    ThirdOrderObjectStem,
)
from minimappr.object_render.listener_frame_trajectory_resampling import resample_trajectory_to_block_times
from minimappr.object_render.types import (
    ActivityInterval,
    SourceDirectionSample,
    SourceTrajectory,
    TrajectoryOrigin,
)

SAMPLE_RATE_HZ = 48000
TIMELINE_START_NS = 1_700_000_000_000_000_000
NANOSECONDS_PER_SECOND = 1_000_000_000
TRAJECTORY_BLOCK_SAMPLES = 256
NOMINAL_DISTANCE_M = 10.0
ACTIVITY_FADE_MS = 20.0


def band_limited_noise(sample_count: int, *, seed: int, amplitude: float = 0.1) -> np.ndarray:
    sos = butter(4, [500.0, 4000.0], btype="band", fs=SAMPLE_RATE_HZ, output="sos")
    noise = sosfilt(sos, np.random.default_rng(seed).standard_normal(sample_count))
    return (amplitude * noise / np.max(np.abs(noise))).astype(np.float32)


def object_stem_along_directions(
    source_id: str,
    samples: np.ndarray,
    start_time_ns: int,
    directions_deg: list[tuple[float, float]],
) -> ThirdOrderObjectStem:
    """Object active for its whole stem; ``directions_deg`` spread evenly over its span."""
    duration_ns = int(samples.shape[0]) * NANOSECONDS_PER_SECOND // SAMPLE_RATE_HZ
    times = np.linspace(start_time_ns, start_time_ns + duration_ns, len(directions_deg)).astype(np.int64)
    direction_samples = tuple(
        SourceDirectionSample(
            time_ns=int(time_ns),
            node_local_azimuth_deg=azimuth,
            node_local_elevation_deg=elevation,
            node_local_distance_m=NOMINAL_DISTANCE_M,
            listener_azimuth_deg=azimuth,
            listener_elevation_deg=elevation,
            listener_distance_m=NOMINAL_DISTANCE_M,
            distance_observed=False,
        )
        for time_ns, (azimuth, elevation) in zip(times, directions_deg)
    )
    trajectory = SourceTrajectory(
        source_id=source_id,
        track_id=None,
        node_id="node-a",
        origin=TrajectoryOrigin.OFFLINE_ONSET_LOCALIZER,
        samples=direction_samples,
        activity_intervals=(ActivityInterval(start_time_ns, start_time_ns + duration_ns),),
    )
    block_step_ns = TRAJECTORY_BLOCK_SAMPLES * NANOSECONDS_PER_SECOND // SAMPLE_RATE_HZ
    block_times = np.arange(start_time_ns, start_time_ns + duration_ns, block_step_ns, dtype=np.int64)
    resampled = resample_trajectory_to_block_times(trajectory, block_times, activity_fade_ms=ACTIVITY_FADE_MS)
    return ThirdOrderObjectStem(source_id, samples, start_time_ns, resampled)


def segment_start_ns(segment_index: int, segment_samples: int) -> int:
    return TIMELINE_START_NS + segment_index * segment_samples * NANOSECONDS_PER_SECOND // SAMPLE_RATE_HZ


def sequential_static_objects_mixdown(
    directions_deg: list[tuple[float, float]],
    *,
    segment_samples: int = SAMPLE_RATE_HZ,
    bed: np.ndarray | None = None,
    config: ThirdOrderMixdownRenderConfig | None = None,
) -> ThirdOrderMixdown:
    """One static object per direction, each alone in its own consecutive segment."""
    total = segment_samples * len(directions_deg)
    objects = [
        object_stem_along_directions(
            f"object-{index}",
            band_limited_noise(segment_samples, seed=index + 1),
            segment_start_ns(index, segment_samples),
            [direction, direction],
        )
        for index, direction in enumerate(directions_deg)
    ]
    bed_samples = np.zeros((4, total), dtype=np.float32) if bed is None else bed
    return ThirdOrderMixdown(
        ArrayFirstOrderBedSource(bed_samples),
        objects,
        ThirdOrderMixdownTimeline(TIMELINE_START_NS, SAMPLE_RATE_HZ),
        config or ThirdOrderMixdownRenderConfig(),
    )
