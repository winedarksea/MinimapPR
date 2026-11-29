"""Resample a ``SourceTrajectory`` onto render block times, with activity fades.

Directions are interpolated as unit vectors (normalised lerp) in both the
node-local and the listener frame, so a source crossing azimuth +/-180 deg moves
the short way instead of sweeping through the front. Distances interpolate
linearly; ``distance_observed`` stays True only when both neighbours observed it.

Activity handling (why: a direction must never sweep across a silent gap from
one call to the next, and object gain must not click):

* Inside an activity interval, only samples inside that interval are used; the
  first/last sample is held towards the interval edges (``HELD_AT_ACTIVITY_EDGE``).
* An activity interval with no direction sample of its own takes its direction
  from all samples and is flagged ``NO_SAMPLE_IN_ACTIVITY_INTERVAL`` (counted in
  the result, never silent).
* Outside all intervals the gain is 0 and the direction interpolates over all
  samples (``INACTIVE``), so a renderer may keep a stable pan position.
* Gain ramps with a raised cosine over ``activity_fade_ms`` inside each interval
  edge (the same constant the extractor gates with, ``ObjectExtractionConfig``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from minimappr.object_render.types import ActivityInterval, SourceDirectionSample, SourceTrajectory
from minimappr.spatial_audio.ambisonic_convention import (
    azimuth_elevation_from_unit_direction,
    unit_direction_from_azimuth_elevation,
)

NANOSECONDS_PER_MILLISECOND: int = 1_000_000
# Interpolating between (near-)opposite directions has no defined short path.
MINIMUM_INTERPOLATED_DIRECTION_NORM: float = 1e-6


class BlockDirectionProvenance(IntEnum):
    INTERPOLATED = 0
    HELD_AT_ACTIVITY_EDGE = 1
    NO_SAMPLE_IN_ACTIVITY_INTERVAL = 2
    INACTIVE = 3


@dataclass(frozen=True, slots=True, eq=False)
class ResampledSourceTrajectory:
    """Per-block arrays for one source (all length ``block_count``)."""

    source_id: str
    node_id: str
    block_times_ns: NDArray[np.int64]
    node_local_unit_direction: NDArray[np.float64]  # (n, 3)
    node_local_distance_m: NDArray[np.float64]
    listener_unit_direction: NDArray[np.float64]  # (n, 3)
    listener_distance_m: NDArray[np.float64]
    distance_observed: NDArray[np.bool_]
    activity_gain: NDArray[np.float64]  # [0, 1]
    direction_provenance: NDArray[np.int8]  # BlockDirectionProvenance values

    @property
    def block_count(self) -> int:
        return int(self.block_times_ns.shape[0])

    @property
    def listener_azimuth_deg(self) -> NDArray[np.float64]:
        return np.degrees(azimuth_elevation_from_unit_direction(self.listener_unit_direction)[0])

    @property
    def listener_elevation_deg(self) -> NDArray[np.float64]:
        return np.degrees(azimuth_elevation_from_unit_direction(self.listener_unit_direction)[1])

    @property
    def node_local_position_m(self) -> NDArray[np.float64]:
        """Near-field steering points for the extractor, (n, 3)."""
        return self.node_local_unit_direction * self.node_local_distance_m[:, None]

    def provenance_counts(self) -> dict[str, int]:
        return {
            provenance.name.lower(): int(np.count_nonzero(self.direction_provenance == provenance))
            for provenance in BlockDirectionProvenance
        }

    def direction_sample(self, block_index: int) -> SourceDirectionSample:
        node_az, node_el = azimuth_elevation_from_unit_direction(self.node_local_unit_direction[block_index])
        listener_az, listener_el = azimuth_elevation_from_unit_direction(self.listener_unit_direction[block_index])
        return SourceDirectionSample(
            time_ns=int(self.block_times_ns[block_index]),
            node_local_azimuth_deg=float(np.degrees(node_az)),
            node_local_elevation_deg=float(np.degrees(node_el)),
            node_local_distance_m=float(self.node_local_distance_m[block_index]),
            listener_azimuth_deg=float(np.degrees(listener_az)),
            listener_elevation_deg=float(np.degrees(listener_el)),
            listener_distance_m=float(self.listener_distance_m[block_index]),
            distance_observed=bool(self.distance_observed[block_index]),
        )


@dataclass(frozen=True, slots=True, eq=False)
class _SampleArrays:
    times_ns: NDArray[np.int64]
    node_unit: NDArray[np.float64]
    node_distance_m: NDArray[np.float64]
    listener_unit: NDArray[np.float64]
    listener_distance_m: NDArray[np.float64]
    distance_observed: NDArray[np.bool_]


def merge_activity_intervals(intervals: Sequence[ActivityInterval]) -> tuple[ActivityInterval, ...]:
    """Sorted, non-overlapping intervals (touching ones join)."""
    merged: list[ActivityInterval] = []
    for interval in sorted(intervals, key=lambda item: (item.start_ns, item.end_ns)):
        if interval.end_ns <= interval.start_ns:
            continue
        if merged and interval.start_ns <= merged[-1].end_ns:
            last = merged[-1]
            merged[-1] = ActivityInterval(last.start_ns, max(last.end_ns, interval.end_ns))
        else:
            merged.append(interval)
    return tuple(merged)


def activity_gain_at_times(
    block_times_ns: NDArray[np.int64],
    intervals: Sequence[ActivityInterval],
    activity_fade_ms: float,
) -> NDArray[np.float64]:
    """Raised-cosine gate: 0 outside intervals, ramps over ``activity_fade_ms`` inside each edge."""
    if not (math.isfinite(activity_fade_ms) and activity_fade_ms >= 0.0):
        raise ValueError(f"activity_fade_ms must be finite and >= 0, got {activity_fade_ms!r}")
    times = np.asarray(block_times_ns, dtype=np.int64)
    fade_ns = float(activity_fade_ms) * NANOSECONDS_PER_MILLISECOND
    gain = np.zeros(times.shape[0], dtype=np.float64)
    for interval in merge_activity_intervals(intervals):
        inside = (times >= interval.start_ns) & (times < interval.end_ns)
        if not np.any(inside):
            continue
        if fade_ns <= 0.0:
            gain[inside] = 1.0
            continue
        since_start = (times[inside] - interval.start_ns).astype(np.float64)
        until_end = (interval.end_ns - times[inside]).astype(np.float64)
        ramp = np.clip(np.minimum(since_start, until_end) / fade_ns, 0.0, 1.0)
        gain[inside] = 0.5 - 0.5 * np.cos(np.pi * ramp)
    return gain


def resample_trajectory_to_block_times(
    trajectory: SourceTrajectory,
    block_times_ns: Sequence[int] | NDArray[np.int64],
    *,
    activity_fade_ms: float,
) -> ResampledSourceTrajectory:
    if not trajectory.samples:
        raise ValueError(f"trajectory {trajectory.source_id!r} has no direction samples")
    if not trajectory.activity_intervals:
        raise ValueError(
            f"trajectory {trajectory.source_id!r} has no activity intervals; "
            "pass explicit intervals (an object with no activity would render silent)"
        )
    block_times = np.asarray(block_times_ns, dtype=np.int64)
    if block_times.ndim != 1:
        raise ValueError("block_times_ns must be one-dimensional")
    samples = _sample_arrays(trajectory.samples)
    intervals = merge_activity_intervals(trajectory.activity_intervals)

    count = block_times.shape[0]
    node_unit = np.empty((count, 3))
    node_distance = np.empty(count)
    listener_unit = np.empty((count, 3))
    listener_distance = np.empty(count)
    observed = np.empty(count, dtype=bool)
    provenance = np.full(count, BlockDirectionProvenance.INACTIVE, dtype=np.int8)

    def assign(mask: NDArray[np.bool_], subset: _SampleArrays) -> NDArray[np.bool_]:
        values, held = _interpolate_samples(block_times[mask], subset)
        node_unit[mask], node_distance[mask], listener_unit[mask], listener_distance[mask], observed[mask] = values
        return held

    inactive = np.ones(count, dtype=bool)
    for interval in intervals:
        mask = (block_times >= interval.start_ns) & (block_times < interval.end_ns)
        if not np.any(mask):
            continue
        inactive &= ~mask
        first = int(np.searchsorted(samples.times_ns, interval.start_ns, side="left"))
        stop = int(np.searchsorted(samples.times_ns, interval.end_ns, side="left"))
        if stop > first:
            held = assign(mask, _slice_samples(samples, first, stop))
            provenance[mask] = np.where(
                held, BlockDirectionProvenance.HELD_AT_ACTIVITY_EDGE, BlockDirectionProvenance.INTERPOLATED
            )
        else:
            assign(mask, samples)
            provenance[mask] = BlockDirectionProvenance.NO_SAMPLE_IN_ACTIVITY_INTERVAL
    if np.any(inactive):
        assign(inactive, samples)

    return ResampledSourceTrajectory(
        source_id=trajectory.source_id,
        node_id=trajectory.node_id,
        block_times_ns=block_times,
        node_local_unit_direction=node_unit,
        node_local_distance_m=node_distance,
        listener_unit_direction=listener_unit,
        listener_distance_m=listener_distance,
        distance_observed=observed,
        activity_gain=activity_gain_at_times(block_times, intervals, activity_fade_ms),
        direction_provenance=provenance,
    )


def _sample_arrays(samples: Sequence[SourceDirectionSample]) -> _SampleArrays:
    ordered = sorted(samples, key=lambda sample: sample.time_ns)
    times = np.array([sample.time_ns for sample in ordered], dtype=np.int64)
    if np.any(np.diff(times) <= 0):
        raise ValueError("trajectory samples must have unique times")
    node_unit = unit_direction_from_azimuth_elevation(
        np.radians([s.node_local_azimuth_deg for s in ordered]),
        np.radians([s.node_local_elevation_deg for s in ordered]),
    )
    listener_unit = unit_direction_from_azimuth_elevation(
        np.radians([s.listener_azimuth_deg for s in ordered]),
        np.radians([s.listener_elevation_deg for s in ordered]),
    )
    return _SampleArrays(
        times_ns=times,
        node_unit=node_unit,
        node_distance_m=np.array([s.node_local_distance_m for s in ordered], dtype=np.float64),
        listener_unit=listener_unit,
        listener_distance_m=np.array([s.listener_distance_m for s in ordered], dtype=np.float64),
        distance_observed=np.array([s.distance_observed for s in ordered], dtype=bool),
    )


def _slice_samples(samples: _SampleArrays, first: int, stop: int) -> _SampleArrays:
    return _SampleArrays(
        times_ns=samples.times_ns[first:stop],
        node_unit=samples.node_unit[first:stop],
        node_distance_m=samples.node_distance_m[first:stop],
        listener_unit=samples.listener_unit[first:stop],
        listener_distance_m=samples.listener_distance_m[first:stop],
        distance_observed=samples.distance_observed[first:stop],
    )


def _interpolate_samples(
    query_times_ns: NDArray[np.int64],
    samples: _SampleArrays,
) -> tuple[tuple[NDArray, NDArray, NDArray, NDArray, NDArray], NDArray[np.bool_]]:
    """Interpolated (node_unit, node_dist, listener_unit, listener_dist, observed) + held mask."""
    times = samples.times_ns
    right = np.clip(np.searchsorted(times, query_times_ns, side="right"), 1, max(times.shape[0] - 1, 1))
    left = right - 1
    if times.shape[0] == 1:
        left = right = np.zeros_like(query_times_ns)
    span_ns = (times[right] - times[left]).astype(np.float64)
    offset_ns = (query_times_ns - times[left]).astype(np.float64)
    weight = np.clip(np.divide(offset_ns, span_ns, out=np.zeros_like(offset_ns), where=span_ns > 0), 0.0, 1.0)
    held = (query_times_ns < times[0]) | (query_times_ns > times[-1])

    node_unit = _normalised_lerp(samples.node_unit[left], samples.node_unit[right], weight)
    listener_unit = _normalised_lerp(samples.listener_unit[left], samples.listener_unit[right], weight)
    node_distance = (1.0 - weight) * samples.node_distance_m[left] + weight * samples.node_distance_m[right]
    listener_distance = (1.0 - weight) * samples.listener_distance_m[left] + weight * samples.listener_distance_m[right]
    observed_left = samples.distance_observed[left]
    observed_right = samples.distance_observed[right]
    observed = np.where(
        weight <= 0.0, observed_left, np.where(weight >= 1.0, observed_right, observed_left & observed_right)
    )
    return (node_unit, node_distance, listener_unit, listener_distance, observed), held


def _normalised_lerp(
    start_unit: NDArray[np.float64],
    end_unit: NDArray[np.float64],
    weight: NDArray[np.float64],
) -> NDArray[np.float64]:
    blended = (1.0 - weight)[:, None] * start_unit + weight[:, None] * end_unit
    norms = np.linalg.norm(blended, axis=1)
    if np.any(norms < MINIMUM_INTERPOLATED_DIRECTION_NORM):
        raise ValueError("cannot interpolate between opposite directions: consecutive samples are ~180 deg apart")
    return blended / norms[:, None]
