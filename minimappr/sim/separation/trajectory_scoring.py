"""Score estimated source direction trajectories against simulated ground truth.

Directions use the listener frame of ``spatial_direction_metrics`` (+X front,
+Y left, +Z up; azimuth CCW from +X).  ENU positions are converted to directions
seen from a listener whose frame is aligned with ENU (+X east = front).

Single pair: estimate samples inside true activity are compared against the
ground truth interpolated at the estimate's timestamps (unit vectors are
interpolated, so azimuth wrap at +-180 deg is harmless).  Activity is a union of
``[t - half_width, t + half_width]`` per sample unless intervals are given
explicitly.  Multi-source: Hungarian assignment on mean great-circle error, plus
a per-sample ID-consistency check that exposes track swaps the one-to-one
assignment alone would hide.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from minimappr.sim.separation.spatial_direction_metrics import (
    azimuth_elevation_deg_from_direction_vectors,
    direction_unit_vectors_from_azimuth_elevation_deg,
    great_circle_angle_deg,
    wrap_angle_deg,
)


@dataclass(frozen=True, slots=True)
class TrajectoryScoringConfig:
    """``sample_support_half_width_s``: activity support of each sample when a
    trajectory carries no explicit intervals (half the nominal hop is typical).
    ``unmatched_pair_cost_deg``: Hungarian cost for an estimate/truth pair with no
    temporally overlapping samples (such a pair is never reported as a match).
    ``error_percentile``: tail percentile reported alongside the median.
    """

    sample_support_half_width_s: float = 0.05
    unmatched_pair_cost_deg: float = 180.0
    error_percentile: float = 90.0


@dataclass(frozen=True)
class SourceDirectionTrajectory:
    times_s: NDArray[np.float64]
    azimuth_deg: NDArray[np.float64]
    elevation_deg: NDArray[np.float64]
    # Explicit ``(start_s, end_s)`` activity; ``None`` derives it from sample support.
    active_intervals_s: tuple[tuple[float, float], ...] | None = None
    unit_vectors: NDArray[np.float64] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        times_s = np.asarray(self.times_s, dtype=np.float64)
        azimuth_deg = np.asarray(self.azimuth_deg, dtype=np.float64)
        elevation_deg = np.asarray(self.elevation_deg, dtype=np.float64)
        if not (times_s.ndim == azimuth_deg.ndim == elevation_deg.ndim == 1):
            raise ValueError("Trajectory arrays must be one-dimensional")
        if not (times_s.size == azimuth_deg.size == elevation_deg.size) or times_s.size == 0:
            raise ValueError("Trajectory arrays must be non-empty and equally long")
        if not np.all(np.isfinite(times_s)) or np.any(np.diff(times_s) <= 0.0):
            raise ValueError("Trajectory times must be finite and strictly increasing")
        object.__setattr__(self, "times_s", times_s)
        object.__setattr__(self, "azimuth_deg", azimuth_deg)
        object.__setattr__(self, "elevation_deg", elevation_deg)
        object.__setattr__(
            self, "unit_vectors", direction_unit_vectors_from_azimuth_elevation_deg(azimuth_deg, elevation_deg)
        )

    @classmethod
    def from_enu_positions(
        cls,
        times_s: NDArray[np.float64],
        positions_enu_m: NDArray[np.float64],
        listener_position_enu_m: NDArray[np.float64],
        active_intervals_s: tuple[tuple[float, float], ...] | None = None,
    ) -> SourceDirectionTrajectory:
        offsets = np.asarray(positions_enu_m, dtype=np.float64) - np.asarray(listener_position_enu_m, dtype=np.float64)
        if np.any(np.linalg.norm(offsets, axis=-1) == 0.0):
            raise ValueError("A source position coincides with the listener; direction undefined")
        azimuth_deg, elevation_deg = azimuth_elevation_deg_from_direction_vectors(offsets)
        return cls(times_s, azimuth_deg, elevation_deg, active_intervals_s)


@dataclass(frozen=True, slots=True)
class DirectionTrajectoryScore:
    """Errors are estimate minus truth; NaN when no estimate falls in true activity."""

    scored_sample_count: int
    median_signed_azimuth_error_deg: float
    median_absolute_azimuth_error_deg: float
    tail_absolute_azimuth_error_deg: float
    median_signed_elevation_error_deg: float
    median_absolute_elevation_error_deg: float
    tail_absolute_elevation_error_deg: float
    median_great_circle_error_deg: float
    mean_great_circle_error_deg: float
    tail_great_circle_error_deg: float
    coverage_fraction: float
    activity_iou: float


@dataclass(frozen=True, slots=True)
class MatchedTrajectoryPair:
    estimated_track_id: str
    true_source_id: str
    score: DirectionTrajectoryScore
    # Fraction of this estimate's samples (taken while some true source is active)
    # whose nearest active true source is the assigned one.
    id_consistency_fraction: float


@dataclass(frozen=True, slots=True)
class MultiSourceTrajectoryScore:
    matched_pairs: tuple[MatchedTrajectoryPair, ...]
    unmatched_true_source_ids: tuple[str, ...]
    unmatched_estimated_track_ids: tuple[str, ...]
    overall_id_consistency_fraction: float


# ── Interval algebra ──────────────────────────────────────────────────────────


def _merge_intervals(intervals: NDArray[np.float64]) -> NDArray[np.float64]:
    if intervals.size == 0:
        return np.empty((0, 2))
    ordered = intervals[np.argsort(intervals[:, 0])]
    merged = [ordered[0].copy()]
    for start_s, end_s in ordered[1:]:
        if start_s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end_s)
        else:
            merged.append(np.array([start_s, end_s]))
    return np.asarray(merged)


def trajectory_activity_intervals(
    trajectory: SourceDirectionTrajectory, config: TrajectoryScoringConfig = TrajectoryScoringConfig()
) -> NDArray[np.float64]:
    """Merged ``(n, 2)`` activity intervals in seconds."""
    if trajectory.active_intervals_s is not None:
        intervals = np.asarray(trajectory.active_intervals_s, dtype=np.float64).reshape(-1, 2)
        if np.any(intervals[:, 1] < intervals[:, 0]):
            raise ValueError("Activity interval ends before it starts")
        return _merge_intervals(intervals)
    half_width_s = config.sample_support_half_width_s
    return _merge_intervals(np.stack([trajectory.times_s - half_width_s, trajectory.times_s + half_width_s], axis=1))


def _total_duration_s(intervals: NDArray[np.float64]) -> float:
    return float(np.sum(intervals[:, 1] - intervals[:, 0])) if intervals.size else 0.0


def _intersection_duration_s(first: NDArray[np.float64], second: NDArray[np.float64]) -> float:
    total_s = 0.0
    for start_s, end_s in first:
        overlap = np.minimum(end_s, second[:, 1]) - np.maximum(start_s, second[:, 0])
        total_s += float(np.sum(np.clip(overlap, 0.0, None)))
    return total_s


def _times_inside_intervals(times_s: NDArray[np.float64], intervals: NDArray[np.float64]) -> NDArray[np.bool_]:
    if intervals.size == 0:
        return np.zeros(times_s.shape, dtype=bool)
    return np.any((times_s[:, None] >= intervals[None, :, 0]) & (times_s[:, None] <= intervals[None, :, 1]), axis=1)


# ── Scoring ───────────────────────────────────────────────────────────────────


def interpolate_trajectory_unit_vectors(
    trajectory: SourceDirectionTrajectory, query_times_s: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Component-wise linear interpolation of unit vectors, re-normalised (clamped at the ends).

    Wrap-safe; the chordal path deviates from a constant-elevation arc by about
    ``step^2 / 8`` rad, negligible for dense simulated ground truth.
    """
    interpolated = np.stack(
        [np.interp(query_times_s, trajectory.times_s, trajectory.unit_vectors[:, axis]) for axis in range(3)], axis=-1
    )
    norms = np.linalg.norm(interpolated, axis=-1, keepdims=True)
    if np.any(norms == 0.0):
        raise ValueError("Ground truth interpolates through the origin (antipodal consecutive samples)")
    return interpolated / norms


def score_direction_trajectory(
    estimated: SourceDirectionTrajectory,
    ground_truth: SourceDirectionTrajectory,
    config: TrajectoryScoringConfig = TrajectoryScoringConfig(),
) -> DirectionTrajectoryScore:
    true_intervals = trajectory_activity_intervals(ground_truth, config)
    estimated_intervals = trajectory_activity_intervals(estimated, config)
    true_duration_s = _total_duration_s(true_intervals)
    intersection_s = _intersection_duration_s(true_intervals, estimated_intervals)
    union_s = true_duration_s + _total_duration_s(estimated_intervals) - intersection_s

    scored_mask = _times_inside_intervals(estimated.times_s, true_intervals)
    scored_times_s = estimated.times_s[scored_mask]
    nan = float("nan")
    azimuth_errors = elevation_errors = great_circle_errors = np.empty(0)
    if scored_times_s.size:
        true_vectors = interpolate_trajectory_unit_vectors(ground_truth, scored_times_s)
        true_azimuth_deg, true_elevation_deg = azimuth_elevation_deg_from_direction_vectors(true_vectors)
        azimuth_errors = wrap_angle_deg(estimated.azimuth_deg[scored_mask] - true_azimuth_deg)
        elevation_errors = estimated.elevation_deg[scored_mask] - true_elevation_deg
        great_circle_errors = great_circle_angle_deg(estimated.unit_vectors[scored_mask], true_vectors)

    def statistic(values: NDArray[np.float64], reducer) -> float:
        return float(reducer(values)) if values.size else nan

    def tail(values: NDArray[np.float64]) -> float:
        return statistic(values, lambda array: np.percentile(array, config.error_percentile))

    return DirectionTrajectoryScore(
        scored_sample_count=int(scored_times_s.size),
        median_signed_azimuth_error_deg=statistic(azimuth_errors, np.median),
        median_absolute_azimuth_error_deg=statistic(np.abs(azimuth_errors), np.median),
        tail_absolute_azimuth_error_deg=tail(np.abs(azimuth_errors)),
        median_signed_elevation_error_deg=statistic(elevation_errors, np.median),
        median_absolute_elevation_error_deg=statistic(np.abs(elevation_errors), np.median),
        tail_absolute_elevation_error_deg=tail(np.abs(elevation_errors)),
        median_great_circle_error_deg=statistic(great_circle_errors, np.median),
        mean_great_circle_error_deg=statistic(great_circle_errors, np.mean),
        tail_great_circle_error_deg=tail(great_circle_errors),
        coverage_fraction=intersection_s / true_duration_s if true_duration_s > 0.0 else nan,
        activity_iou=intersection_s / union_s if union_s > 0.0 else nan,
    )


def _id_consistency_counts(
    estimated: SourceDirectionTrajectory,
    assigned_true_index: int,
    true_trajectories: list[SourceDirectionTrajectory],
    true_intervals: list[NDArray[np.float64]],
) -> tuple[int, int]:
    """(consistent samples, evaluated samples) for one matched estimate."""
    distances = np.full((len(true_trajectories), estimated.times_s.size), np.inf)
    for true_index, (trajectory, intervals) in enumerate(zip(true_trajectories, true_intervals)):
        active = _times_inside_intervals(estimated.times_s, intervals)
        if active.any():
            true_vectors = interpolate_trajectory_unit_vectors(trajectory, estimated.times_s[active])
            distances[true_index, active] = great_circle_angle_deg(estimated.unit_vectors[active], true_vectors)
    evaluated = np.isfinite(distances).any(axis=0)
    nearest = np.argmin(distances, axis=0)
    return int(np.sum(evaluated & (nearest == assigned_true_index))), int(np.sum(evaluated))


def score_multi_source_trajectories(
    estimated_tracks: Mapping[str, SourceDirectionTrajectory],
    true_sources: Mapping[str, SourceDirectionTrajectory],
    config: TrajectoryScoringConfig = TrajectoryScoringConfig(),
) -> MultiSourceTrajectoryScore:
    estimated_ids = list(estimated_tracks)
    true_ids = list(true_sources)
    pair_scores = [
        [score_direction_trajectory(estimated_tracks[estimated_id], true_sources[true_id], config) for true_id in true_ids]
        for estimated_id in estimated_ids
    ]
    cost = np.array(
        [
            [
                score.mean_great_circle_error_deg if score.scored_sample_count else config.unmatched_pair_cost_deg
                for score in row
            ]
            for row in pair_scores
        ]
    ).reshape(len(estimated_ids), len(true_ids))
    estimated_indices, true_indices = linear_sum_assignment(cost) if cost.size else (np.empty(0, int), np.empty(0, int))

    true_trajectories = [true_sources[true_id] for true_id in true_ids]
    true_intervals = [trajectory_activity_intervals(trajectory, config) for trajectory in true_trajectories]
    matched_pairs: list[MatchedTrajectoryPair] = []
    total_consistent = total_evaluated = 0
    for estimated_index, true_index in zip(estimated_indices, true_indices):
        score = pair_scores[estimated_index][true_index]
        if score.scored_sample_count == 0:
            continue
        consistent, evaluated = _id_consistency_counts(
            estimated_tracks[estimated_ids[estimated_index]], int(true_index), true_trajectories, true_intervals
        )
        total_consistent += consistent
        total_evaluated += evaluated
        matched_pairs.append(
            MatchedTrajectoryPair(
                estimated_track_id=estimated_ids[estimated_index],
                true_source_id=true_ids[true_index],
                score=score,
                id_consistency_fraction=consistent / evaluated,
            )
        )
    matched_estimated = {pair.estimated_track_id for pair in matched_pairs}
    matched_true = {pair.true_source_id for pair in matched_pairs}
    return MultiSourceTrajectoryScore(
        matched_pairs=tuple(matched_pairs),
        unmatched_true_source_ids=tuple(true_id for true_id in true_ids if true_id not in matched_true),
        unmatched_estimated_track_ids=tuple(
            estimated_id for estimated_id in estimated_ids if estimated_id not in matched_estimated
        ),
        overall_id_consistency_fraction=total_consistent / total_evaluated if total_evaluated else float("nan"),
    )
