"""Leave wrong pair delays out of the Cartesian solve.

A wrong cross-node correlation peak misses by up to the pair's whole lag range,
tens of milliseconds, and in plain least squares a few of them set the position.
An honest pair misses too: on a kilometre baseline a sound speed 1 % off is 30 ms.
So one fixed limit cannot tell them apart, and each pair gets its own:

    limit = sqrt(scale^2 + (3 sigma)^2)
    sigma^2 = timing^2 + (node position std / c)^2 + (baseline * speed fraction / c)^2

``timing`` is the pair's stated clock and correlation noise, read back from its
weight. The steps, each only if the one before asks for it:

1. If every pair of the least-squares fix is within its limit, keep that fix. Honest
   errors therefore change nothing.
2. Refit with a soft-L1 loss at ``scale``, far tighter than the limits. Least squares
   spreads one wrong delay over every pair; this fit does not, so its residuals show
   which pairs are wrong. It is not used as the fix itself: a tight loss also distrusts
   honest long baselines.
3. Drop the pairs beyond their limit in that fit, and run least squares on the rest.

Both refits have several minima, and with pairs missing one of them is often a source at
infinity. A minimum inside the range envelope is preferred, even at a higher cost:
otherwise a network loses range fixes it had.

Rust mirror: ``minimappr-core/src/tdoa_solver/outlier_pair_refit.rs``. Evidence:
docs/point_network_bakeoff.md, "Outlier scale".
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import approx_fprime, least_squares

from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.tdoa_measurements import PairTdoaMeasurement

# Default of Settings ``localization_tdoa_outlier_scale_seconds``: above the
# 10-50 us jitter of a clean correlation peak.
DEFAULT_TDOA_OUTLIER_SCALE_SECONDS = 100.0e-6
# Default of Settings ``localization_sound_speed_uncertainty_fraction``: 3 C of air
# temperature error is 0.5 % and a 3 m/s wind along the path 0.9 %.
DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION = 0.01
OUTLIER_LIMIT_SIGMAS = 3.0
# Fewer joined sensors than this leave the position undetermined.
MINIMUM_JOINED_SENSORS = 4
# Least-squares minima closer than this lead to the same refit.
DISTINCT_START_SEPARATION_M = 0.01
MAX_REFIT_EVALUATIONS = 60
REFIT_TOLERANCE = 1.0e-9
DISTANCE_EPSILON_M = 1.0e-12

ResidualFunction = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, slots=True)
class OutlierRefit:
    position_m: np.ndarray
    # What the radial range search must minimise, or it would undo the refit.
    range_search_residual_seconds: ResidualFunction
    # Per measurement. A pair left out says nothing about the position, so the stated
    # region must not count it as information. All true when the limited fit stands.
    kept_pairs: np.ndarray


class _PairRows:
    """Weighted pair residuals and their Jacobian for all pairs at once: the refit
    evaluates them hundreds of times."""

    def __init__(
        self,
        measurements: Sequence[PairTdoaMeasurement],
        sensor_positions: dict[str, np.ndarray],
        sound_speed_mps: float,
    ) -> None:
        self.sensor_a_m = np.array([sensor_positions[row.sensor_a] for row in measurements], dtype=np.float64)
        self.sensor_b_m = np.array([sensor_positions[row.sensor_b] for row in measurements], dtype=np.float64)
        self.tdoa_s = np.array([row.tdoa_seconds for row in measurements], dtype=np.float64)
        self.root_weight = np.sqrt([row.weight for row in measurements])
        self.sound_speed_mps = sound_speed_mps

    def residual_seconds(self, position_m: np.ndarray) -> np.ndarray:
        distance_a_m = np.linalg.norm(position_m - self.sensor_a_m, axis=1)
        distance_b_m = np.linalg.norm(position_m - self.sensor_b_m, axis=1)
        return self.root_weight * ((distance_a_m - distance_b_m) / self.sound_speed_mps - self.tdoa_s)

    def jacobian(self, position_m: np.ndarray) -> np.ndarray:
        def unit_from(sensors_m: np.ndarray) -> np.ndarray:
            offset_m = position_m - sensors_m
            return offset_m / (np.linalg.norm(offset_m, axis=1, keepdims=True) + DISTANCE_EPSILON_M)

        gradient = (unit_from(self.sensor_a_m) - unit_from(self.sensor_b_m)) / self.sound_speed_mps
        return self.root_weight[:, None] * gradient


def weighted_pair_limits_seconds(
    *,
    measurements: Sequence[PairTdoaMeasurement],
    sensor_positions: dict[str, np.ndarray],
    sound_speed_mps: float,
    sample_time_std_s: float,
    outlier_scale_seconds: float,
    sound_speed_uncertainty_fraction: float,
    node_position_uncertainty: NodePositionUncertainty | None,
) -> np.ndarray:
    """Each pair's limit, multiplied by the root of its weight like its residual."""
    limits = []
    for row in measurements:
        baseline_m = float(np.linalg.norm(sensor_positions[row.sensor_a] - sensor_positions[row.sensor_b]))
        path_std_m = math.hypot(
            baseline_m * sound_speed_uncertainty_fraction,
            _pair_position_std_m(row, node_position_uncertainty),
        )
        root_weight = math.sqrt(row.weight)
        # The weight is (sample time / timing std)^2, so the weighted timing std is the sample time.
        weighted_std_s = math.hypot(sample_time_std_s, root_weight * path_std_m / sound_speed_mps)
        limits.append(math.hypot(root_weight * outlier_scale_seconds, OUTLIER_LIMIT_SIGMAS * weighted_std_s))
    return np.asarray(limits, dtype=np.float64)


def _pair_position_std_m(row: PairTdoaMeasurement, uncertainty: NodePositionUncertainty | None) -> float:
    if uncertainty is None:
        return 0.0
    node_a = uncertainty.sensor_node_ids.get(row.sensor_a)
    node_b = uncertainty.sensor_node_ids.get(row.sensor_b)
    if node_a is not None and node_a == node_b:
        return 0.0  # the node's sensors are off by the same shift
    return math.hypot(
        uncertainty.node_position_std_m.get(node_a or "", 0.0),
        uncertainty.node_position_std_m.get(node_b or "", 0.0),
    )


def refit_without_outlier_pairs(
    *,
    least_squares_positions_m: Sequence[np.ndarray],
    best_position_m: np.ndarray,
    measurements: Sequence[PairTdoaMeasurement],
    sensor_positions: dict[str, np.ndarray],
    sound_speed_mps: float,
    sample_time_std_s: float,
    outlier_scale_seconds: float,
    sound_speed_uncertainty_fraction: float,
    node_position_uncertainty: NodePositionUncertainty | None,
    constraint_residual_seconds: ResidualFunction,
    maximum_range_m: float | None = None,
) -> OutlierRefit | None:
    """``None`` when the least-squares fix stands. The refits start from the
    least-squares minima: from a distant start the loss is so flat that they stop
    short of a far source. ``constraint_residual_seconds`` gives the rows that are
    not pair delays; they are never dropped. ``maximum_range_m`` is the envelope,
    from the sensors' centroid; ``None`` prefers no minimum."""
    if outlier_scale_seconds <= 0.0 or not measurements:
        return None
    pairs = _PairRows(measurements, sensor_positions, sound_speed_mps)
    limits_s = weighted_pair_limits_seconds(
        measurements=measurements,
        sensor_positions=sensor_positions,
        sound_speed_mps=sound_speed_mps,
        sample_time_std_s=sample_time_std_s,
        outlier_scale_seconds=outlier_scale_seconds,
        sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
        node_position_uncertainty=node_position_uncertainty,
    )
    if not np.any(np.abs(pairs.residual_seconds(best_position_m)) > limits_s):
        return None

    def limited_growth(residual_s: np.ndarray) -> np.ndarray:
        return np.sqrt(1.0 + np.square(residual_s / outlier_scale_seconds))

    def limited_pairs(position_m: np.ndarray) -> np.ndarray:
        # Squares sum to the soft-L1 cost; written so that a small residual keeps its digits.
        residual_s = pairs.residual_seconds(position_m)
        return residual_s * np.sqrt(2.0 / (limited_growth(residual_s) + 1.0))

    def limited_pairs_jacobian(position_m: np.ndarray) -> np.ndarray:
        growth = limited_growth(pairs.residual_seconds(position_m))
        return pairs.jacobian(position_m) * (np.sqrt((growth + 1.0) / 2.0) / growth)[:, None]

    def with_constraints(pair_residual: ResidualFunction) -> ResidualFunction:
        return lambda position_m: np.concatenate((pair_residual(position_m), constraint_residual_seconds(position_m)))

    has_constraints = constraint_residual_seconds(best_position_m).size > 0

    def fit(start_m: np.ndarray, pair_residual: ResidualFunction, pair_jacobian: ResidualFunction):
        residual_seconds = with_constraints(pair_residual)

        def jacobian(position_m: np.ndarray) -> np.ndarray:
            if not has_constraints:
                return pair_jacobian(position_m) / sample_time_std_s
            constraint_rows = np.atleast_2d(approx_fprime(position_m, constraint_residual_seconds))
            return np.vstack((pair_jacobian(position_m), constraint_rows)) / sample_time_std_s

        try:
            solved = least_squares(
                # In sample times: SciPy's gradient test is absolute.
                lambda position_m: residual_seconds(position_m) / sample_time_std_s,
                x0=start_m,
                jac=jacobian,
                method="trf",
                xtol=REFIT_TOLERANCE,
                ftol=REFIT_TOLERANCE,
                gtol=REFIT_TOLERANCE,
                max_nfev=MAX_REFIT_EVALUATIONS,
            )
        except (ValueError, np.linalg.LinAlgError):
            return None
        return solved if np.isfinite(solved.cost) and np.all(np.isfinite(solved.x)) else None

    centroid_m = np.mean(list(sensor_positions.values()), axis=0)

    def best_fit(starts_m: Sequence[np.ndarray], pair_residual: ResidualFunction, pair_jacobian: ResidualFunction):
        def outside_envelope_then_cost(solved) -> tuple[bool, float]:
            beyond = maximum_range_m is not None and float(np.linalg.norm(solved.x - centroid_m)) > maximum_range_m
            return beyond, solved.cost

        fits = [solved for start_m in starts_m if (solved := fit(start_m, pair_residual, pair_jacobian)) is not None]
        return min(fits, key=outside_envelope_then_cost, default=None)

    starts_m = _distinct_positions(least_squares_positions_m)
    limited_fit = best_fit(starts_m, limited_pairs, limited_pairs_jacobian)
    if limited_fit is None:
        return None
    limited_position_m = limited_fit.x
    kept = np.abs(pairs.residual_seconds(limited_position_m)) <= limits_s
    if np.all(kept):
        return None
    limited_refit = OutlierRefit(limited_position_m, with_constraints(limited_pairs), np.ones_like(kept))
    if not _kept_pairs_join_enough_sensors(measurements, kept, len(sensor_positions)):
        return limited_refit

    def kept_pairs(position_m: np.ndarray) -> np.ndarray:
        return pairs.residual_seconds(position_m) * kept

    def kept_pairs_jacobian(position_m: np.ndarray) -> np.ndarray:
        return pairs.jacobian(position_m) * kept[:, None]

    refit = best_fit([limited_position_m, *starts_m], kept_pairs, kept_pairs_jacobian)
    if refit is None:
        return limited_refit
    return OutlierRefit(refit.x, with_constraints(kept_pairs), kept)


def _distinct_positions(positions_m: Sequence[np.ndarray]) -> list[np.ndarray]:
    distinct: list[np.ndarray] = []
    for position_m in positions_m:
        if all(np.linalg.norm(position_m - other_m) > DISTINCT_START_SEPARATION_M for other_m in distinct):
            distinct.append(position_m)
    return distinct


def _kept_pairs_join_enough_sensors(
    measurements: Sequence[PairTdoaMeasurement], kept: np.ndarray, sensor_count: int
) -> bool:
    joined_sets: list[set[str]] = []
    for row, is_kept in zip(measurements, kept, strict=True):
        if not is_kept:
            continue
        joined = {row.sensor_a, row.sensor_b}
        separate = []
        for other in joined_sets:
            if joined & other:
                joined |= other
            else:
                separate.append(other)
        joined_sets = [*separate, joined]
    return max(map(len, joined_sets), default=0) >= min(MINIMUM_JOINED_SENSORS, sensor_count)
