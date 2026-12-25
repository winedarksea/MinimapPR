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
2. Refit with a soft-L1 loss at one sigma, far tighter than the limits. Least squares
   spreads one wrong delay over every pair; this fit does not, so its residuals show
   which pairs are wrong.
3. Drop the pairs beyond their limit in that fit, and run least squares on the rest.

Both refits weigh each pair by its whole sigma. The solver's weights hold only the
timing part. Over a kilometre the path errors are thousands of times larger, so a few GPS
pairs fixed the position exactly, errors and all, and every honest NTP pair looked wrong.

Both refits have several minima, and with pairs missing one of them is often a source at
infinity. A minimum with a range is preferred, even at a higher cost: otherwise a network
loses range fixes it had. That is one inside the range envelope whose range sigma is
below the range (or the network's size). If the kept pairs have none, they measure a
bearing only, and the solver must say that: fusion drops a position outside the envelope,
bearing and all.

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

# Default of Settings ``localization_tdoa_outlier_scale_seconds``: off, because some slices
# missed the acceptance rule. 100 us is the measured value: above the 10-50 us jitter of a
# clean correlation peak.
DEFAULT_TDOA_OUTLIER_SCALE_SECONDS = 0.0
# Default of Settings ``localization_sound_speed_uncertainty_fraction``: 3 C of air
# temperature error is 0.5 % and a 3 m/s wind along the path 0.9 %.
DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION = 0.01
# Default of Settings ``localization_assumed_sound_speed_uncertainty_fraction``, without a
# temperature reading: 13 C off the assumed one (0.17 % per degree) and the same wind.
# Three sigmas, 7.5 %, reach from -20 to 60 C around the default of 20 C.
DEFAULT_ASSUMED_SOUND_SPEED_UNCERTAINTY_FRACTION = 0.025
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
    # Per measurement; all true when the limited fit stands.
    kept_pairs: np.ndarray
    # False when no minimum has a range: only the direction counts.
    range_is_measured: bool = True

    def informative_measurements(self, measurements: Sequence[PairTdoaMeasurement]) -> list[PairTdoaMeasurement]:
        return [row for row, is_kept in zip(measurements, self.kept_pairs, strict=True) if is_kept]


class _PairRows:
    """Weighted pair residuals and their Jacobian for all pairs at once: the refit
    evaluates them hundreds of times."""

    def __init__(
        self,
        measurements: Sequence[PairTdoaMeasurement],
        sensor_positions: dict[str, np.ndarray],
        sound_speed_mps: float,
        row_factors: np.ndarray | float = 1.0,
    ) -> None:
        self.sensor_a_m = np.array([sensor_positions[row.sensor_a] for row in measurements], dtype=np.float64)
        self.sensor_b_m = np.array([sensor_positions[row.sensor_b] for row in measurements], dtype=np.float64)
        self.tdoa_s = np.array([row.tdoa_seconds for row in measurements], dtype=np.float64)
        self.root_weight = np.sqrt([row.weight for row in measurements]) * row_factors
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


def weighted_pair_stds_seconds(
    *,
    measurements: Sequence[PairTdoaMeasurement],
    sensor_positions: dict[str, np.ndarray],
    sound_speed_mps: float,
    sample_time_std_s: float,
    sound_speed_uncertainty_fraction: float,
    node_position_uncertainty: NodePositionUncertainty | None,
) -> np.ndarray:
    """Each pair's sigma, multiplied by the root of its weight like its residual."""
    stds = []
    for row in measurements:
        baseline_m = float(np.linalg.norm(sensor_positions[row.sensor_a] - sensor_positions[row.sensor_b]))
        path_std_m = math.hypot(
            baseline_m * sound_speed_uncertainty_fraction,
            _pair_position_std_m(row, node_position_uncertainty),
        )
        # The weight is (sample time / timing std)^2, so the weighted timing std is the sample time.
        stds.append(math.hypot(sample_time_std_s, math.sqrt(row.weight) * path_std_m / sound_speed_mps))
    return np.asarray(stds, dtype=np.float64)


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
    stds_s = weighted_pair_stds_seconds(
        measurements=measurements,
        sensor_positions=sensor_positions,
        sound_speed_mps=sound_speed_mps,
        sample_time_std_s=sample_time_std_s,
        sound_speed_uncertainty_fraction=sound_speed_uncertainty_fraction,
        node_position_uncertainty=node_position_uncertainty,
    )
    limits_s = np.hypot(pairs.root_weight * outlier_scale_seconds, OUTLIER_LIMIT_SIGMAS * stds_s)
    if not np.any(np.abs(pairs.residual_seconds(best_position_m)) > limits_s):
        return None

    # Rows whose sigma is one sample time, the unit of the constraint rows.
    refit_pairs = _PairRows(measurements, sensor_positions, sound_speed_mps, sample_time_std_s / stds_s)

    def limited_growth(residual_s: np.ndarray) -> np.ndarray:
        return np.sqrt(1.0 + np.square(residual_s / sample_time_std_s))

    def limited_pairs(position_m: np.ndarray) -> np.ndarray:
        # Squares sum to the soft-L1 cost; written so that a small residual keeps its digits.
        residual_s = refit_pairs.residual_seconds(position_m)
        return residual_s * np.sqrt(2.0 / (limited_growth(residual_s) + 1.0))

    def limited_pairs_jacobian(position_m: np.ndarray) -> np.ndarray:
        growth = limited_growth(refit_pairs.residual_seconds(position_m))
        return refit_pairs.jacobian(position_m) * (np.sqrt((growth + 1.0) / 2.0) / growth)[:, None]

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

    network_size_m = max(float(np.linalg.norm(position_m - centroid_m)) for position_m in sensor_positions.values())

    def measures_no_range(solved) -> bool:
        if maximum_range_m is None:
            return False
        offset_m = solved.x - centroid_m
        range_m = float(np.linalg.norm(offset_m))
        if range_m > maximum_range_m:
            return True
        # On its way to infinity a fit can stop anywhere along the flat valley. The rows are in
        # sigmas, so one over their radial slope is the sigma of the range.
        radial_slope = float(np.linalg.norm(solved.jac @ offset_m)) / max(range_m, DISTANCE_EPSILON_M)
        return radial_slope * max(range_m, network_size_m) <= 1.0

    def best_fit(starts_m: Sequence[np.ndarray], pair_residual: ResidualFunction, pair_jacobian: ResidualFunction):
        fits = [solved for start_m in starts_m if (solved := fit(start_m, pair_residual, pair_jacobian)) is not None]
        return min(fits, key=lambda solved: (measures_no_range(solved), solved.cost), default=None)

    starts_m = _distinct_positions(least_squares_positions_m)
    limited_fit = best_fit(starts_m, limited_pairs, limited_pairs_jacobian)
    if limited_fit is None:
        return None
    limited_position_m = limited_fit.x
    kept = np.abs(pairs.residual_seconds(limited_position_m)) <= limits_s
    if np.all(kept):
        return None
    # With too few honest pairs for a bearing, a source at infinity says nothing: keep the least-squares fix.
    limited_refit = (
        None
        if measures_no_range(limited_fit)
        else OutlierRefit(limited_position_m, with_constraints(limited_pairs), np.ones_like(kept))
    )
    if not _kept_pairs_join_enough_sensors(measurements, kept, len(sensor_positions)):
        return limited_refit

    def kept_pairs(position_m: np.ndarray) -> np.ndarray:
        return refit_pairs.residual_seconds(position_m) * kept

    def kept_pairs_jacobian(position_m: np.ndarray) -> np.ndarray:
        return refit_pairs.jacobian(position_m) * kept[:, None]

    refit = best_fit([limited_position_m, *starts_m], kept_pairs, kept_pairs_jacobian)
    if refit is None:
        return limited_refit
    return OutlierRefit(refit.x, with_constraints(kept_pairs), kept, range_is_measured=not measures_no_range(refit))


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
