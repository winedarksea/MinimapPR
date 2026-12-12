"""Three point nodes: horizontal outcome on an explicit, published height band.

Why not ``localize_2d``: it silently fixes the source at the mean node height,
gives the vertical axis a tiny variance and calls the result ``range_refined``
even when the radial axis is unobserved. Here the height is an operator-set
band (``source_z_min_m..source_z_max_m``, site-frame z) carried on the result
as an assumption, and the outcome is the strongest claim the data still bounds:

1. Solve on the band's mid plane from many seeds; every converged minimum whose
   pair-closure misfit passes ``closure_chi2_gate`` survives (two hyperbolae
   cross twice, collinear nodes mirror exactly).
2. Horizontal covariance at the best minimum: pair noise (correlation, node
   clocks, surveyed node positions) through the Jacobian, plus the horizontal
   displacement of re-solving on the band's bottom and top planes (uniform
   over the band).
3. ``horizontal_position`` only with no distinct surviving alternative, a
   bounded band sweep and a radial 1-sigma under
   ``max_radial_std_fraction x max(range, aperture)``; else ``bearing`` (from
   the node centroid) when the azimuth 1-sigma is under ``max_bearing_std_rad``
   and every survivor (each closure-passing minimum, distinct or not, plus a
   far fit beyond the ceiling) lies within that angle of the primary's
   azimuth; else ``heard``. With no near-field minimum, a plane-wave fit may
   still give a bearing.

Rust port: ``minimappr-core/src/height_constrained/solve.rs``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from minimappr.core.height_constrained_horizontal_geometry import (
    HeightConstrainedSolverConfig,
    PlaneMeasurementModel,
    PlaneSolve,
    PointNodePairTdoa,
    PointNodeSensor,
    information_matrix,
    inverse_2x2,
    levenberg_marquardt_on_plane,
    pair_noise_covariance_s2,
    plane_wave_bearing,
    polar_covariance_m2,
    seed_points_xy_m,
    wrapped_angle_difference_rad,
)

REQUIRED_POINT_NODE_COUNT = 3
MINIMUM_INDEPENDENT_PAIR_COUNT = 2
# Uniform distribution over the band sweep: variance = displacement^2 / 12.
UNIFORM_VARIANCE_DIVISOR = 12.0


class HorizontalOutcomeKind(StrEnum):
    HORIZONTAL_POSITION = "horizontal_position"
    BEARING = "bearing"
    HEARD = "heard"


class HorizontalOutcomeReason(StrEnum):
    BOUNDED = "bounded"
    DISTINCT_ALTERNATIVES = "distinct_alternatives"
    HEIGHT_SWEEP_UNBOUNDED = "height_sweep_unbounded"
    RADIAL_UNBOUNDED = "radial_unbounded"
    NO_NEAR_FIELD_SOLUTION = "no_near_field_solution"
    BEARING_UNBOUNDED = "bearing_unbounded"
    INCONSISTENT_CLOSURE = "inconsistent_closure"


@dataclass(frozen=True, slots=True)
class HeightConstrainedHorizontalOutcome:
    kind: HorizontalOutcomeKind
    reason: HorizontalOutcomeReason
    source_z_min_m: float
    source_z_max_m: float
    plane_z_m: float
    centroid_xy_m: tuple[float, float]
    # Published estimate: the horizontal fix, or the bearing ray's projection
    # point; None for heard.
    position_m: tuple[float, float, float] | None = None
    horizontal_covariance_m2: tuple[tuple[float, float], tuple[float, float]] | None = None
    range_m: float | None = None
    radial_std_m: float | None = None
    azimuth_rad: float | None = None
    azimuth_std_rad: float | None = None
    closure_chi2: float | None = None
    alternative_positions_m: tuple[tuple[float, float, float], ...] = field(default_factory=tuple)

    def position_covariance_m2(self, vertical_variance_m2: float) -> list[list[float]] | None:
        """3x3: the horizontal covariance plus the assumed band's vertical variance."""
        if self.horizontal_covariance_m2 is None:
            return None
        (xx, xy), (_yx, yy) = self.horizontal_covariance_m2
        return [[xx, xy, 0.0], [xy, yy, 0.0], [0.0, 0.0, vertical_variance_m2]]


def _is_finite_nonnegative(value: float) -> bool:
    return math.isfinite(value) and value >= 0.0


def _validate_inputs(
    sensors: list[PointNodeSensor],
    pairs: list[PointNodePairTdoa],
    sound_speed_mps: float,
    config: HeightConstrainedSolverConfig,
) -> None:
    """Every number the noise model reads must be finite: ``max`` over a NaN
    (aperture, variances) would otherwise silently drop it."""
    if len(sensors) != REQUIRED_POINT_NODE_COUNT:
        raise ValueError(f"height-constrained solve needs exactly {REQUIRED_POINT_NODE_COUNT} point nodes")
    if not (math.isfinite(sound_speed_mps) and sound_speed_mps > 0.0):
        raise ValueError("sound speed must be finite and positive")
    if not (math.isfinite(config.source_z_min_m) and math.isfinite(config.source_z_max_m)):
        raise ValueError("source height band must be finite")
    if config.source_z_min_m > config.source_z_max_m:
        raise ValueError("source height band is reversed (source_z_min_m > source_z_max_m)")
    for sensor in sensors:
        if len(sensor.position_m) != 3 or not all(math.isfinite(axis) for axis in sensor.position_m):
            raise ValueError(f"sensor {sensor.sensor_id!r} position is not three finite values")
        if not _is_finite_nonnegative(sensor.position_std_m):
            raise ValueError(f"sensor {sensor.sensor_id!r} position std must be finite and >= 0")
        if not _is_finite_nonnegative(sensor.clock_offset_variance_s2):
            raise ValueError(f"sensor {sensor.sensor_id!r} clock variance must be finite and >= 0")
    touched = {index for pair in pairs for index in (pair.sensor_index_a, pair.sensor_index_b)}
    if len(pairs) < MINIMUM_INDEPENDENT_PAIR_COUNT or touched != set(range(len(sensors))):
        raise ValueError("height-constrained solve needs pairs connecting all three nodes")
    for pair in pairs:
        if pair.sensor_index_a == pair.sensor_index_b or not math.isfinite(pair.arrival_difference_s):
            raise ValueError("height-constrained solve got a degenerate pair")
        if not (math.isfinite(pair.measurement_std_s) and pair.measurement_std_s > 0.0):
            raise ValueError("pair measurement std must be finite and positive")


def _distinct_minima(solves: list[PlaneSolve], centroid_xy_m: np.ndarray, config: HeightConstrainedSolverConfig) -> list[PlaneSolve]:
    """Converged minima, duplicates merged, nearest the node centroid first.

    Ordered by range, not cost: two exact intersections share the closure
    misfit, so their costs differ only by rounding and a cost order would let
    the two engines pick different primaries.
    """
    ordered = sorted(
        (solve for solve in solves if solve.converged),
        key=lambda solve: (float(np.hypot(*(solve.xy_m - centroid_xy_m))), solve.cost),
    )
    kept: list[PlaneSolve] = []
    for solve in ordered:
        range_m = float(np.hypot(*(solve.xy_m - centroid_xy_m)))
        tolerance_m = max(config.duplicate_minimum_distance_m, config.duplicate_minimum_range_fraction * range_m)
        if all(float(np.hypot(*(solve.xy_m - other.xy_m))) > tolerance_m for other in kept):
            kept.append(solve)
    return kept


def _range_m(solve: PlaneSolve, centroid_xy_m: np.ndarray) -> float:
    return float(np.hypot(*(solve.xy_m - centroid_xy_m)))


def _best_far_fit(solves: list[PlaneSolve], centroid_xy_m: np.ndarray, config: HeightConstrainedSolverConfig) -> PlaneSolve | None:
    """The best-fitting solution past the search ceiling (a converged far
    intersection or an outward run toward a plane wave), published at the
    ceiling along its direction; None when none passes the closure gate."""
    far = [
        solve for solve in solves
        if (solve.diverged or (solve.converged and _range_m(solve, centroid_xy_m) > config.max_range_m))
        and solve.cost <= config.closure_chi2_gate
    ]
    if not far:
        return None
    best = min(far, key=lambda solve: (solve.cost, _range_m(solve, centroid_xy_m)))
    direction = (best.xy_m - centroid_xy_m) / _range_m(best, centroid_xy_m)
    return PlaneSolve(xy_m=centroid_xy_m + config.max_range_m * direction, cost=best.cost, converged=False, diverged=True)


def _band_sweep_displacement_m(
    model: PlaneMeasurementModel, primary_xy_m: np.ndarray, centroid_xy_m: np.ndarray, config: HeightConstrainedSolverConfig
) -> np.ndarray | None:
    """Horizontal shift between the band's bottom and top plane solutions; None
    when either plane has no solution near the primary."""
    if config.source_z_max_m <= config.source_z_min_m:
        return np.zeros(2)
    bottom = levenberg_marquardt_on_plane(
        model, primary_xy_m, config.source_z_min_m, centroid_xy_m, config, config.max_range_m
    )
    top = levenberg_marquardt_on_plane(model, primary_xy_m, config.source_z_max_m, centroid_xy_m, config, config.max_range_m)
    if not (bottom.converged and top.converged):
        return None
    return top.xy_m - bottom.xy_m


def solve_height_constrained_horizontal(
    sensors: list[PointNodeSensor],
    pairs: list[PointNodePairTdoa],
    sound_speed_mps: float,
    config: HeightConstrainedSolverConfig,
) -> HeightConstrainedHorizontalOutcome:
    """The strongest honest claim for three point nodes (see module doc).

    Raises ``ValueError`` on unusable input (wrong node count, unconnected
    pairs, non-positive-definite noise): the caller counts it, never substitutes.
    """
    _validate_inputs(sensors, pairs, sound_speed_mps, config)
    positions_m = np.array([sensor.position_m for sensor in sensors], dtype=np.float64)
    centroid_xy_m = positions_m[:, :2].mean(axis=0)
    aperture_m = max(
        float(np.hypot(*(positions_m[i, :2] - positions_m[j, :2]))) for i in range(3) for j in range(i + 1, 3)
    )
    if not aperture_m > 0.0:
        raise ValueError("height-constrained solve needs horizontally separated nodes")
    information = information_matrix(pair_noise_covariance_s2(sensors, pairs, sound_speed_mps))
    model = PlaneMeasurementModel(sensors, pairs, sound_speed_mps, information)
    plane_z_m = config.plane_z_m
    common = {
        "source_z_min_m": config.source_z_min_m,
        "source_z_max_m": config.source_z_max_m,
        "plane_z_m": plane_z_m,
        "centroid_xy_m": (float(centroid_xy_m[0]), float(centroid_xy_m[1])),
    }

    solves = [
        levenberg_marquardt_on_plane(
            model, seed, plane_z_m, centroid_xy_m, config,
            config.max_range_m * config.far_alternative_search_range_multiple,
        )
        for seed in seed_points_xy_m(centroid_xy_m, aperture_m, config)
    ]
    within_ceiling = [solve for solve in solves if solve.converged and _range_m(solve, centroid_xy_m) <= config.max_range_m]
    minima = _distinct_minima(within_ceiling, centroid_xy_m, config)
    survivors = [solve for solve in minima if solve.cost <= config.closure_chi2_gate]
    far_fit = _best_far_fit(solves, centroid_xy_m, config)
    if not survivors:
        if far_fit is not None:
            return _plane_wave_outcome(sensors, pairs, information, centroid_xy_m, config, common)
        reason = HorizontalOutcomeReason.INCONSISTENT_CLOSURE if minima else HorizontalOutcomeReason.NO_NEAR_FIELD_SOLUTION
        return HeightConstrainedHorizontalOutcome(
            kind=HorizontalOutcomeKind.HEARD, reason=reason,
            closure_chi2=min((solve.cost for solve in minima), default=None), **common,
        )

    # Best fit; among fits equal to rounding, the nearest (survivors are range-ordered).
    best_cost = min(solve.cost for solve in survivors)
    primary = next(solve for solve in survivors if solve.cost <= best_cost + config.equal_cost_tolerance)
    survivors = [primary, *(solve for solve in survivors if solve is not primary)]
    offset_m = primary.xy_m - centroid_xy_m
    range_m = float(np.hypot(*offset_m))
    azimuth_rad = math.atan2(offset_m[1], offset_m[0])
    measurement_covariance = inverse_2x2(model.normal_matrix(primary.xy_m, plane_z_m))
    if measurement_covariance is None:
        return HeightConstrainedHorizontalOutcome(
            kind=HorizontalOutcomeKind.HEARD, reason=HorizontalOutcomeReason.RADIAL_UNBOUNDED,
            closure_chi2=primary.cost, **common,
        )
    sweep_m = _band_sweep_displacement_m(model, primary.xy_m, centroid_xy_m, config)
    covariance = measurement_covariance + (
        np.outer(sweep_m, sweep_m) / UNIFORM_VARIANCE_DIVISOR if sweep_m is not None else 0.0
    )
    radial_std_m, tangential_std_m = _polar_stds_m(covariance, azimuth_rad)
    alternatives = [
        solve for solve in survivors[1:]
        if _mahalanobis_squared(solve.xy_m - primary.xy_m, covariance) > config.distinct_alternative_chi2
    ]
    if far_fit is not None:
        alternatives.append(far_fit)
    alternative_positions_m = tuple(
        (float(solve.xy_m[0]), float(solve.xy_m[1]), plane_z_m) for solve in alternatives
    )
    azimuth_std_rad = tangential_std_m / range_m if range_m > 0.0 else math.inf
    interval_radial_std_m = _inverse_range_interval_std_m(range_m, radial_std_m, aperture_m, config)
    radial_bounded = interval_radial_std_m <= config.max_radial_std_fraction * max(range_m, aperture_m)
    if not alternatives and sweep_m is not None and radial_bounded:
        radial_unit = np.array([math.cos(azimuth_rad), math.sin(azimuth_rad)])
        published_covariance = covariance + (interval_radial_std_m**2 - radial_std_m**2) * np.outer(radial_unit, radial_unit)
        return HeightConstrainedHorizontalOutcome(
            kind=HorizontalOutcomeKind.HORIZONTAL_POSITION, reason=HorizontalOutcomeReason.BOUNDED,
            position_m=(float(primary.xy_m[0]), float(primary.xy_m[1]), plane_z_m),
            horizontal_covariance_m2=_as_tuple_2x2(published_covariance),
            range_m=range_m, radial_std_m=interval_radial_std_m, azimuth_rad=azimuth_rad, azimuth_std_rad=azimuth_std_rad,
            closure_chi2=primary.cost, **common,
        )
    if alternatives:
        reason = HorizontalOutcomeReason.DISTINCT_ALTERNATIVES
    elif sweep_m is None:
        reason = HorizontalOutcomeReason.HEIGHT_SWEEP_UNBOUNDED
    else:
        reason = HorizontalOutcomeReason.RADIAL_UNBOUNDED
    # Every survivor, not only the distinct ones: a near-duplicate minimum
    # whose azimuth still differs by more than the bearing tolerance means the
    # direction is not pinned either.
    bearing_survivors = [*survivors[1:], *([far_fit] if far_fit is not None else [])]
    bearings_agree = all(
        wrapped_angle_difference_rad(
            math.atan2(solve.xy_m[1] - centroid_xy_m[1], solve.xy_m[0] - centroid_xy_m[0]), azimuth_rad
        ) <= config.max_bearing_std_rad
        for solve in bearing_survivors
    )
    if azimuth_std_rad <= config.max_bearing_std_rad and bearings_agree:
        # Range unobserved: the ray is published at the solve's range with a
        # radial 1-sigma no tighter than that range.
        bearing_covariance = polar_covariance_m2(azimuth_rad, max(radial_std_m, range_m), tangential_std_m)
        return HeightConstrainedHorizontalOutcome(
            kind=HorizontalOutcomeKind.BEARING, reason=reason,
            position_m=(float(primary.xy_m[0]), float(primary.xy_m[1]), plane_z_m),
            horizontal_covariance_m2=_as_tuple_2x2(bearing_covariance),
            range_m=range_m, radial_std_m=max(radial_std_m, range_m), azimuth_rad=azimuth_rad,
            azimuth_std_rad=azimuth_std_rad, closure_chi2=primary.cost,
            alternative_positions_m=alternative_positions_m, **common,
        )
    return HeightConstrainedHorizontalOutcome(
        kind=HorizontalOutcomeKind.HEARD,
        reason=HorizontalOutcomeReason.BEARING_UNBOUNDED if reason == HorizontalOutcomeReason.RADIAL_UNBOUNDED else reason,
        closure_chi2=primary.cost, alternative_positions_m=alternative_positions_m, **common,
    )


def _plane_wave_outcome(sensors, pairs, information, centroid_xy_m, config, common) -> HeightConstrainedHorizontalOutcome:
    bearing = plane_wave_bearing(sensors, pairs, information)
    if bearing is None or not bearing.azimuth_std_rad <= config.max_bearing_std_rad:
        return HeightConstrainedHorizontalOutcome(
            kind=HorizontalOutcomeKind.HEARD, reason=HorizontalOutcomeReason.NO_NEAR_FIELD_SOLUTION, **common
        )
    projection_m = config.bearing_projection_range_m
    position_xy_m = centroid_xy_m + projection_m * np.array([math.cos(bearing.azimuth_rad), math.sin(bearing.azimuth_rad)])
    covariance = polar_covariance_m2(bearing.azimuth_rad, projection_m, projection_m * bearing.azimuth_std_rad)
    return HeightConstrainedHorizontalOutcome(
        kind=HorizontalOutcomeKind.BEARING, reason=HorizontalOutcomeReason.NO_NEAR_FIELD_SOLUTION,
        position_m=(float(position_xy_m[0]), float(position_xy_m[1]), config.plane_z_m),
        horizontal_covariance_m2=_as_tuple_2x2(covariance),
        range_m=projection_m, radial_std_m=projection_m,
        azimuth_rad=bearing.azimuth_rad, azimuth_std_rad=bearing.azimuth_std_rad, **common,
    )


def _inverse_range_interval_std_m(
    range_m: float, radial_std_m: float, aperture_m: float, config: HeightConstrainedSolverConfig
) -> float:
    """Radial 1-sigma from the +-k sigma interval taken in inverse range.

    Wavefront curvature measures ~1/range, so the linearized range sigma at a
    noisy, short far-field estimate is too tight on the far side (E8-style
    km sources were placed at half their range with a 0.24-range sigma). The
    interval ``1 / (1/r -+ k sigma_r / r^2)`` keeps that skew; an open far end
    is unbounded (inf). Inside the node aperture range from the centroid is
    not what curvature measures, so the linear sigma stands there.
    """
    if range_m <= aperture_m:
        return radial_std_m
    multiplier = config.radial_interval_sigma_multiplier
    inverse_range = 1.0 / range_m
    inverse_range_std = radial_std_m / (range_m * range_m)
    far_inverse_range = inverse_range - multiplier * inverse_range_std
    if far_inverse_range <= 0.0:
        return math.inf
    near_range_m = 1.0 / (inverse_range + multiplier * inverse_range_std)
    return max((1.0 / far_inverse_range - near_range_m) / (2.0 * multiplier), radial_std_m)


def _polar_stds_m(covariance: np.ndarray, azimuth_rad: float) -> tuple[float, float]:
    radial = np.array([math.cos(azimuth_rad), math.sin(azimuth_rad)])
    tangential = np.array([-radial[1], radial[0]])
    return (
        math.sqrt(max(float(radial @ covariance @ radial), 0.0)),
        math.sqrt(max(float(tangential @ covariance @ tangential), 0.0)),
    )


def _mahalanobis_squared(offset_m: np.ndarray, covariance: np.ndarray) -> float:
    inverse = inverse_2x2(covariance)
    return math.inf if inverse is None else float(offset_m @ inverse @ offset_m)


def _as_tuple_2x2(matrix: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    return ((float(matrix[0, 0]), float(matrix[0, 1])), (float(matrix[1, 0]), float(matrix[1, 1])))
