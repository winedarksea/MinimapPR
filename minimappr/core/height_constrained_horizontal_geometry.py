"""Measurement model and local solvers for the three-point-node horizontal solve.

Three single-microphone nodes give two independent TDOAs: enough for a
horizontal position on an *assumed* source height, never for height itself.
This module holds the pieces ``height_constrained_horizontal_solve.py`` decides
with; ``minimappr-core/src/height_constrained/geometry.rs`` is the line-for-line
Rust port (parity fixture ``tests/fixtures/height_constrained_horizontal_parity_cases.json``).

Noise model. Pair ``(a, b)`` measures ``arrival(a) - arrival(b)``. Each sensor's
arrival carries its node's clock offset and its node's surveyed-position error
projected on the ray to the source; for an isotropic position error that
projection has variance ``position_std**2`` whatever the ray, so the pair
covariance ``A diag(v) A^T + diag(measurement)`` is independent of the source
position. The shared-sensor correlation matters: with all three pairs, treating
them as independent would let the redundant third pair average clock error away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# A 2x2 normal matrix whose determinant falls below this fraction of its
# squared trace carries no information along one axis (rank one).
SINGULAR_NORMAL_MATRIX_RELATIVE_DETERMINANT = 1.0e-12
# Floor of a Marquardt diagonal entry, relative to the normal-matrix trace, so a
# far-field (vanishing radial) column still damps.
MARQUARDT_DIAGONAL_RELATIVE_FLOOR = 1.0e-12
MINIMUM_SOURCE_DISTANCE_M = 1.0e-9


@dataclass(frozen=True, slots=True)
class HeightConstrainedSolverConfig:
    """Every number the height-constrained solve uses (both languages)."""

    # Assumed source height band in site-frame z (m). min == max is a known plane.
    source_z_min_m: float
    source_z_max_m: float
    # Horizontal range is claimed only when the radial 1-sigma stays below this
    # fraction of max(range from the node centroid, node aperture).
    max_radial_std_fraction: float
    # Bearing from the node centroid is claimed only below this 1-sigma.
    max_bearing_std_rad: float
    # Search ceiling from the node centroid (localization_far_field_max_range_m).
    max_range_m: float
    # Projection distance of a plane-wave (no near-field solution) bearing.
    bearing_projection_range_m: float
    # Vertical 1-sigma floor of a known-plane assumption (survey of the plane).
    minimum_vertical_std_m: float = 0.1
    # Seeds: the centroid plus rings at these multiples of the node aperture.
    seed_ring_aperture_multiples: tuple[float, ...] = (0.5, 1.5, 4.0, 12.0, 40.0)
    seed_directions_per_ring: int = 8
    levenberg_marquardt_max_iterations: int = 200
    levenberg_marquardt_initial_damping: float = 1.0e-3
    levenberg_marquardt_max_damping: float = 1.0e12
    levenberg_marquardt_damping_factor: float = 10.0
    # Accepted step below this (m) ends a local solve as converged.
    convergence_step_m: float = 1.0e-5
    # Minima closer than max(min, fraction x range) are one solution.
    duplicate_minimum_distance_m: float = 0.5
    duplicate_minimum_range_fraction: float = 0.01
    # chi2 gate on the pair closure misfit (1 dof at 0.99): an inconsistent
    # pair set is heard, not placed.
    closure_chi2_gate: float = 6.635
    # Minima whose costs differ by less than this (chi2 units) fit equally well.
    equal_cost_tolerance: float = 1.0e-6
    # An alternative minimum outside the primary's 95 % ellipse (chi2 2 dof)
    # is a surviving distinct solution.
    distinct_alternative_chi2: float = 5.991
    # Half-width, in sigma, of the inverse-range interval a range claim is
    # judged (and published) on.
    radial_interval_sigma_multiplier: float = 2.0
    # The seed search runs to this multiple of max_range_m, so a second
    # intersection past the ceiling (or a plane wave) is found and counted as
    # an alternative instead of leaving a near intersection unchallenged.
    far_alternative_search_range_multiple: float = 1000.0

    @property
    def plane_z_m(self) -> float:
        return 0.5 * (self.source_z_min_m + self.source_z_max_m)

    @property
    def vertical_variance_m2(self) -> float:
        """Uniform band variance, floored for a known plane."""
        band_width_m = self.source_z_max_m - self.source_z_min_m
        return max(band_width_m * band_width_m / 12.0, self.minimum_vertical_std_m**2)


@dataclass(frozen=True, slots=True)
class PointNodeSensor:
    sensor_id: str
    position_m: tuple[float, float, float]
    # Surveyed node position error, per axis 1-sigma (m).
    position_std_m: float
    # The node clock's offset variance (s^2).
    clock_offset_variance_s2: float


@dataclass(frozen=True, slots=True)
class PointNodePairTdoa:
    sensor_index_a: int
    sensor_index_b: int
    # arrival(a) - arrival(b), seconds.
    arrival_difference_s: float
    # Correlation (lag-estimation) 1-sigma, excluding clocks (s).
    measurement_std_s: float


@dataclass(frozen=True, slots=True)
class PlaneSolve:
    xy_m: np.ndarray
    cost: float
    converged: bool
    # Left the search radius (still descending outward).
    diverged: bool = False


def pair_noise_covariance_s2(
    sensors: list[PointNodeSensor], pairs: list[PointNodePairTdoa], sound_speed_mps: float
) -> np.ndarray:
    pair_count = len(pairs)
    incidence = np.zeros((pair_count, len(sensors)))
    for row, pair in enumerate(pairs):
        incidence[row, pair.sensor_index_a] += 1.0
        incidence[row, pair.sensor_index_b] -= 1.0
    sensor_variance = np.array(
        [
            sensor.clock_offset_variance_s2 + (sensor.position_std_m / sound_speed_mps) ** 2
            for sensor in sensors
        ]
    )
    covariance = incidence @ np.diag(sensor_variance) @ incidence.T
    covariance += np.diag([pair.measurement_std_s**2 for pair in pairs])
    return covariance


def information_matrix(covariance: np.ndarray) -> np.ndarray:
    """``covariance^-1`` via Cholesky; raises ``ValueError`` when not positive definite."""
    try:
        factor = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError("pair noise covariance is not positive definite") from error
    inverse_factor = np.linalg.solve(factor, np.eye(covariance.shape[0]))
    return inverse_factor.T @ inverse_factor


class PlaneMeasurementModel:
    """TDOAs of a source on the plane ``z``, residuals and their xy Jacobian."""

    def __init__(
        self,
        sensors: list[PointNodeSensor],
        pairs: list[PointNodePairTdoa],
        sound_speed_mps: float,
        information: np.ndarray,
    ) -> None:
        self.sensor_positions_m = np.array([sensor.position_m for sensor in sensors], dtype=np.float64)
        self.pairs = pairs
        self.sound_speed_mps = sound_speed_mps
        self.information = information
        self.measured_s = np.array([pair.arrival_difference_s for pair in pairs], dtype=np.float64)

    def _unit_and_distance(self, xy_m: np.ndarray, plane_z_m: float) -> tuple[np.ndarray, np.ndarray]:
        source_m = np.array([xy_m[0], xy_m[1], plane_z_m])
        offset_m = source_m - self.sensor_positions_m
        distance_m = np.maximum(np.sqrt(np.sum(offset_m * offset_m, axis=1)), MINIMUM_SOURCE_DISTANCE_M)
        return offset_m / distance_m[:, None], distance_m

    def residual_and_jacobian(self, xy_m: np.ndarray, plane_z_m: float) -> tuple[np.ndarray, np.ndarray]:
        """``measured - predicted`` and ``d predicted / d (x, y)``."""
        unit, distance_m = self._unit_and_distance(xy_m, plane_z_m)
        residual = np.empty(len(self.pairs))
        jacobian = np.empty((len(self.pairs), 2))
        for row, pair in enumerate(self.pairs):
            a, b = pair.sensor_index_a, pair.sensor_index_b
            residual[row] = self.measured_s[row] - (distance_m[a] - distance_m[b]) / self.sound_speed_mps
            jacobian[row, 0] = (unit[a, 0] - unit[b, 0]) / self.sound_speed_mps
            jacobian[row, 1] = (unit[a, 1] - unit[b, 1]) / self.sound_speed_mps
        return residual, jacobian

    def cost(self, xy_m: np.ndarray, plane_z_m: float) -> float:
        residual, _jacobian = self.residual_and_jacobian(xy_m, plane_z_m)
        return float(residual @ self.information @ residual)

    def normal_matrix(self, xy_m: np.ndarray, plane_z_m: float) -> np.ndarray:
        _residual, jacobian = self.residual_and_jacobian(xy_m, plane_z_m)
        return jacobian.T @ self.information @ jacobian


def solve_2x2(matrix: np.ndarray, vector: np.ndarray) -> np.ndarray | None:
    """Explicit 2x2 solve (identical in Rust); ``None`` when singular."""
    determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
    scale = (matrix[0, 0] + matrix[1, 1]) ** 2
    if not math.isfinite(determinant) or determinant <= SINGULAR_NORMAL_MATRIX_RELATIVE_DETERMINANT * scale:
        return None
    return np.array(
        [
            (matrix[1, 1] * vector[0] - matrix[0, 1] * vector[1]) / determinant,
            (matrix[0, 0] * vector[1] - matrix[1, 0] * vector[0]) / determinant,
        ]
    )


def inverse_2x2(matrix: np.ndarray) -> np.ndarray | None:
    first = solve_2x2(matrix, np.array([1.0, 0.0]))
    second = solve_2x2(matrix, np.array([0.0, 1.0]))
    if first is None or second is None:
        return None
    return np.column_stack([first, second])


def levenberg_marquardt_on_plane(
    model: PlaneMeasurementModel,
    start_xy_m: np.ndarray,
    plane_z_m: float,
    centroid_xy_m: np.ndarray,
    config: HeightConstrainedSolverConfig,
    divergence_range_m: float,
) -> PlaneSolve:
    """Local weighted least squares on one height plane; diverged past ``divergence_range_m``."""
    xy_m = np.array(start_xy_m, dtype=np.float64)
    damping = config.levenberg_marquardt_initial_damping
    cost = model.cost(xy_m, plane_z_m)
    for _iteration in range(config.levenberg_marquardt_max_iterations):
        residual, jacobian = model.residual_and_jacobian(xy_m, plane_z_m)
        normal = jacobian.T @ model.information @ jacobian
        gradient = jacobian.T @ model.information @ residual
        diagonal_floor = MARQUARDT_DIAGONAL_RELATIVE_FLOOR * (normal[0, 0] + normal[1, 1])
        damped = normal.copy()
        damped[0, 0] += damping * max(normal[0, 0], diagonal_floor)
        damped[1, 1] += damping * max(normal[1, 1], diagonal_floor)
        step = solve_2x2(damped, gradient)
        if step is None:
            damping *= config.levenberg_marquardt_damping_factor
            if damping > config.levenberg_marquardt_max_damping:
                return PlaneSolve(xy_m=xy_m, cost=cost, converged=False)
            continue
        candidate_xy_m = xy_m + step
        candidate_cost = model.cost(candidate_xy_m, plane_z_m)
        if candidate_cost < cost:
            xy_m, cost = candidate_xy_m, candidate_cost
            damping /= config.levenberg_marquardt_damping_factor
            if float(np.hypot(*(xy_m - centroid_xy_m))) > divergence_range_m:
                return PlaneSolve(xy_m=xy_m, cost=cost, converged=False, diverged=True)
            if float(np.hypot(*step)) <= config.convergence_step_m:
                return PlaneSolve(xy_m=xy_m, cost=cost, converged=True)
        else:
            damping *= config.levenberg_marquardt_damping_factor
            # No damped step lowers the cost: a minimum to working precision.
            if damping > config.levenberg_marquardt_max_damping:
                return PlaneSolve(xy_m=xy_m, cost=cost, converged=True)
    return PlaneSolve(xy_m=xy_m, cost=cost, converged=False)


def seed_points_xy_m(centroid_xy_m: np.ndarray, aperture_m: float, config: HeightConstrainedSolverConfig) -> list[np.ndarray]:
    seeds = [np.array(centroid_xy_m, dtype=np.float64)]
    for multiple in config.seed_ring_aperture_multiples:
        radius_m = multiple * aperture_m
        if radius_m > config.max_range_m:
            continue
        for direction_index in range(config.seed_directions_per_ring):
            angle_rad = 2.0 * math.pi * direction_index / config.seed_directions_per_ring
            seeds.append(centroid_xy_m + radius_m * np.array([math.cos(angle_rad), math.sin(angle_rad)]))
    return seeds


@dataclass(frozen=True, slots=True)
class PlaneWaveBearing:
    azimuth_rad: float
    azimuth_std_rad: float


def plane_wave_bearing(
    sensors: list[PointNodeSensor], pairs: list[PointNodePairTdoa], information: np.ndarray
) -> PlaneWaveBearing | None:
    """Horizontal slowness ``w = u_xy / c`` from ``tau_ab = (p_b - p_a)_xy . w``;
    ``None`` when the node layout leaves it unobserved."""
    positions_m = np.array([sensor.position_m for sensor in sensors], dtype=np.float64)
    design = np.array([positions_m[pair.sensor_index_b, :2] - positions_m[pair.sensor_index_a, :2] for pair in pairs])
    measured_s = np.array([pair.arrival_difference_s for pair in pairs])
    slowness_covariance = inverse_2x2(design.T @ information @ design)
    if slowness_covariance is None:
        return None
    slowness = slowness_covariance @ (design.T @ information @ measured_s)
    slowness_norm = float(np.hypot(*slowness))
    if not slowness_norm > 0.0:
        return None
    tangential = np.array([-slowness[1], slowness[0]]) / slowness_norm
    azimuth_variance = float(tangential @ slowness_covariance @ tangential) / slowness_norm**2
    return PlaneWaveBearing(
        azimuth_rad=math.atan2(slowness[1], slowness[0]),
        azimuth_std_rad=math.sqrt(max(azimuth_variance, 0.0)),
    )


def wrapped_angle_difference_rad(first_rad: float, second_rad: float) -> float:
    return abs(math.atan2(math.sin(first_rad - second_rad), math.cos(first_rad - second_rad)))


def polar_covariance_m2(azimuth_rad: float, radial_std_m: float, tangential_std_m: float) -> np.ndarray:
    radial = np.array([math.cos(azimuth_rad), math.sin(azimuth_rad)])
    tangential = np.array([-radial[1], radial[0]])
    return radial_std_m**2 * np.outer(radial, radial) + tangential_std_m**2 * np.outer(tangential, tangential)
