"""Fixed-height (2D) TDOA solve behind ``LocalizationEngine.localize_2d``.

Kept apart from GCC-PHAT measurement so the solve can be driven by TDOAs
directly (tests, replays) and so the compact-array model selection lives next
to the solve it corrects.

Why the model selection: three mics give two TDOAs for two unknowns, so any
TDOA vector inside the plane-wave set fits *exactly* at a point inside or near
a compact array. A clean 100 m source on a 5 cm tetra collapsed to 0.03 m with
zero residual and range observability 1.0, and every such fix fed the tracker
as a node-centred track. The 3D path has the same guard
(``cartesian_tdoa.solve_cartesian_tdoa``); this mirrors it: when curvature is
unsupported the fix becomes a bearing placeholder at the far-field default
range, tagged RANGE_ASYMPTOTIC, so it renders ``bearing_only``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from minimappr.core.far_field_model_selection import (
    DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS,
    DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
    curvature_evidence_timing_noise_std_seconds,
    far_field_alternative_if_curvature_unsupported,
    sensor_array_aperture_m,
)
from minimappr.core.localization_uncertainty import (
    covariance_from_jacobian,
    covariance_to_nested_list,
    embed_planar_covariance_m2,
)
from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.pair_timing_uncertainty import optimizer_residual_scale
from minimappr.core.planar_node_position_covariance import planar_node_position_covariance_m2
from minimappr.core.planar_tdoa_initial_guesses import (
    best_of_starts,
    linearised_planar_initial_guess,
    planar_initial_guesses,
    run_is_usable,
)
from minimappr.core.range_projection import (
    RANGE_ASYMPTOTIC,
    RANGE_REFINED,
    UNOBSERVABLE_CONFIDENCE_CAP,
    UNOBSERVABLE_RANGE_OBSERVABILITY_CAP,
)
from minimappr.models import LocalizationResult

EPSILON = 1.0e-12
# Coarse azimuth scan before the local refine; 72 = 5 degree steps, far finer
# than the two-minimum structure of the plane-wave cost.
AZIMUTH_SCAN_STEP_COUNT = 72


class PlanarTdoaSolveError(RuntimeError):
    pass


@dataclass(slots=True)
class PlanarTdoaMeasurements:
    """Reference-relative TDOAs: ``tdoa_seconds[s]`` = t(s) - t(reference)."""

    reference_sensor: str
    tdoa_seconds: dict[str, float] = field(default_factory=dict)
    # sqrt(inverse-variance weight) per pair; 1.0 for a same-clock pair.
    pair_weights: dict[str, float] = field(default_factory=dict)
    pair_timing_uncertainty_seconds: dict[str, float] = field(default_factory=dict)
    pair_qualities: list[float] = field(default_factory=list)

    @property
    def measured_sensor_ids(self) -> list[str]:
        return list(self.tdoa_seconds)


@dataclass(frozen=True, slots=True)
class CompactArrayModelSelection:
    """Inputs for the compact-array near-field collapse guard (see module doc)."""

    far_field_default_range_m: float = 50.0
    curvature_evidence_timing_floor_seconds: float = DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS
    minimum_near_field_range_apertures: float = DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES


def minimum_position_std_m(sound_speed_mps: float, sample_rate_hz: int, interpolation_factor: int) -> float:
    sample_period_s = 1.0 / max(sample_rate_hz * max(interpolation_factor, 1), 1)
    return max(sound_speed_mps * sample_period_s, 0.05)


def planar_gdop(
    position: np.ndarray,
    meas_ids: list[str],
    sensor_positions: dict[str, np.ndarray],
    reference_sensor: str,
    sound_speed: float,
) -> float:
    ref_pos = sensor_positions[reference_sensor]
    dist_ref = np.linalg.norm(position - ref_pos) + 1e-9
    jacobian_rows: list[np.ndarray] = []
    for sid in meas_ids:
        pos_i = sensor_positions[sid]
        dist_i = np.linalg.norm(position - pos_i) + 1e-9
        grad3 = ((position - pos_i) / (dist_i * sound_speed)) - ((position - ref_pos) / (dist_ref * sound_speed))
        jacobian_rows.append(grad3[:2])
    jacobian = np.vstack(jacobian_rows)
    info = jacobian.T @ jacobian
    if np.linalg.cond(info) > 1e12:
        return float("inf")
    covariance = np.linalg.pinv(info)
    return float(np.sqrt(max(0.0, float(np.trace(covariance)))))


def plane_wave_direction_from_reference_tdoas(
    *,
    sensor_positions: dict[str, np.ndarray],
    measurements: PlanarTdoaMeasurements,
    sound_speed_mps: float,
) -> np.ndarray | None:
    """Horizontal unit source direction best fitting far-field TDOAs, or None.

    Far field: t_i - t_ref = (p_ref - p_i)·u / c. The planar solve assumes a
    source at array height, so u is constrained to the horizontal circle and
    fitted by weighted least squares over azimuth (the ML bearing under equal
    pair noise). Completing the exact 2x2 fit out of the sensors' plane instead
    leaks TDOA noise into a tilted plane's normal and was no more accurate in
    simulation (15 us jitter, live tetra subset).
    ``broadband_direction_from_tdoas`` needs three pairs, so it cannot serve here.
    """
    reference_position = np.asarray(sensor_positions[measurements.reference_sensor], dtype=np.float64)
    measured_sensor_ids = measurements.measured_sensor_ids
    row_weights = np.asarray([measurements.pair_weights.get(sid, 1.0) for sid in measured_sensor_ids])
    horizontal_baselines = row_weights[:, None] * np.vstack(
        [(reference_position - np.asarray(sensor_positions[sid], dtype=np.float64))[:2] for sid in measured_sensor_ids]
    )
    path_differences_m = row_weights * sound_speed_mps * np.asarray(
        [measurements.tdoa_seconds[sid] for sid in measured_sensor_ids], dtype=np.float64
    )
    if np.linalg.matrix_rank(horizontal_baselines) < 2:
        return None

    def azimuth_residuals(azimuth_rad: np.ndarray) -> np.ndarray:
        angle = float(azimuth_rad[0])
        return horizontal_baselines @ np.asarray([math.cos(angle), math.sin(angle)]) - path_differences_m

    # The cost is a sinusoid in azimuth plus a constant (at most two minima),
    # so a coarse scan finds the global basin before the local refine.
    scan_azimuths_rad = np.linspace(-math.pi, math.pi, AZIMUTH_SCAN_STEP_COUNT, endpoint=False)
    scan_costs = [float(np.sum(np.square(azimuth_residuals(np.asarray([angle]))))) for angle in scan_azimuths_rad]
    refined = least_squares(azimuth_residuals, x0=[float(scan_azimuths_rad[int(np.argmin(scan_costs))])])
    azimuth_rad = float(refined.x[0])
    return np.asarray([math.cos(azimuth_rad), math.sin(azimuth_rad), 0.0], dtype=np.float64)


def _bearing_cone_covariance_m2(
    *,
    position_m: np.ndarray,
    centroid_m: np.ndarray,
    measurements: PlanarTdoaMeasurements,
    sensor_positions: dict[str, np.ndarray],
    sound_speed_mps: float,
    timing_noise_std_s: float,
    minimum_lateral_std_m: float,
) -> np.ndarray:
    """Covariance of a bearing-only placeholder: radial std = its range (range
    unobserved), lateral std = range x angular std of the plane-wave fit."""
    offset = position_m - centroid_m
    range_m = max(float(np.linalg.norm(offset)), EPSILON)
    radial_axis = offset / range_m
    reference_position = np.asarray(sensor_positions[measurements.reference_sensor], dtype=np.float64)
    projector = np.eye(3) - np.outer(radial_axis, radial_axis)
    # A planar solve reports azimuth, so the lateral spread is the azimuth std:
    # d(tau_i)/d(azimuth) = baseline_i · horizontal_perpendicular / c.
    horizontal_perpendicular = np.cross(np.asarray([0.0, 0.0, 1.0]), radial_axis)
    horizontal_perpendicular_norm = float(np.linalg.norm(horizontal_perpendicular))
    azimuth_sensitivity_squared = 0.0
    if horizontal_perpendicular_norm > EPSILON:
        horizontal_perpendicular /= horizontal_perpendicular_norm
        azimuth_sensitivity_squared = sum(
            (
                measurements.pair_weights.get(sid, 1.0)
                * float((reference_position - np.asarray(sensor_positions[sid])) @ horizontal_perpendicular)
                / sound_speed_mps
            )
            ** 2
            for sid in measurements.measured_sensor_ids
        )
    angular_std_rad = (
        timing_noise_std_s / math.sqrt(azimuth_sensitivity_squared)
        if azimuth_sensitivity_squared > EPSILON**2
        else math.pi
    )
    lateral_std_m = max(range_m * min(angular_std_rad, math.pi), minimum_lateral_std_m)
    return lateral_std_m**2 * projector + range_m**2 * np.outer(radial_axis, radial_axis)


def solve_planar_tdoa(
    *,
    sensor_positions: dict[str, np.ndarray],
    sensor_ids: list[str],
    measurements: PlanarTdoaMeasurements,
    sound_speed_mps: float,
    sample_rate_hz: int,
    interpolation_factor: int,
    fixed_z_m: float | None = None,
    model_selection: CompactArrayModelSelection | None = None,
    node_position_uncertainty: NodePositionUncertainty | None = None,
) -> LocalizationResult:
    """Least-squares fix at a fixed height from reference-relative TDOAs.

    ``sensor_ids`` are every sensor in the window (centroid and aperture);
    ``measurements`` the pairs that were actually measured.
    ``node_position_uncertainty`` widens a near-field fix's covariance by the
    nodes' stated position accuracy (``core/planar_node_position_covariance.py``);
    a bearing placeholder's cone already spans its unobserved range.
    """
    model_selection = model_selection or CompactArrayModelSelection()
    meas_ids = measurements.measured_sensor_ids
    if len(meas_ids) < 2:
        raise PlanarTdoaSolveError("Insufficient independent TDOA measurements for 2D solve")
    reference_sensor = measurements.reference_sensor
    ref_pos = np.asarray(sensor_positions[reference_sensor], dtype=np.float64)
    tdoa_s = measurements.tdoa_seconds
    points = np.vstack([sensor_positions[sid] for sid in sensor_ids])
    z_m = float(fixed_z_m if fixed_z_m is not None else np.mean(points[:, 2]))
    centroid = np.mean(points, axis=0)
    # The bearing placeholder stays at the solve height, like the near fix.
    centroid_at_solve_height = np.asarray([centroid[0], centroid[1], z_m], dtype=np.float64)
    sample_time_std_s = 1.0 / max(sample_rate_hz * max(interpolation_factor, 1), 1)
    pair_weight_vector = np.asarray([measurements.pair_weights[sid] for sid in meas_ids], dtype=np.float64)

    def unweighted_residuals(position_m: np.ndarray) -> np.ndarray:
        dist_ref = np.linalg.norm(position_m - ref_pos) + 1e-9
        return np.asarray(
            [
                (np.linalg.norm(position_m - sensor_positions[sid]) + 1e-9 - dist_ref) / sound_speed_mps - tdoa_s[sid]
                for sid in meas_ids
            ],
            dtype=np.float64,
        )

    def weighted_residuals(position_m: np.ndarray) -> np.ndarray:
        return pair_weight_vector * unweighted_residuals(position_m)

    def at_fixed_height(xy: np.ndarray) -> np.ndarray:
        return np.asarray([xy[0], xy[1], z_m], dtype=np.float64)

    # Residuals are optimised in units of the sample-time std: in seconds the
    # gradient (~1e-8) already met scipy's absolute gtol at the start point, so
    # the solve returned its x0 unmoved (nfev 1) from any start. f_scale moves
    # with the residuals, so the soft_l1 shape and the minimiser are unchanged.
    sample_time_units_per_second = 1.0 / sample_time_std_s
    residual_scale = (
        optimizer_residual_scale(multiplier**2 for multiplier in measurements.pair_weights.values())
        * sample_time_units_per_second
    )
    aperture_m = sensor_array_aperture_m(sensor_positions, sensor_ids)
    plane_wave_direction = plane_wave_direction_from_reference_tdoas(
        sensor_positions=sensor_positions, measurements=measurements, sound_speed_mps=sound_speed_mps
    )

    def solve_from(start_xy: np.ndarray):
        return least_squares(
            lambda xy: weighted_residuals(at_fixed_height(xy)) * residual_scale,
            x0=start_xy,
            method="trf",
            loss="soft_l1",
            f_scale=sample_time_units_per_second,
        )

    timing_noise_std_s = curvature_evidence_timing_noise_std_seconds(
        sample_time_std_s, model_selection.curvature_evidence_timing_floor_seconds
    )

    def fits_to_timing_noise(result) -> bool:
        # The same noise level the far-field guard judges curvature against.
        fitted_residual_s = weighted_residuals(at_fixed_height(result.x))
        return float(np.sqrt(np.mean(np.square(fitted_residual_s)))) <= timing_noise_std_s

    # Extra starts when the centroid run stalls or fits poorly (see planar_tdoa_initial_guesses).
    solved = best_of_starts(
        run_from=solve_from,
        centroid_run_is_good_enough=fits_to_timing_noise,
        centroid_xy=centroid[:2],
        other_starts=planar_initial_guesses(
            centroid_xy=centroid[:2],
            network_aperture_m=aperture_m,
            plane_wave_direction=plane_wave_direction,
            linearised_guess_xy=linearised_planar_initial_guess(
                sensor_positions=sensor_positions,
                reference_sensor=reference_sensor,
                tdoa_seconds=tdoa_s,
                pair_weights=measurements.pair_weights,
                sound_speed_mps=sound_speed_mps,
                fixed_z_m=z_m,
            ),
        ),
    )
    if not np.all(np.isfinite(solved.x)):
        raise PlanarTdoaSolveError("2D localization solver returned non-finite position")
    if not run_is_usable(solved):
        raise PlanarTdoaSolveError("2D TDOA least-squares solve failed")
    position = at_fixed_height(solved.x)
    residual = weighted_residuals(position)
    if not np.all(np.isfinite(residual)):
        raise PlanarTdoaSolveError("2D localization residual contains non-finite values")
    rmse_s = float(np.sqrt(np.mean(np.square(residual))))
    min_position_std_m = minimum_position_std_m(sound_speed_mps, sample_rate_hz, interpolation_factor)

    far_field_alternative = far_field_alternative_if_curvature_unsupported(
        centroid_m=centroid_at_solve_height,
        near_field_position_m=position,
        plane_wave_direction=plane_wave_direction,
        residual_function=weighted_residuals,
        near_field_residual_rms_seconds=rmse_s,
        timing_noise_std_seconds=timing_noise_std_s,
        far_field_radius_m=max(model_selection.far_field_default_range_m, aperture_m, min_position_std_m),
        array_aperture_m=aperture_m,
        minimum_near_field_range_apertures=model_selection.minimum_near_field_range_apertures,
    )
    if far_field_alternative is None and not solved.success:
        # Out of evaluations with no far-field fit either: no fix to report.
        raise PlanarTdoaSolveError("2D TDOA least-squares solve did not converge")
    if far_field_alternative is not None:
        position = far_field_alternative.position_m
        rmse_s = float(np.sqrt(np.mean(np.square(weighted_residuals(position)))))
        position_covariance_m2 = _bearing_cone_covariance_m2(
            position_m=position,
            centroid_m=centroid_at_solve_height,
            measurements=measurements,
            sensor_positions=sensor_positions,
            sound_speed_mps=sound_speed_mps,
            timing_noise_std_s=max(rmse_s, timing_noise_std_s),
            minimum_lateral_std_m=min_position_std_m,
        )
        range_projection_mode = RANGE_ASYMPTOTIC
    else:
        planar_covariance_m2 = covariance_from_jacobian(
            solved.jac / residual_scale,
            rmse_s,
            minimum_time_std_s=sample_time_std_s,
            minimum_std_m=min_position_std_m,
        )
        position_covariance_m2 = embed_planar_covariance_m2(
            planar_covariance_m2,
            vertical_std_m=min_position_std_m,
            minimum_std_m=min_position_std_m,
        )
        if node_position_uncertainty is not None and position_covariance_m2 is not None:
            node_position_term_m2 = planar_node_position_covariance_m2(
                position_m=position,
                sensor_positions=sensor_positions,
                reference_sensor=reference_sensor,
                measured_sensor_ids=meas_ids,
                pair_sqrt_weights=measurements.pair_weights,
                sound_speed_mps=sound_speed_mps,
                uncertainty=node_position_uncertainty,
            )
            if node_position_term_m2 is not None:
                position_covariance_m2 = position_covariance_m2 + node_position_term_m2
        # RANGE_REFINED (not None) lets 2D solves join multi-node bearing
        # fusion (gate G3 rejects mode=None); it renders exactly like None did.
        range_projection_mode = RANGE_REFINED

    confidence = _planar_confidence(unweighted_residuals(position), measurements)
    range_observability = _radial_observability(position, centroid, position_covariance_m2, min_position_std_m)
    if range_projection_mode == RANGE_ASYMPTOTIC:
        confidence = min(confidence, UNOBSERVABLE_CONFIDENCE_CAP)
        range_observability = min(range_observability, UNOBSERVABLE_RANGE_OBSERVABILITY_CAP)
    gdop = planar_gdop(position, meas_ids, sensor_positions, reference_sensor, sound_speed_mps)
    if np.isnan(gdop):
        raise PlanarTdoaSolveError("2D GDOP computation produced NaN")
    return LocalizationResult(
        position_m=(float(position[0]), float(position[1]), float(position[2])),
        confidence=float(np.clip(confidence, 0.0, 1.0)),
        gdop=gdop,
        reference_sensor=reference_sensor,
        tdoa_s=dict(tdoa_s),
        position_covariance_m2=covariance_to_nested_list(position_covariance_m2),
        residual_rms_seconds=rmse_s,
        range_projection_mode=range_projection_mode,
        range_observability=range_observability,
    )


def _planar_confidence(
    unweighted_residual_s: np.ndarray,
    measurements: PlanarTdoaMeasurements,
) -> float:
    # Scores each pair's expected timing error (fit residual combined with its
    # clock 1-sigma), not the weighted residual: down-weighting a weak-clock
    # pair shrinks its residual row, which would otherwise raise confidence as
    # clocks get worse. With no clock uncertainty this equals the fit RMS.
    expected_pair_timing_error_s = np.hypot(
        unweighted_residual_s,
        np.asarray(
            [measurements.pair_timing_uncertainty_seconds.get(sid, 0.0) for sid in measurements.measured_sensor_ids],
            dtype=np.float64,
        ),
    )
    confidence_rmse_s = float(np.sqrt(np.mean(np.square(expected_pair_timing_error_s))))
    tau_scale = max(max(abs(v) for v in measurements.tdoa_seconds.values()), 1e-5)
    confidence = max(0.0, min(1.0, 1.0 - (confidence_rmse_s / tau_scale)))
    if measurements.pair_qualities:
        confidence *= float(np.clip(np.mean(measurements.pair_qualities), 0.0, 1.0))
    return confidence


def _radial_observability(
    position: np.ndarray,
    centroid: np.ndarray,
    position_covariance_m2: np.ndarray,
    min_position_std_m: float,
) -> float:
    radial_offset = position - centroid
    radial_norm = float(np.linalg.norm(radial_offset))
    if radial_norm <= 1e-9:
        return 0.0
    radial_axis = radial_offset / radial_norm
    radial_variance_m2 = float(radial_axis @ position_covariance_m2 @ radial_axis)
    lateral_variance_m2 = max(
        (float(np.trace(position_covariance_m2)) - radial_variance_m2) / 2.0,
        min_position_std_m**2,
    )
    return float(np.clip(np.sqrt(lateral_variance_m2 / max(radial_variance_m2, lateral_variance_m2)), 0.0, 1.0))

