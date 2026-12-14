//! Three single-microphone nodes: horizontal outcome (position, bearing, or
//! only "heard") on an explicit, published source height band. Port of the
//! reference Python implementation in the MinimapPR repository, whose module
//! documentation states the decision rules; the two are kept in lockstep by
//! shared test vectors.

use super::geometry::{
    distance_xy_m, information_matrix, inverse_2x2, levenberg_marquardt_on_plane, pair_noise_covariance_s2,
    plane_wave_bearing, polar_covariance_m2, quadratic_form_2x2, seed_points_xy_m, wrapped_angle_difference_rad,
    HeightConstrainedSolverConfig, Matrix2, PlaneMeasurementModel, PlaneSolve, PointNodePairTdoa, PointNodeSensor,
};

const REQUIRED_POINT_NODE_COUNT: usize = 3;
const MINIMUM_INDEPENDENT_PAIR_COUNT: usize = 2;
/// Uniform distribution over the band sweep: variance = displacement^2 / 12.
const UNIFORM_VARIANCE_DIVISOR: f64 = 12.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HorizontalOutcomeKind {
    HorizontalPosition,
    Bearing,
    Heard,
}

impl HorizontalOutcomeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HorizontalPosition => "horizontal_position",
            Self::Bearing => "bearing",
            Self::Heard => "heard",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HorizontalOutcomeReason {
    Bounded,
    DistinctAlternatives,
    HeightSweepUnbounded,
    RadialUnbounded,
    NoNearFieldSolution,
    BearingUnbounded,
    InconsistentClosure,
}

impl HorizontalOutcomeReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bounded => "bounded",
            Self::DistinctAlternatives => "distinct_alternatives",
            Self::HeightSweepUnbounded => "height_sweep_unbounded",
            Self::RadialUnbounded => "radial_unbounded",
            Self::NoNearFieldSolution => "no_near_field_solution",
            Self::BearingUnbounded => "bearing_unbounded",
            Self::InconsistentClosure => "inconsistent_closure",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct HeightConstrainedHorizontalOutcome {
    pub kind: HorizontalOutcomeKind,
    pub reason: HorizontalOutcomeReason,
    pub source_z_min_m: f64,
    pub source_z_max_m: f64,
    pub plane_z_m: f64,
    pub centroid_xy_m: [f64; 2],
    /// The horizontal fix, or the bearing ray's projection point; None for heard.
    pub position_m: Option<[f64; 3]>,
    pub horizontal_covariance_m2: Option<Matrix2>,
    pub range_m: Option<f64>,
    pub radial_std_m: Option<f64>,
    pub azimuth_rad: Option<f64>,
    pub azimuth_std_rad: Option<f64>,
    pub closure_chi2: Option<f64>,
    pub alternative_positions_m: Vec<[f64; 3]>,
}

impl HeightConstrainedHorizontalOutcome {
    fn bare(kind: HorizontalOutcomeKind, reason: HorizontalOutcomeReason, config: &HeightConstrainedSolverConfig, centroid_xy_m: [f64; 2]) -> Self {
        Self {
            kind,
            reason,
            source_z_min_m: config.source_z_min_m,
            source_z_max_m: config.source_z_max_m,
            plane_z_m: config.plane_z_m(),
            centroid_xy_m,
            position_m: None,
            horizontal_covariance_m2: None,
            range_m: None,
            radial_std_m: None,
            azimuth_rad: None,
            azimuth_std_rad: None,
            closure_chi2: None,
            alternative_positions_m: Vec::new(),
        }
    }

    /// 3x3: the horizontal covariance plus the assumed band's vertical variance.
    pub fn position_covariance_m2(&self, vertical_variance_m2: f64) -> Option<[[f64; 3]; 3]> {
        let [[xx, xy], [_yx, yy]] = self.horizontal_covariance_m2?;
        Some([[xx, xy, 0.0], [xy, yy, 0.0], [0.0, 0.0, vertical_variance_m2]])
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeightConstrainedInputError {
    WrongNodeCount,
    NonPositiveSoundSpeed,
    UnconnectedPairs,
    DegeneratePair,
    CoincidentNodes,
    NoiseCovarianceNotPositiveDefinite,
    /// A position, std, variance or measurement is NaN/inf (or a std/variance
    /// is negative): `f64::max` would silently drop a NaN.
    NonFiniteInput,
    /// `source_z_min_m > source_z_max_m` (or a non-finite band).
    InvalidHeightBand,
    /// A node's surveyed position std or clock 1-sigma is not stated.
    MissingUncertainty,
    /// The three pair clock uncertainties imply a negative node variance.
    InconsistentPairClockUncertainty,
}

fn finite_nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn validate_inputs(
    sensors: &[PointNodeSensor],
    pairs: &[PointNodePairTdoa],
    sound_speed_mps: f64,
    config: &HeightConstrainedSolverConfig,
) -> Result<(), HeightConstrainedInputError> {
    if sensors.len() != REQUIRED_POINT_NODE_COUNT {
        return Err(HeightConstrainedInputError::WrongNodeCount);
    }
    if !(sound_speed_mps.is_finite() && sound_speed_mps > 0.0) {
        return Err(HeightConstrainedInputError::NonPositiveSoundSpeed);
    }
    if !(config.source_z_min_m.is_finite() && config.source_z_max_m.is_finite())
        || config.source_z_min_m > config.source_z_max_m
    {
        return Err(HeightConstrainedInputError::InvalidHeightBand);
    }
    let sensors_finite = sensors.iter().all(|sensor| {
        sensor.position_m.iter().all(|axis| axis.is_finite())
            && finite_nonnegative(sensor.position_std_m)
            && finite_nonnegative(sensor.clock_offset_variance_s2)
    });
    let pairs_finite = pairs
        .iter()
        .all(|pair| pair.measurement_std_s.is_finite() && pair.measurement_std_s > 0.0);
    if !(sensors_finite && pairs_finite) {
        return Err(HeightConstrainedInputError::NonFiniteInput);
    }
    let mut touched = [false; REQUIRED_POINT_NODE_COUNT];
    for pair in pairs {
        if pair.sensor_index_a >= REQUIRED_POINT_NODE_COUNT || pair.sensor_index_b >= REQUIRED_POINT_NODE_COUNT {
            return Err(HeightConstrainedInputError::DegeneratePair);
        }
        touched[pair.sensor_index_a] = true;
        touched[pair.sensor_index_b] = true;
    }
    if pairs.len() < MINIMUM_INDEPENDENT_PAIR_COUNT || touched.iter().any(|touched| !touched) {
        return Err(HeightConstrainedInputError::UnconnectedPairs);
    }
    if pairs.iter().any(|pair| pair.sensor_index_a == pair.sensor_index_b || !pair.arrival_difference_s.is_finite()) {
        return Err(HeightConstrainedInputError::DegeneratePair);
    }
    Ok(())
}

fn range_m(solve: &PlaneSolve, centroid_xy_m: [f64; 2]) -> f64 {
    distance_xy_m(solve.xy_m, centroid_xy_m)
}

/// Converged minima, duplicates merged, nearest the node centroid first (see Python).
fn distinct_minima(solves: Vec<PlaneSolve>, centroid_xy_m: [f64; 2], config: &HeightConstrainedSolverConfig) -> Vec<PlaneSolve> {
    let mut ordered: Vec<PlaneSolve> = solves.into_iter().filter(|solve| solve.converged).collect();
    ordered.sort_by(|left, right| {
        range_m(left, centroid_xy_m)
            .total_cmp(&range_m(right, centroid_xy_m))
            .then(left.cost.total_cmp(&right.cost))
    });
    let mut kept: Vec<PlaneSolve> = Vec::new();
    for solve in ordered {
        let tolerance_m = config.duplicate_minimum_distance_m.max(config.duplicate_minimum_range_fraction * range_m(&solve, centroid_xy_m));
        if kept.iter().all(|other| distance_xy_m(solve.xy_m, other.xy_m) > tolerance_m) {
            kept.push(solve);
        }
    }
    kept
}

/// The best fit past the search ceiling, published at the ceiling.
fn best_far_fit(solves: &[PlaneSolve], centroid_xy_m: [f64; 2], config: &HeightConstrainedSolverConfig) -> Option<PlaneSolve> {
    let best = solves
        .iter()
        .filter(|solve| {
            (solve.diverged || (solve.converged && range_m(solve, centroid_xy_m) > config.max_range_m)) && solve.cost <= config.closure_chi2_gate
        })
        .min_by(|left, right| {
            left.cost
                .total_cmp(&right.cost)
                .then(range_m(left, centroid_xy_m).total_cmp(&range_m(right, centroid_xy_m)))
        })?;
    let distance = range_m(best, centroid_xy_m);
    let direction = [(best.xy_m[0] - centroid_xy_m[0]) / distance, (best.xy_m[1] - centroid_xy_m[1]) / distance];
    Some(PlaneSolve {
        xy_m: [centroid_xy_m[0] + config.max_range_m * direction[0], centroid_xy_m[1] + config.max_range_m * direction[1]],
        cost: best.cost,
        converged: false,
        diverged: true,
    })
}

fn band_sweep_displacement_m(
    model: &PlaneMeasurementModel<'_>,
    primary_xy_m: [f64; 2],
    centroid_xy_m: [f64; 2],
    config: &HeightConstrainedSolverConfig,
) -> Option<[f64; 2]> {
    if config.source_z_max_m <= config.source_z_min_m {
        return Some([0.0, 0.0]);
    }
    let bottom = levenberg_marquardt_on_plane(model, primary_xy_m, config.source_z_min_m, centroid_xy_m, config, config.max_range_m);
    let top = levenberg_marquardt_on_plane(model, primary_xy_m, config.source_z_max_m, centroid_xy_m, config, config.max_range_m);
    (bottom.converged && top.converged).then(|| [top.xy_m[0] - bottom.xy_m[0], top.xy_m[1] - bottom.xy_m[1]])
}

/// The strongest honest claim for three point nodes.
pub fn solve_height_constrained_horizontal(
    sensors: &[PointNodeSensor],
    pairs: &[PointNodePairTdoa],
    sound_speed_mps: f64,
    config: &HeightConstrainedSolverConfig,
) -> Result<HeightConstrainedHorizontalOutcome, HeightConstrainedInputError> {
    validate_inputs(sensors, pairs, sound_speed_mps, config)?;
    let centroid_xy_m = [
        (sensors[0].position_m[0] + sensors[1].position_m[0] + sensors[2].position_m[0]) / 3.0,
        (sensors[0].position_m[1] + sensors[1].position_m[1] + sensors[2].position_m[1]) / 3.0,
    ];
    let mut aperture_m = 0.0_f64;
    for first in 0..3 {
        for second in first + 1..3 {
            let (a, b) = (sensors[first].position_m, sensors[second].position_m);
            aperture_m = aperture_m.max((a[0] - b[0]).hypot(a[1] - b[1]));
        }
    }
    if !(aperture_m > 0.0) {
        return Err(HeightConstrainedInputError::CoincidentNodes);
    }
    let information = information_matrix(&pair_noise_covariance_s2(sensors, pairs, sound_speed_mps))
        .ok_or(HeightConstrainedInputError::NoiseCovarianceNotPositiveDefinite)?;
    let model = PlaneMeasurementModel::new(sensors, pairs, sound_speed_mps, information);
    let plane_z_m = config.plane_z_m();
    let bare = |kind, reason| HeightConstrainedHorizontalOutcome::bare(kind, reason, config, centroid_xy_m);

    let solves: Vec<PlaneSolve> = seed_points_xy_m(centroid_xy_m, aperture_m, config)
        .into_iter()
        .map(|seed| {
            levenberg_marquardt_on_plane(&model, seed, plane_z_m, centroid_xy_m, config, config.max_range_m * config.far_alternative_search_range_multiple)
        })
        .collect();
    let within_ceiling: Vec<PlaneSolve> =
        solves.iter().copied().filter(|solve| solve.converged && range_m(solve, centroid_xy_m) <= config.max_range_m).collect();
    let minima = distinct_minima(within_ceiling, centroid_xy_m, config);
    let survivors: Vec<PlaneSolve> = minima.iter().copied().filter(|solve| solve.cost <= config.closure_chi2_gate).collect();
    let far_fit = best_far_fit(&solves, centroid_xy_m, config);
    if survivors.is_empty() {
        if far_fit.is_some() {
            return Ok(plane_wave_outcome(sensors, pairs, &model.information, centroid_xy_m, config));
        }
        let reason = if minima.is_empty() { HorizontalOutcomeReason::NoNearFieldSolution } else { HorizontalOutcomeReason::InconsistentClosure };
        return Ok(HeightConstrainedHorizontalOutcome {
            closure_chi2: minima.iter().map(|solve| solve.cost).min_by(f64::total_cmp),
            ..bare(HorizontalOutcomeKind::Heard, reason)
        });
    }

    // Best fit; among fits equal to rounding, the nearest (survivors are range-ordered).
    let best_cost = survivors.iter().map(|solve| solve.cost).fold(f64::INFINITY, f64::min);
    let primary_index = survivors.iter().position(|solve| solve.cost <= best_cost + config.equal_cost_tolerance).unwrap_or(0);
    let primary = survivors[primary_index];
    let others: Vec<PlaneSolve> = survivors.iter().enumerate().filter(|(index, _)| *index != primary_index).map(|(_, solve)| *solve).collect();
    let offset_m = [primary.xy_m[0] - centroid_xy_m[0], primary.xy_m[1] - centroid_xy_m[1]];
    let range = offset_m[0].hypot(offset_m[1]);
    let azimuth_rad = offset_m[1].atan2(offset_m[0]);
    let (normal, _gradient) = model.normal_and_gradient(primary.xy_m, plane_z_m);
    let Some(measurement_covariance) = inverse_2x2(normal) else {
        return Ok(HeightConstrainedHorizontalOutcome {
            closure_chi2: Some(primary.cost),
            ..bare(HorizontalOutcomeKind::Heard, HorizontalOutcomeReason::RadialUnbounded)
        });
    };
    let sweep_m = band_sweep_displacement_m(&model, primary.xy_m, centroid_xy_m, config);
    let mut covariance = measurement_covariance;
    if let Some(sweep) = sweep_m {
        for row in 0..2 {
            for column in 0..2 {
                covariance[row][column] += sweep[row] * sweep[column] / UNIFORM_VARIANCE_DIVISOR;
            }
        }
    }
    let (radial_std_m, tangential_std_m) = polar_stds_m(covariance, azimuth_rad);
    let mut alternatives: Vec<PlaneSolve> = others
        .iter()
        .copied()
        .filter(|solve| {
            mahalanobis_squared([solve.xy_m[0] - primary.xy_m[0], solve.xy_m[1] - primary.xy_m[1]], covariance) > config.distinct_alternative_chi2
        })
        .collect();
    alternatives.extend(far_fit);
    let alternative_positions_m: Vec<[f64; 3]> = alternatives.iter().map(|solve| [solve.xy_m[0], solve.xy_m[1], plane_z_m]).collect();
    let azimuth_std_rad = if range > 0.0 { tangential_std_m / range } else { f64::INFINITY };
    let interval_radial_std_m = inverse_range_interval_std_m(range, radial_std_m, aperture_m, config);
    let radial_bounded = interval_radial_std_m <= config.max_radial_std_fraction * range.max(aperture_m);
    let position_m = Some([primary.xy_m[0], primary.xy_m[1], plane_z_m]);
    if alternatives.is_empty() && sweep_m.is_some() && radial_bounded {
        let radial_unit = [azimuth_rad.cos(), azimuth_rad.sin()];
        let widening = interval_radial_std_m.powi(2) - radial_std_m.powi(2);
        let mut published = covariance;
        for row in 0..2 {
            for column in 0..2 {
                published[row][column] += widening * radial_unit[row] * radial_unit[column];
            }
        }
        return Ok(HeightConstrainedHorizontalOutcome {
            position_m,
            horizontal_covariance_m2: Some(published),
            range_m: Some(range),
            radial_std_m: Some(interval_radial_std_m),
            azimuth_rad: Some(azimuth_rad),
            azimuth_std_rad: Some(azimuth_std_rad),
            closure_chi2: Some(primary.cost),
            ..bare(HorizontalOutcomeKind::HorizontalPosition, HorizontalOutcomeReason::Bounded)
        });
    }
    let reason = if !alternatives.is_empty() {
        HorizontalOutcomeReason::DistinctAlternatives
    } else if sweep_m.is_none() {
        HorizontalOutcomeReason::HeightSweepUnbounded
    } else {
        HorizontalOutcomeReason::RadialUnbounded
    };
    // Every survivor, distinct or not, plus the far fit (see Python).
    let bearings_agree = others.iter().chain(far_fit.iter()).all(|solve| {
        let alternative_azimuth = (solve.xy_m[1] - centroid_xy_m[1]).atan2(solve.xy_m[0] - centroid_xy_m[0]);
        wrapped_angle_difference_rad(alternative_azimuth, azimuth_rad) <= config.max_bearing_std_rad
    });
    if azimuth_std_rad <= config.max_bearing_std_rad && bearings_agree {
        // Range unobserved: radial 1-sigma no tighter than the solve's range.
        let published_radial_std_m = radial_std_m.max(range);
        return Ok(HeightConstrainedHorizontalOutcome {
            position_m,
            horizontal_covariance_m2: Some(polar_covariance_m2(azimuth_rad, published_radial_std_m, tangential_std_m)),
            range_m: Some(range),
            radial_std_m: Some(published_radial_std_m),
            azimuth_rad: Some(azimuth_rad),
            azimuth_std_rad: Some(azimuth_std_rad),
            closure_chi2: Some(primary.cost),
            alternative_positions_m,
            ..bare(HorizontalOutcomeKind::Bearing, reason)
        });
    }
    let heard_reason = if reason == HorizontalOutcomeReason::RadialUnbounded { HorizontalOutcomeReason::BearingUnbounded } else { reason };
    Ok(HeightConstrainedHorizontalOutcome {
        closure_chi2: Some(primary.cost),
        alternative_positions_m,
        ..bare(HorizontalOutcomeKind::Heard, heard_reason)
    })
}

fn plane_wave_outcome(
    sensors: &[PointNodeSensor],
    pairs: &[PointNodePairTdoa],
    information: &[Vec<f64>],
    centroid_xy_m: [f64; 2],
    config: &HeightConstrainedSolverConfig,
) -> HeightConstrainedHorizontalOutcome {
    let bare = |kind| HeightConstrainedHorizontalOutcome::bare(kind, HorizontalOutcomeReason::NoNearFieldSolution, config, centroid_xy_m);
    let Some(bearing) = plane_wave_bearing(sensors, pairs, information).filter(|bearing| bearing.azimuth_std_rad <= config.max_bearing_std_rad) else {
        return bare(HorizontalOutcomeKind::Heard);
    };
    let projection_m = config.bearing_projection_range_m;
    HeightConstrainedHorizontalOutcome {
        position_m: Some([
            centroid_xy_m[0] + projection_m * bearing.azimuth_rad.cos(),
            centroid_xy_m[1] + projection_m * bearing.azimuth_rad.sin(),
            config.plane_z_m(),
        ]),
        horizontal_covariance_m2: Some(polar_covariance_m2(bearing.azimuth_rad, projection_m, projection_m * bearing.azimuth_std_rad)),
        range_m: Some(projection_m),
        radial_std_m: Some(projection_m),
        azimuth_rad: Some(bearing.azimuth_rad),
        azimuth_std_rad: Some(bearing.azimuth_std_rad),
        ..bare(HorizontalOutcomeKind::Bearing)
    }
}

/// Radial 1-sigma from the +-k sigma interval taken in inverse range (see Python).
fn inverse_range_interval_std_m(range: f64, radial_std_m: f64, aperture_m: f64, config: &HeightConstrainedSolverConfig) -> f64 {
    if range <= aperture_m {
        return radial_std_m;
    }
    let multiplier = config.radial_interval_sigma_multiplier;
    let inverse_range = 1.0 / range;
    let inverse_range_std = radial_std_m / (range * range);
    let far_inverse_range = inverse_range - multiplier * inverse_range_std;
    if far_inverse_range <= 0.0 {
        return f64::INFINITY;
    }
    let near_range_m = 1.0 / (inverse_range + multiplier * inverse_range_std);
    ((1.0 / far_inverse_range - near_range_m) / (2.0 * multiplier)).max(radial_std_m)
}

fn polar_stds_m(covariance: Matrix2, azimuth_rad: f64) -> (f64, f64) {
    let radial = [azimuth_rad.cos(), azimuth_rad.sin()];
    let tangential = [-radial[1], radial[0]];
    (
        quadratic_form_2x2(covariance, radial).max(0.0).sqrt(),
        quadratic_form_2x2(covariance, tangential).max(0.0).sqrt(),
    )
}

fn mahalanobis_squared(offset_m: [f64; 2], covariance: Matrix2) -> f64 {
    inverse_2x2(covariance).map_or(f64::INFINITY, |inverse| quadratic_form_2x2(inverse, offset_m))
}
