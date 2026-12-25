//! Multi-start Cartesian TDOA solve ([`solve_cartesian_tdoa`]); a numerical
//! port of the MinimapPR server's Python solver. Default settings match the
//! server solver.
//!
//! The LM engine differs from the server's SciPy TRF in two ways that change
//! results negligibly:
//! - Plain LM replaces SciPy TRF with `loss="soft_l1"`. The first fit's loss
//!   scale is 1 s and its residuals ~1e-5 s, so soft-L1 is least squares; the
//!   outlier refit ([`super::outlier_pair_refit`]) puts its own loss into the
//!   residuals.
//! - LM uses the analytic Jacobian (SciPy used 2-point finite differences).
//!
//! Optional extension: a [`CanopyHeightPrior`] row plus a z-mirrored restart of
//! the best candidate.

use std::collections::BTreeMap;

use nalgebra::{DMatrix, DVector, Vector3};

use super::canopy_height_prior::CanopyHeightPrior;
use super::cartesian_initial_positions::{array_aperture_m, initial_positions};
use super::cartesian_solve_quality::{independent_delay_noise_scale, finalize_cartesian_solution, CartesianFinalizationInputs};
use super::far_field_model_selection::{
    curvature_evidence_timing_noise_std_seconds, far_field_alternative_if_curvature_unsupported,
    CompactArrayGuardSettings, FarFieldGuardInputs,
};
use super::network_curvature_guard::{
    network_far_field_alternative_if_curvature_unsupported, NetworkCurvatureGuardInputs,
};
use super::levenberg_marquardt_driver::{
    refine_position_with_retry, residual_cost, PositionResidualModel,
};
use super::measurement_types::{
    AmplitudeRatioConstraint, BearingPrior, PairTdoaMeasurement, SensorPositions,
    SpatialBearingConstraint,
};
use super::outlier_pair_refit::{
    refit_without_outlier_pairs, DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION, DEFAULT_TDOA_OUTLIER_SCALE_S,
};
use super::radial_range_refinement::{
    adaptive_radial_refinement, radial_standard_deviation, RadialRefinementRequest,
};
use super::scipy_trf_compatible::{scipy_trf_least_squares, scipy_trf_linear_least_squares, TrfSettings};
use super::spatial_constraint_terms::{
    append_bearing_jacobian, append_bearing_residual, append_spatial_constraint_jacobian,
    append_spatial_constraint_residuals, append_tdoa_jacobian, append_tdoa_residuals,
    stack_jacobian_rows, validate_measurement_sensors, EPSILON,
};
use super::TdoaSolverError;
use crate::range_projection::{CONE_RADIAL_STD_FLOOR_M, RANGE_ASYMPTOTIC, RANGE_REFINED};

pub use super::cartesian_initial_positions::{
    FAR_START_APERTURE_MULTIPLIER, FAR_START_MINIMUM_RANGE_M, MAX_REFINEMENT_START_COUNT,
};
pub use super::cartesian_solve_quality::CartesianTdoaSolve;

/// Floor on the observability factor once the bearing is well observed.
pub const BEARING_OBSERVED_OBS_FACTOR_FLOOR: f64 = 1.0;
pub const COMPACT_ARRAY_RADIAL_REFINEMENT_APERTURE_MULTIPLIER: f64 = 2.0;
pub const PRIOR_DOMINATED_ASYMPTOTIC_RADIAL_STD_FRACTION: f64 = 0.9;
pub const DEFAULT_ASYMPTOTIC_RADIAL_STD_FRACTION: f64 = 5.0;
pub const DEFAULT_FAR_FIELD_INITIAL_RANGE_M: f64 = 50.0;
/// Position-std floor (metres) regardless of sample rate.
pub const MINIMUM_POSITION_STD_FLOOR_M: f64 = 0.05;
/// Minimum radius of the radial search as a fraction of the aperture.
pub const RADIAL_SEARCH_MINIMUM_APERTURE_FRACTION: f64 = 0.5;
/// Radial refinement must improve the RMS by at least this fraction to be kept.
pub const RADIAL_REFINEMENT_MINIMUM_RELATIVE_IMPROVEMENT: f64 = 1.0e-4;

/// Which nonlinear refinement drives the multi-start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CartesianRefinementEngine {
    /// Reproduces SciPy TRF iterates (incl. its early `gtol` stop on
    /// second-scale residuals): matches the MinimapPR server; the default.
    ScipyTrfParity,
    /// MINPACK LM to full convergence. Same answer on well-conditioned
    /// layouts; on compact arrays it finds the true (noise-driven) minimum,
    /// which the server's range-mode thresholds were not calibrated for.
    LevenbergMarquardt,
}

/// Inputs to [`solve_cartesian_tdoa`]. `#[non_exhaustive]`: build with
/// [`Self::with_defaults`], then assign the optional fields you need.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CartesianTdoaSolveRequest {
    /// Sensor id to position (metres, ENU).
    pub sensor_positions: SensorPositions,
    /// Pair TDOAs; each id must appear in `sensor_positions`.
    pub measurements: Vec<PairTdoaMeasurement>,
    /// Speed of sound, m/s.
    pub sound_speed_mps: f64,
    /// Audio sample rate (Hz); with `interpolation_factor` it sets the timing
    /// quantisation that scales the covariance and the position-std floor.
    pub sample_rate_hz: u32,
    /// Cross-correlation upsampling factor used to produce the TDOAs.
    pub interpolation_factor: u32,
    /// Sensor id whose arrival time is the zero of `reference_tdoa_s`.
    pub reference_sensor: String,
    /// Sensor id to `arrival(sensor) - arrival(reference_sensor)` in seconds.
    /// Seeds the initial positions; the reference sensor itself is omitted.
    pub reference_tdoa_s: BTreeMap<String, f64>,
    /// Array-level bearing prior about the sensor centroid (`None` = unused).
    pub bearing_prior: Option<BearingPrior>,
    /// Node-local bearing rays added as residual rows.
    pub bearing_constraints: Vec<SpatialBearingConstraint>,
    /// Cross-node amplitude-ratio rows (1/r spreading).
    pub amplitude_constraints: Vec<AmplitudeRatioConstraint>,
    /// Range (m) of the far-field start and the range assumed when projecting
    /// along a bearing.
    pub far_field_initial_range_m: f64,
    /// 1-sigma radial uncertainty (m) of the far-field prior, if known.
    pub far_field_prior_radial_std_m: Option<f64>,
    /// Run the adaptive radial range refinement after the LM solve.
    pub radial_refinement_enabled: bool,
    /// Maximum range (m): bounds the radial range search
    /// (`radial_range_refinement`); `None` leaves it unbounded.
    pub far_field_max_range_m: Option<f64>,
    /// See [`BEARING_OBSERVED_OBS_FACTOR_FLOOR`].
    pub bearing_observed_obs_floor: f64,
    /// Optional height prior; `None` disables it.
    pub canopy_height_prior: Option<CanopyHeightPrior>,
    pub refinement_engine: CartesianRefinementEngine,
    /// Stated node position accuracies
    /// widen the covariance (`tdoa_node_position_covariance`); `None` keeps
    /// the timing-only covariance.
    pub node_position_uncertainty: Option<NodePositionUncertainty>,
    /// Each node's stated clock offset adds
    /// the shared-clock cross-pair correlation the independent pair weights
    /// leave out (`cartesian_supplementary_covariance`); `None` adds nothing.
    pub clock_offset_uncertainty: Option<ClockOffsetUncertainty>,
    /// Add the flat-layout mirror
    /// solution's spread (`tdoa_plane_mirror_covariance`).
    pub plane_mirror_covariance_enabled: bool,
    /// The compact-array guard's timing
    /// floor (0 = legacy one-interpolated-sample floor) and near-field radius
    /// in apertures (0 = off).
    pub compact_array_guard: CompactArrayGuardSettings,
    /// Sensor id -> node id. `None` is one array.
    /// Decides whether a far-field bearing is one array's (asymptotic,
    /// bearing_only) or a network's (bearing-projected).
    pub sensor_node_ids: Option<BTreeMap<String, String>>,
    /// Floor (m) of the bearing-cone radial std of an unobservable-range
    /// solve (`range_projection::bearing_cone_radial_std_with_floor_m`);
    /// default [`CONE_RADIAL_STD_FLOOR_M`].
    pub cone_radial_std_floor_m: f64,
    /// Network curvature guard (plan 2.5, default off): a multi-node fix
    /// whose curvature evidence does not beat the declared clock/position
    /// noise becomes a bearing placeholder
    /// ([`super::network_curvature_guard`]). Needs `sensor_node_ids`.
    pub network_curvature_guard_enabled: bool,
    /// Pairs that miss by more than this and three of their own sigmas (s) are left
    /// out ([`super::outlier_pair_refit`]); 0 = plain least squares.
    pub tdoa_outlier_scale_s: f64,
    /// 1-sigma relative error of `sound_speed_mps` along a path (temperature, wind).
    pub sound_speed_uncertainty_fraction: f64,
}

/// Sensor id -> node id, and each node's per-axis 1-sigma position error (m).
/// A sensor or node missing from the maps states no error.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NodePositionUncertainty {
    pub sensor_node_ids: BTreeMap<String, String>,
    pub node_position_std_m: BTreeMap<String, f64>,
}

/// Sensor id -> clock id (its node), and each clock's 1-sigma offset (s).
/// A sensor or clock missing from the maps states no offset.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ClockOffsetUncertainty {
    pub sensor_clock_ids: BTreeMap<String, String>,
    pub clock_offset_std_s: BTreeMap<String, f64>,
}

impl CartesianTdoaSolveRequest {
    /// A request with default values for every optional field.
    pub fn with_defaults(
        sensor_positions: SensorPositions,
        measurements: Vec<PairTdoaMeasurement>,
        sound_speed_mps: f64,
        sample_rate_hz: u32,
        interpolation_factor: u32,
        reference_sensor: String,
        reference_tdoa_s: BTreeMap<String, f64>,
    ) -> Self {
        Self {
            sensor_positions,
            measurements,
            sound_speed_mps,
            sample_rate_hz,
            interpolation_factor,
            reference_sensor,
            reference_tdoa_s,
            bearing_prior: None,
            bearing_constraints: Vec::new(),
            amplitude_constraints: Vec::new(),
            far_field_initial_range_m: DEFAULT_FAR_FIELD_INITIAL_RANGE_M,
            far_field_prior_radial_std_m: None,
            radial_refinement_enabled: true,
            far_field_max_range_m: None,
            bearing_observed_obs_floor: BEARING_OBSERVED_OBS_FACTOR_FLOOR,
            canopy_height_prior: None,
            refinement_engine: CartesianRefinementEngine::ScipyTrfParity,
            node_position_uncertainty: None,
            clock_offset_uncertainty: None,
            plane_mirror_covariance_enabled: true,
            compact_array_guard: CompactArrayGuardSettings::default(),
            sensor_node_ids: None,
            cone_radial_std_floor_m: CONE_RADIAL_STD_FLOOR_M,
            network_curvature_guard_enabled: false,
            tdoa_outlier_scale_s: DEFAULT_TDOA_OUTLIER_SCALE_S,
            sound_speed_uncertainty_fraction: DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION,
        }
    }

    /// Every sensor on one node (a sensor missing from the map is its own node).
    pub fn spans_single_array(&self) -> bool {
        let Some(sensor_node_ids) = &self.sensor_node_ids else {
            return true;
        };
        let mut nodes = self
            .sensor_positions
            .keys()
            .map(|sensor_id| sensor_node_ids.get(sensor_id).unwrap_or(sensor_id));
        match nodes.next() {
            Some(first) => nodes.all(|node| node == first),
            None => true,
        }
    }
}

/// TDOA, bearing and constraint residuals (seconds-scaled; bearing rows are
/// scaled by the sample period), plus the optional canopy row.
pub struct CartesianResidualModel<'request> {
    pub request: &'request CartesianTdoaSolveRequest,
    pub centroid_m: Vector3<f64>,
    pub sample_time_std_s: f64,
}

impl PositionResidualModel for CartesianResidualModel<'_> {
    fn residuals(&self, position_m: &Vector3<f64>) -> DVector<f64> {
        let request = self.request;
        let mut rows = Vec::new();
        append_tdoa_residuals(
            &mut rows,
            position_m,
            &request.sensor_positions,
            &request.measurements,
            request.sound_speed_mps,
        );
        if let Some(prior) = &request.bearing_prior {
            append_bearing_residual(
                &mut rows,
                position_m,
                &self.centroid_m,
                &prior.direction,
                self.sample_time_std_s,
                prior.strength,
            );
        }
        append_spatial_constraint_residuals(
            &mut rows,
            position_m,
            &request.bearing_constraints,
            &request.amplitude_constraints,
            self.sample_time_std_s,
        );
        if let Some(canopy) = &request.canopy_height_prior {
            rows.push(canopy.residual(position_m, self.sample_time_std_s));
        }
        DVector::from_vec(rows)
    }

    fn jacobian(&self, position_m: &Vector3<f64>) -> DMatrix<f64> {
        let request = self.request;
        let mut rows = Vec::new();
        append_tdoa_jacobian(
            &mut rows,
            position_m,
            &request.sensor_positions,
            &request.measurements,
            request.sound_speed_mps,
            0.0,
        );
        if let Some(prior) = &request.bearing_prior {
            append_bearing_jacobian(
                &mut rows,
                position_m,
                &self.centroid_m,
                self.sample_time_std_s,
                prior.strength,
            );
        }
        append_spatial_constraint_jacobian(
            &mut rows,
            position_m,
            &request.bearing_constraints,
            &request.amplitude_constraints,
            self.sample_time_std_s,
        );
        if let Some(canopy) = &request.canopy_height_prior {
            rows.push(canopy.jacobian(position_m, self.sample_time_std_s));
        }
        stack_jacobian_rows(&rows)
    }
}

/// Jacobian used for observability/covariance: TDOA (with Python's `+ε`
/// distance offset) and spatial constraints, *without* the bearing prior rows.
pub fn observability_jacobian(
    request: &CartesianTdoaSolveRequest,
    position_m: &Vector3<f64>,
    sample_time_std_s: f64,
) -> DMatrix<f64> {
    let mut rows = Vec::new();
    append_tdoa_jacobian(
        &mut rows,
        position_m,
        &request.sensor_positions,
        &request.measurements,
        request.sound_speed_mps,
        EPSILON,
    );
    append_spatial_constraint_jacobian(
        &mut rows,
        position_m,
        &request.bearing_constraints,
        &request.amplitude_constraints,
        sample_time_std_s,
    );
    if let Some(canopy) = &request.canopy_height_prior {
        rows.push(canopy.jacobian(position_m, sample_time_std_s));
    }
    stack_jacobian_rows(&rows)
}

fn root_mean_square(values: &DVector<f64>) -> f64 {
    (values.dot(values) / values.len().max(1) as f64).sqrt()
}

/// SciPy `least_squares` settings used by the Python solver: first pass…
pub const SCIPY_PRIMARY_TRF_SETTINGS: TrfSettings = TrfSettings {
    ftol: 1.0e-9,
    xtol: 1.0e-9,
    gtol: 1.0e-9,
    max_function_evaluations: 100,
};
/// …and the retry from a non-converged first pass.
pub const SCIPY_RETRY_TRF_SETTINGS: TrfSettings = TrfSettings {
    ftol: 1.0e-11,
    xtol: 1.0e-11,
    gtol: 1.0e-11,
    max_function_evaluations: 500,
};

/// The first position of lowest cost.
fn lowest_cost(candidates: &[(f64, Vector3<f64>)]) -> Option<Vector3<f64>> {
    candidates
        .iter()
        .min_by(|(cost_a, _), (cost_b, _)| cost_a.total_cmp(cost_b))
        .map(|(_, position)| *position)
}

/// Bounds the outlier refit's time; Python `MAX_REFIT_EVALUATIONS`.
const MAX_REFIT_EVALUATIONS: usize = 60;

/// The rows in sample times, as Python fits them: the solver's tolerances and guards are
/// partly absolute, and squared seconds fall below them short of the minimum.
struct InSampleTimes<'model> {
    model: &'model dyn PositionResidualModel,
    sample_time_std_s: f64,
}

impl PositionResidualModel for InSampleTimes<'_> {
    fn residuals(&self, position_m: &Vector3<f64>) -> DVector<f64> {
        self.model.residuals(position_m) / self.sample_time_std_s
    }

    fn jacobian(&self, position_m: &Vector3<f64>) -> DMatrix<f64> {
        self.model.jacobian(position_m) / self.sample_time_std_s
    }
}

const REFIT_TRF_SETTINGS: TrfSettings =
    TrfSettings { max_function_evaluations: MAX_REFIT_EVALUATIONS, ..SCIPY_PRIMARY_TRF_SETTINGS };

/// One refinement; `Some((cost, x))` for an accepted candidate.
fn refine_from_start(
    model: &dyn PositionResidualModel,
    start: Vector3<f64>,
    engine: CartesianRefinementEngine,
    residual_scale: f64,
) -> Option<(f64, Vector3<f64>)> {
    let position = match engine {
        CartesianRefinementEngine::LevenbergMarquardt => {
            let outcome = refine_position_with_retry(model, start, residual_scale);
            outcome.converged.then_some(outcome.position_m)?
        }
        CartesianRefinementEngine::ScipyTrfParity => {
            let mut outcome = scipy_trf_least_squares(model, start, &SCIPY_PRIMARY_TRF_SETTINGS)?;
            if !outcome.success && outcome.position_m.iter().all(|value| value.is_finite()) {
                outcome = scipy_trf_least_squares(model, outcome.position_m, &SCIPY_RETRY_TRF_SETTINGS)?;
            }
            (outcome.success && outcome.jacobian_finite).then_some(outcome.position_m)?
        }
    };
    finite_candidate(model, position)
}

/// One fit of the outlier refit. Like Python's, an unconverged one still counts: its
/// cost decides, and the budget is what bounds the solve time.
fn refit_from_start(
    model: &dyn PositionResidualModel,
    start: Vector3<f64>,
    engine: CartesianRefinementEngine,
    sample_time_std_s: f64,
) -> Option<(f64, Vector3<f64>)> {
    let position = match engine {
        CartesianRefinementEngine::LevenbergMarquardt => {
            refine_position_with_retry(model, start, 1.0 / sample_time_std_s).position_m
        }
        CartesianRefinementEngine::ScipyTrfParity => {
            let model = InSampleTimes { model, sample_time_std_s };
            scipy_trf_linear_least_squares(&model, start, &REFIT_TRF_SETTINGS)?.position_m
        }
    };
    finite_candidate(model, position)
}

fn finite_candidate(model: &dyn PositionResidualModel, position: Vector3<f64>) -> Option<(f64, Vector3<f64>)> {
    let cost = residual_cost(model, &position);
    (cost.is_finite() && position.iter().all(|value| value.is_finite())).then_some((cost, position))
}

pub fn solve_cartesian_tdoa(
    request: &CartesianTdoaSolveRequest,
) -> Result<CartesianTdoaSolve, TdoaSolverError> {
    if request.sensor_positions.is_empty() {
        return Err(TdoaSolverError::EmptySystem("sensor_positions"));
    }
    validate_measurement_sensors(&request.sensor_positions, &request.measurements)?;
    let sensor_count = request.sensor_positions.len() as f64;
    let centroid_m = request
        .sensor_positions
        .values()
        .fold(Vector3::zeros(), |sum, position| sum + position)
        / sensor_count;
    let aperture_m = array_aperture_m(&request.sensor_positions);
    let interpolated_rate =
        request.sample_rate_hz as f64 * request.interpolation_factor.max(1) as f64;
    let sample_time_std_s = 1.0 / interpolated_rate.max(1.0);
    let minimum_position_std_m =
        (request.sound_speed_mps * sample_time_std_s).max(MINIMUM_POSITION_STD_FLOOR_M);
    let has_tdoa_measurements = !request.measurements.is_empty();

    let model = CartesianResidualModel {
        request,
        centroid_m,
        sample_time_std_s,
    };
    let (starts, plane_wave_direction) =
        initial_positions(request, &centroid_m, aperture_m, minimum_position_std_m)?;
    let residual_scale = 1.0 / sample_time_std_s;
    let refine =
        |start: Vector3<f64>| refine_from_start(&model, start, request.refinement_engine, residual_scale);
    let mut candidates: Vec<(f64, Vector3<f64>)> = starts.into_iter().filter_map(refine).collect();
    if let (Some(canopy), Some(position)) = (&request.canopy_height_prior, lowest_cost(&candidates)) {
        let probes = canopy.band_probe_starts(&position, centroid_m.z);
        candidates.extend(probes.into_iter().filter_map(refine));
    }
    let mut best_position =
        lowest_cost(&candidates).ok_or(TdoaSolverError::RefinementDidNotConverge)?;
    let outlier_refit = refit_without_outlier_pairs(
        request,
        &model,
        candidates.iter().map(|(_, position)| *position),
        &best_position,
        &centroid_m,
        sample_time_std_s,
        |refit_model, start| refit_from_start(refit_model, start, request.refinement_engine, sample_time_std_s),
    );
    let mut range_search_model: &dyn PositionResidualModel = &model;
    let mut range_projection_mode: &'static str = RANGE_REFINED;
    let mut radial_refinement_std_m: Option<f64> = None;
    let placeholder_range_m = request.far_field_initial_range_m.max(aperture_m).max(minimum_position_std_m);
    let at_range = |position_m: Vector3<f64>, range_m: f64| {
        let offset_m = position_m - centroid_m;
        centroid_m + offset_m * (range_m / offset_m.norm().max(EPSILON))
    };
    if let Some(refit) = &outlier_refit {
        best_position = refit.position_m;
        range_search_model = &refit.model;
        if !refit.range_is_measured {
            best_position = at_range(best_position, placeholder_range_m);
            range_projection_mode = RANGE_ASYMPTOTIC;
            radial_refinement_std_m = Some(placeholder_range_m);
        }
    }
    let informative_request = outlier_refit.as_ref().and_then(|refit| refit.informative_request(request));
    let informative_request = informative_request.as_ref().unwrap_or(request);

    let mut residual_rms_s = root_mean_square(&model.residuals(&best_position));
    let mut effective_time_std_s = residual_rms_s.max(sample_time_std_s);
    let preliminary_jacobian = observability_jacobian(informative_request, &best_position, sample_time_std_s);
    let best_range_before_radial_refinement_m = (best_position - centroid_m).norm();
    let preliminary_radial_std_m = radial_standard_deviation(
        &best_position,
        &centroid_m,
        &preliminary_jacobian,
        effective_time_std_s,
    );
    let weak_cartesian_range = preliminary_radial_std_m
        >= best_range_before_radial_refinement_m
            .max(aperture_m)
            .max(minimum_position_std_m);
    let compact_array_far_field_candidate = best_range_before_radial_refinement_m
        >= aperture_m * COMPACT_ARRAY_RADIAL_REFINEMENT_APERTURE_MULTIPLIER;
    if has_tdoa_measurements
        && request.radial_refinement_enabled
        && range_projection_mode == RANGE_REFINED
        && (weak_cartesian_range || compact_array_far_field_candidate)
    {
        let searched_rms_s = root_mean_square(&range_search_model.residuals(&best_position));
        let best_offset = best_position - centroid_m;
        let best_offset_norm = best_offset.norm();
        let refinement = adaptive_radial_refinement(&RadialRefinementRequest {
            centroid_m,
            direction: best_offset / best_offset_norm.max(EPSILON),
            initial_radius_m: best_offset_norm
                .max(request.far_field_initial_range_m)
                .max(aperture_m)
                .max(minimum_position_std_m),
            minimum_radius_m: (aperture_m * RADIAL_SEARCH_MINIMUM_APERTURE_FRACTION)
                .max(minimum_position_std_m),
            residual_model: range_search_model,
            effective_time_std_s,
            asymptotic_radial_std_fraction: Some(if request.bearing_prior.is_some() {
                PRIOR_DOMINATED_ASYMPTOTIC_RADIAL_STD_FRACTION
            } else {
                DEFAULT_ASYMPTOTIC_RADIAL_STD_FRACTION
            }),
            maximum_radius_m: request.far_field_max_range_m,
        })?;
        if refinement.fit_residual_rms_seconds
            < searched_rms_s * (1.0 - RADIAL_REFINEMENT_MINIMUM_RELATIVE_IMPROVEMENT)
        {
            best_position = refinement.position_m;
            radial_refinement_std_m = Some(refinement.radial_std_m);
            range_projection_mode = refinement.projection_mode;
            if let (Some(_), Some(maximum_m)) = (&outlier_refit, request.far_field_max_range_m) {
                if (best_position - centroid_m).norm() > maximum_m {
                    // From a distant start the search looks past the envelope.
                    best_position = at_range(best_position, maximum_m);
                    radial_refinement_std_m = Some(refinement.radial_std_m.max(maximum_m));
                    range_projection_mode = RANGE_ASYMPTOTIC;
                }
            }
            residual_rms_s = root_mean_square(&model.residuals(&best_position));
            effective_time_std_s = residual_rms_s.max(sample_time_std_s);
        }
    }
    if has_tdoa_measurements
        && request.radial_refinement_enabled
        && range_projection_mode == RANGE_REFINED
    {
        // A near-field basin that only beats a plane wave by noise is not a
        // range measurement (compact-array collapse onto the node).
        let compact_alternative =
            far_field_alternative_if_curvature_unsupported(&FarFieldGuardInputs {
                centroid_m,
                near_field_position_m: best_position,
                plane_wave_direction,
                residual_model: &model,
                near_field_residual_rms_seconds: residual_rms_s,
                timing_noise_std_seconds: curvature_evidence_timing_noise_std_seconds(
                    sample_time_std_s,
                    request.compact_array_guard.curvature_evidence_timing_floor_seconds,
                ),
                far_field_radius_m: placeholder_range_m,
                array_aperture_m: aperture_m,
                minimum_near_field_range_apertures: request
                    .compact_array_guard
                    .minimum_near_field_range_apertures,
            });
        let network_alternative = || {
            let sensor_node_ids = request.sensor_node_ids.as_ref()?;
            if !request.network_curvature_guard_enabled {
                return None;
            }
            network_far_field_alternative_if_curvature_unsupported(&NetworkCurvatureGuardInputs {
                centroid_m,
                near_field_position_m: best_position,
                plane_wave_direction,
                sensor_positions: &request.sensor_positions,
                measurements: &request.measurements,
                sensor_node_ids,
                sound_speed_mps: request.sound_speed_mps,
                reference_time_std_s: sample_time_std_s,
                timing_floor_s: request.compact_array_guard.curvature_evidence_timing_floor_seconds,
                array_aperture_m: aperture_m,
                placeholder_range_m: request.far_field_initial_range_m,
            })
        };
        if let Some(alternative) = compact_alternative.or_else(network_alternative) {
            best_position = alternative.position_m;
            range_projection_mode = RANGE_ASYMPTOTIC;
            radial_refinement_std_m = Some((best_position - centroid_m).norm());
            residual_rms_s = root_mean_square(&model.residuals(&best_position));
            effective_time_std_s = residual_rms_s.max(sample_time_std_s);
        }
    }
    let final_jacobian = observability_jacobian(informative_request, &best_position, sample_time_std_s);
    if has_tdoa_measurements {
        // Only the stated region: the range decisions above and the confidence
        // keep the plain RMS, so no position or range mode depends on this.
        let region_time_std_s = (residual_rms_s
            * independent_delay_noise_scale(request.sensor_positions.len()))
        .max(sample_time_std_s);
        if range_projection_mode == RANGE_REFINED {
            radial_refinement_std_m = radial_refinement_std_m
                .map(|radial_std_m| radial_std_m * region_time_std_s / effective_time_std_s);
        }
        effective_time_std_s = region_time_std_s;
    }
    finalize_cartesian_solution(&CartesianFinalizationInputs {
        request,
        informative_request,
        best_position_m: best_position,
        centroid_m,
        aperture_m,
        sample_time_std_s,
        minimum_position_std_m,
        residual_rms_s,
        effective_time_std_s,
        range_projection_mode,
        radial_refinement_std_m,
        preliminary_jacobian,
        final_jacobian,
    })
}
