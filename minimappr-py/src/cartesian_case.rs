//! The sidecar `tdoa-solver-oracle` cartesian case schema, so the binding is a
//! drop-in for the oracle (and for `tests/tdoa_solver_parity_cases.py` dicts).
//!
//! Mirrors `minimappr-ingest-sidecar/src/tdoa_solver_oracle.rs` field for field,
//! including defaults and the fixed request knobs (ScipyTrfParity engine, no
//! canopy prior, plane-mirror covariance on). The sidecar is a bin crate, so it
//! cannot be shared yet; `tests/test_minimappr_py_spike.py` pins bit-for-bit
//! equality with the oracle, which catches drift. If Phase 4.2 adopts the
//! binding, hoist this schema into one place both use.

use std::collections::BTreeMap;

use minimappr_core::tdoa_solver::cartesian_tdoa_solve::{
    CartesianRefinementEngine, CartesianTdoaSolve, CartesianTdoaSolveRequest, ClockOffsetUncertainty, NodePositionUncertainty,
    BEARING_OBSERVED_OBS_FACTOR_FLOOR, DEFAULT_FAR_FIELD_INITIAL_RANGE_M,
};
use minimappr_core::tdoa_solver::far_field_model_selection::{
    CompactArrayGuardSettings, DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS,
    DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
};
use minimappr_core::tdoa_solver::measurement_types::{
    AmplitudeRatioConstraint, BearingPrior, PairTdoaMeasurement, SpatialBearingConstraint,
};
use minimappr_core::tdoa_solver::nalgebra::{Matrix3, Vector3};
use serde::Deserialize;
use serde_json::{json, Value};

#[derive(Deserialize)]
pub struct BearingPriorInput {
    direction: [f64; 3],
    strength: f64,
    quality: f64,
}

#[derive(Deserialize)]
pub struct BearingConstraintInput {
    node_id: String,
    origin_m: [f64; 3],
    direction: [f64; 3],
    strength: f64,
    quality: f64,
}

#[derive(Deserialize)]
pub struct AmplitudeConstraintInput {
    node_a: String,
    node_b: String,
    origin_a_m: [f64; 3],
    origin_b_m: [f64; 3],
    measured_log_amplitude_ratio: f64,
    strength: f64,
}

fn default_far_field_initial_range_m() -> f64 {
    DEFAULT_FAR_FIELD_INITIAL_RANGE_M
}
fn default_true() -> bool {
    true
}
fn default_obs_floor() -> f64 {
    BEARING_OBSERVED_OBS_FACTOR_FLOOR
}
fn default_curvature_evidence_timing_floor_seconds() -> f64 {
    DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS
}
fn default_minimum_near_field_range_apertures() -> f64 {
    DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES
}

/// One oracle `"kind": "cartesian"` case. Unknown keys (`kind`) are ignored.
#[derive(Deserialize)]
pub struct CartesianCaseInput {
    sensor_positions: BTreeMap<String, [f64; 3]>,
    measurements: Vec<PairTdoaMeasurement>,
    sound_speed_mps: f64,
    sample_rate_hz: u32,
    interpolation_factor: u32,
    reference_sensor: String,
    reference_tdoa_s: BTreeMap<String, f64>,
    #[serde(default)]
    bearing_prior: Option<BearingPriorInput>,
    #[serde(default)]
    bearing_constraints: Vec<BearingConstraintInput>,
    #[serde(default)]
    amplitude_constraints: Vec<AmplitudeConstraintInput>,
    #[serde(default = "default_far_field_initial_range_m")]
    far_field_initial_range_m: f64,
    #[serde(default)]
    far_field_prior_radial_std_m: Option<f64>,
    #[serde(default = "default_true")]
    radial_refinement_enabled: bool,
    #[serde(default = "default_obs_floor")]
    bearing_observed_obs_floor: f64,
    #[serde(default = "default_curvature_evidence_timing_floor_seconds")]
    curvature_evidence_timing_floor_seconds: f64,
    #[serde(default = "default_minimum_near_field_range_apertures")]
    minimum_near_field_range_apertures: f64,
    #[serde(default)]
    sensor_node_ids: Option<BTreeMap<String, String>>,
    #[serde(default = "default_cone_radial_std_floor_m")]
    cone_radial_std_floor_m: f64,
    #[serde(default)]
    network_curvature_guard_enabled: bool,
    #[serde(default = "default_tdoa_outlier_scale_seconds")]
    tdoa_outlier_scale_seconds: f64,
    #[serde(default = "default_sound_speed_uncertainty_fraction")]
    sound_speed_uncertainty_fraction: f64,
    /// Node -> stated 1-sigma position error (m); needs `sensor_node_ids`.
    #[serde(default)]
    node_position_std_m: Option<BTreeMap<String, f64>>,
    /// Node -> stated 1-sigma clock offset (s); needs `sensor_node_ids`.
    #[serde(default)]
    clock_offset_std_s: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    far_field_max_range_m: Option<f64>,
}

fn default_sound_speed_uncertainty_fraction() -> f64 {
    minimappr_core::tdoa_solver::outlier_pair_refit::DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION
}
fn default_tdoa_outlier_scale_seconds() -> f64 {
    minimappr_core::tdoa_solver::outlier_pair_refit::DEFAULT_TDOA_OUTLIER_SCALE_S
}
fn default_cone_radial_std_floor_m() -> f64 {
    minimappr_core::range_projection::CONE_RADIAL_STD_FLOOR_M
}

fn vector(values: [f64; 3]) -> Vector3<f64> {
    Vector3::new(values[0], values[1], values[2])
}

impl CartesianCaseInput {
    /// `CartesianTdoaSolveRequest` is `#[non_exhaustive]`: required inputs go
    /// through `with_defaults`, every other field is pinned explicitly, like
    /// the sidecar oracle, so a changed library default cannot move results.
    pub fn into_request(self) -> CartesianTdoaSolveRequest {
        let mut request = CartesianTdoaSolveRequest::with_defaults(
            self.sensor_positions
                .into_iter()
                .map(|(sensor_id, position)| (sensor_id, vector(position)))
                .collect(),
            self.measurements,
            self.sound_speed_mps,
            self.sample_rate_hz,
            self.interpolation_factor,
            self.reference_sensor,
            self.reference_tdoa_s,
        );
        request.bearing_prior = self.bearing_prior.map(|prior| BearingPrior {
            direction: vector(prior.direction),
            strength: prior.strength,
            quality: prior.quality,
        });
        request.bearing_constraints = self
            .bearing_constraints
            .into_iter()
            .map(|constraint| SpatialBearingConstraint {
                node_id: constraint.node_id,
                origin_m: vector(constraint.origin_m),
                direction: vector(constraint.direction),
                strength: constraint.strength,
                quality: constraint.quality,
            })
            .collect();
        request.amplitude_constraints = self
            .amplitude_constraints
            .into_iter()
            .map(|constraint| AmplitudeRatioConstraint {
                node_a: constraint.node_a,
                node_b: constraint.node_b,
                origin_a_m: vector(constraint.origin_a_m),
                origin_b_m: vector(constraint.origin_b_m),
                measured_log_amplitude_ratio: constraint.measured_log_amplitude_ratio,
                strength: constraint.strength,
            })
            .collect();
        request.far_field_initial_range_m = self.far_field_initial_range_m;
        request.far_field_prior_radial_std_m = self.far_field_prior_radial_std_m;
        request.radial_refinement_enabled = self.radial_refinement_enabled;
        request.far_field_max_range_m = self.far_field_max_range_m;
        request.bearing_observed_obs_floor = self.bearing_observed_obs_floor;
        request.canopy_height_prior = None;
        request.refinement_engine = CartesianRefinementEngine::ScipyTrfParity;
        request.clock_offset_uncertainty = self.clock_offset_std_s.map(|clock_offset_std_s| ClockOffsetUncertainty {
            sensor_clock_ids: self.sensor_node_ids.clone().unwrap_or_default(),
            clock_offset_std_s,
        });
        request.plane_mirror_covariance_enabled = true;
        request.compact_array_guard = CompactArrayGuardSettings {
            curvature_evidence_timing_floor_seconds: self.curvature_evidence_timing_floor_seconds,
            minimum_near_field_range_apertures: self.minimum_near_field_range_apertures,
        };
        request.node_position_uncertainty = self.node_position_std_m.map(|node_position_std_m| NodePositionUncertainty {
            sensor_node_ids: self.sensor_node_ids.clone().unwrap_or_default(),
            node_position_std_m,
        });
        request.sensor_node_ids = self.sensor_node_ids;
        request.cone_radial_std_floor_m = self.cone_radial_std_floor_m;
        request.network_curvature_guard_enabled = self.network_curvature_guard_enabled;
        request.tdoa_outlier_scale_s = self.tdoa_outlier_scale_seconds;
        request.sound_speed_uncertainty_fraction = self.sound_speed_uncertainty_fraction;
        request
    }
}

fn finite_or_null(value: f64) -> Value {
    if value.is_finite() {
        json!(value)
    } else {
        Value::Null
    }
}

fn matrix_rows(matrix: &Matrix3<f64>) -> Value {
    json!((0..3)
        .map(|row| (0..3).map(|column| matrix[(row, column)]).collect::<Vec<_>>())
        .collect::<Vec<_>>())
}

/// Same keys and null-for-non-finite rule as the oracle's result object.
pub fn solve_to_value(solve: &CartesianTdoaSolve) -> Value {
    json!({
        "position_m": [solve.position_m.x, solve.position_m.y, solve.position_m.z],
        "covariance_m2": matrix_rows(&solve.covariance_m2),
        "confidence": solve.confidence,
        "gdop": finite_or_null(solve.gdop),
        "residual_rms_seconds": solve.residual_rms_seconds,
        "radial_observability": solve.radial_observability,
        "range_projection_mode": solve.range_projection_mode,
        "condition_number": finite_or_null(solve.condition_number),
    })
}
