//! Hidden `tdoa-solver-oracle` subcommand: runs `minimappr_core::tdoa_solver`
//! on a batch of cases supplied as JSON on stdin and prints one JSON result per
//! case. Used by `tests/test_tdoa_solver_cross_language_parity.py` to compare
//! the Rust port against Python `cartesian_tdoa.solve_cartesian_tdoa` and
//! `multi_node_bearing_fusion.fuse_bearings` goldens.
//!
//! Non-finite floats (e.g. `gdop = inf`) are emitted as JSON `null`. Every
//! result also carries `compute_seconds`, the solve's own wall time.

use std::collections::BTreeMap;

use minimappr_core::tdoa_solver::bearing_fusion::{
    fuse_bearings, BearingFusionConfig, BearingObservation,
};
use minimappr_core::tdoa_solver::cartesian_tdoa_solve::{
    solve_cartesian_tdoa, CartesianRefinementEngine, CartesianTdoaSolveRequest, ClockOffsetUncertainty, NodePositionUncertainty,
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
struct BearingPriorInput {
    direction: [f64; 3],
    strength: f64,
    quality: f64,
}

#[derive(Deserialize)]
struct BearingConstraintInput {
    node_id: String,
    origin_m: [f64; 3],
    direction: [f64; 3],
    strength: f64,
    quality: f64,
}

#[derive(Deserialize)]
struct AmplitudeConstraintInput {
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
// Absent keys take the Rust defaults while Python's `run_python_case` takes
// its own: the goldens' default-keyed cases pin that both equal the live config.
fn default_curvature_evidence_timing_floor_seconds() -> f64 {
    DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS
}
fn default_minimum_near_field_range_apertures() -> f64 {
    DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES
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

#[derive(Deserialize)]
struct CartesianCaseInput {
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

#[derive(Deserialize)]
struct BearingFusionCaseInput {
    observations: Vec<BearingObservation>,
    #[serde(default)]
    config: Option<BearingFusionConfig>,
}

fn vector(values: [f64; 3]) -> Vector3<f64> {
    Vector3::new(values[0], values[1], values[2])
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
        .map(|row| (0..3)
            .map(|column| matrix[(row, column)])
            .collect::<Vec<_>>())
        .collect::<Vec<_>>())
}

fn run_cartesian_case(input: CartesianCaseInput) -> Value {
    // `CartesianTdoaSolveRequest` is `#[non_exhaustive]`: required inputs go
    // through `with_defaults`, the rest are assigned (pinned explicitly so a
    // changed library default cannot silently move the parity oracle).
    let mut request = CartesianTdoaSolveRequest::with_defaults(
        input
            .sensor_positions
            .into_iter()
            .map(|(sensor_id, position)| (sensor_id, vector(position)))
            .collect(),
        input.measurements,
        input.sound_speed_mps,
        input.sample_rate_hz,
        input.interpolation_factor,
        input.reference_sensor,
        input.reference_tdoa_s,
    );
    request.bearing_prior = input.bearing_prior.map(|prior| BearingPrior {
        direction: vector(prior.direction),
        strength: prior.strength,
        quality: prior.quality,
    });
    request.bearing_constraints = input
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
    request.amplitude_constraints = input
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
    request.far_field_initial_range_m = input.far_field_initial_range_m;
    request.far_field_prior_radial_std_m = input.far_field_prior_radial_std_m;
    request.radial_refinement_enabled = input.radial_refinement_enabled;
    request.far_field_max_range_m = input.far_field_max_range_m;
    request.bearing_observed_obs_floor = input.bearing_observed_obs_floor;
    request.canopy_height_prior = None;
    request.refinement_engine = CartesianRefinementEngine::ScipyTrfParity;
    request.clock_offset_uncertainty = input.clock_offset_std_s.map(|clock_offset_std_s| ClockOffsetUncertainty {
        sensor_clock_ids: input.sensor_node_ids.clone().unwrap_or_default(),
        clock_offset_std_s,
    });
    request.plane_mirror_covariance_enabled = true;
    request.compact_array_guard = CompactArrayGuardSettings {
        curvature_evidence_timing_floor_seconds: input.curvature_evidence_timing_floor_seconds,
        minimum_near_field_range_apertures: input.minimum_near_field_range_apertures,
    };
    request.node_position_uncertainty = input.node_position_std_m.map(|node_position_std_m| NodePositionUncertainty {
        sensor_node_ids: input.sensor_node_ids.clone().unwrap_or_default(),
        node_position_std_m,
    });
    request.sensor_node_ids = input.sensor_node_ids;
    request.cone_radial_std_floor_m = input.cone_radial_std_floor_m;
    request.network_curvature_guard_enabled = input.network_curvature_guard_enabled;
    request.tdoa_outlier_scale_s = input.tdoa_outlier_scale_seconds;
    request.sound_speed_uncertainty_fraction = input.sound_speed_uncertainty_fraction;
    match solve_cartesian_tdoa(&request) {
        Ok(solve) => json!({
            "position_m": [solve.position_m.x, solve.position_m.y, solve.position_m.z],
            "covariance_m2": matrix_rows(&solve.covariance_m2),
            "confidence": solve.confidence,
            "gdop": finite_or_null(solve.gdop),
            "residual_rms_seconds": solve.residual_rms_seconds,
            "radial_observability": solve.radial_observability,
            "range_projection_mode": solve.range_projection_mode,
            "condition_number": finite_or_null(solve.condition_number),
        }),
        Err(error) => json!({ "error": error.to_string() }),
    }
}

fn run_bearing_fusion_case(input: BearingFusionCaseInput) -> Value {
    let config = input.config.unwrap_or_default();
    match fuse_bearings(&input.observations, &config) {
        Ok(fused) => json!({
            "position_m": [fused.position_m.x, fused.position_m.y, fused.position_m.z],
            "covariance_m2": matrix_rows(&fused.covariance_m2),
            "range_m": fused.range_m,
            "confidence": fused.confidence,
            "contributor_node_ids": fused.contributor_node_ids,
        }),
        Err(rejection) => json!({ "rejection": rejection.reason() }),
    }
}

/// Input: `{"cases": [{"kind": "cartesian" | "bearing_fusion", ...}, ...]}`.
/// Output: `{"results": [...]}` in case order.
pub fn run_tdoa_solver_oracle() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use std::io::Read;

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let value: Value = serde_json::from_str(&input)?;
    let mut results = Vec::new();
    for case in value["cases"].as_array().ok_or("cases")? {
        // Deserialize outside the timed span: `compute_seconds` is the solve
        // alone (the Python-vs-Rust scorecard's in-process latency).
        let (mut result, compute_seconds) = match case["kind"].as_str().ok_or("kind")? {
            "cartesian" => {
                let input: CartesianCaseInput = serde_json::from_value(case.clone())?;
                let started = std::time::Instant::now();
                (run_cartesian_case(input), started.elapsed().as_secs_f64())
            }
            "bearing_fusion" => {
                let input: BearingFusionCaseInput = serde_json::from_value(case.clone())?;
                let started = std::time::Instant::now();
                (run_bearing_fusion_case(input), started.elapsed().as_secs_f64())
            }
            other => return Err(format!("unknown case kind {other:?}").into()),
        };
        result["compute_seconds"] = json!(compute_seconds);
        results.push(result);
    }
    println!("{}", serde_json::to_string(&json!({ "results": results }))?);
    Ok(())
}
