//! E8 claim axes: what a candidate claimed about each call, scored
//! separately for heard, directed, bounded range and height, plus per-axis
//! (radial, tangential, vertical) normalized errors of the published fix.
//!
//! Scoring reads the candidate's outcomes *before* the reportability gates,
//! because a fix gated for unobservable range is still a published bearing
//! ray. Each pre-gate fix is put through the same gate here, so:
//! - the bounded-range claim is the first *published* fix attributed to the
//!   call (the primary fix of `bakeoff_scoring`, same clamped covariance), and
//!   its "correct" is exactly the primary-fix 95 % coverage check;
//! - the bearing claim is the first attributed fix that is published or gated
//!   only for unobservable range (out-of-range fixes are demoted to omni and
//!   claim no direction).
//!
//! None of this feeds the primary metrics or the adoption rule.

use crate::bakeoff_candidate_fix::{apply_reportability_gates, CandidateFix, CandidateSolveOutcome, ReportabilityGateConfig};
use crate::bakeoff_claim_config::{layout_shape, measured_layout_centroid_m, ClaimScoringConfig, LayoutShape};
use crate::bakeoff_config::ScoringConfig;
use crate::bakeoff_scenes::{horizontal_distance_m, BakeoffScene};
use crate::bakeoff_scoring::{attributed_call, horizontal_covariance_covers, nearest_call_for_cue, recall_gate_m};
use crate::bakeoff_windows::BakeoffTrigger;

/// Scene-level heard axis: the triggers every candidate solves from.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HeardScore {
    pub heard_by_call: Vec<bool>,
    pub trigger_count: usize,
    /// Triggers further than the tolerance from every call: detections of nothing.
    pub spurious_trigger_count: usize,
}

/// |error along axis| / stated std along that axis, for the published fix.
/// `None` per axis when the stated variance there is not positive and finite.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AxisNormalizedErrors {
    pub radial: Option<f64>,
    pub tangential: Option<f64>,
    pub vertical: Option<f64>,
}

/// One call's claims by one candidate. `Some(correct)` when claimed.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CallClaimScore {
    pub heard: bool,
    pub directed: Option<bool>,
    pub range_observable: bool,
    pub bounded_range: Option<bool>,
    pub height_observable: bool,
    pub height: Option<bool>,
    pub axis_normalized_errors: Option<AxisNormalizedErrors>,
}

pub fn score_heard(scene: &BakeoffScene, triggers: &[BakeoffTrigger], config: &ClaimScoringConfig) -> HeardScore {
    let mut score = HeardScore { heard_by_call: vec![false; scene.calls.len()], trigger_count: triggers.len(), spurious_trigger_count: 0 };
    for trigger in triggers {
        match nearest_call_for_cue(scene, trigger.node, trigger.stream_time_s) {
            Some((call, gap_s, _)) if gap_s <= config.heard_attribution_tolerance_s => score.heard_by_call[call] = true,
            _ => score.spurious_trigger_count += 1,
        }
    }
    score
}

fn azimuth_rad(from: &[f64; 3], to: &[f64; 3]) -> f64 {
    (to[1] - from[1]).atan2(to[0] - from[0])
}

fn wrapped_angle_rad(angle: f64) -> f64 {
    let wrapped = angle.rem_euclid(std::f64::consts::TAU);
    wrapped.min(std::f64::consts::TAU - wrapped)
}

fn quadratic_form(covariance: &[[f64; 3]; 3], axis: &[f64; 3]) -> f64 {
    (0..3).map(|row| (0..3).map(|column| axis[row] * 0.5 * (covariance[row][column] + covariance[column][row]) * axis[column]).sum::<f64>()).sum()
}

fn normalized_error_along(error: &[f64; 3], covariance: &[[f64; 3]; 3], axis: &[f64; 3]) -> Option<f64> {
    let variance = quadratic_form(covariance, axis);
    let along: f64 = (0..3).map(|index| error[index] * axis[index]).sum();
    (variance.is_finite() && variance > 0.0).then(|| along.abs() / variance.sqrt())
}

/// Radial = horizontal direction centroid → truth; tangential ⟂ it; vertical = z.
pub fn axis_normalized_errors(fix: &CandidateFix, truth: &[f64; 3], centroid: &[f64; 3]) -> Option<AxisNormalizedErrors> {
    let covariance = fix.covariance_m2.as_ref()?;
    let error: [f64; 3] = std::array::from_fn(|axis| fix.position_m[axis] - truth[axis]);
    let horizontal_range_m = horizontal_distance_m(truth, centroid);
    let (radial, tangential) = if horizontal_range_m > 0.0 {
        let radial_axis = [(truth[0] - centroid[0]) / horizontal_range_m, (truth[1] - centroid[1]) / horizontal_range_m, 0.0];
        let tangential_axis = [-radial_axis[1], radial_axis[0], 0.0];
        (normalized_error_along(&error, covariance, &radial_axis), normalized_error_along(&error, covariance, &tangential_axis))
    } else {
        (None, None)
    };
    Some(AxisNormalizedErrors { radial, tangential, vertical: normalized_error_along(&error, covariance, &[0.0, 0.0, 1.0]) })
}

/// The fix after the reportability gate (clamped covariance), or the rejection reason.
fn gated(fix: &CandidateFix, centroid: &[f64; 3], config: &ReportabilityGateConfig) -> Result<CandidateFix, String> {
    let mut single = CandidateSolveOutcome { fixes: vec![fix.clone()], ..CandidateSolveOutcome::default() };
    apply_reportability_gates(&mut single, centroid, config);
    single.fixes.pop().ok_or_else(|| single.gate_rejections.pop().unwrap_or_default())
}

fn claims_bearing(gate: &Result<CandidateFix, String>, fix: &CandidateFix) -> bool {
    gate.is_ok() || minimappr_core::range_projection::is_unobservable(fix.range_projection_mode.as_deref())
}

struct CallTruthFrame<'a> {
    truth: &'a [f64; 3],
    centroid: &'a [f64; 3],
    recall_gate_m: f64,
}

fn bearing_correct(fix: &CandidateFix, frame: &CallTruthFrame<'_>, config: &ClaimScoringConfig) -> bool {
    if horizontal_distance_m(&fix.position_m, frame.truth) <= frame.recall_gate_m {
        return true;
    }
    let error_rad = wrapped_angle_rad(azimuth_rad(frame.centroid, &fix.position_m) - azimuth_rad(frame.centroid, frame.truth));
    error_rad <= config.bearing_tolerance_deg.to_radians()
}

/// Height claim: `Some(correct)` when the stated vertical half-width is narrow
/// enough to be a claim (a missing or non-positive vertical variance is a
/// height stated without a region, scored as an overclaim).
fn height_claim(fix: &CandidateFix, truth: &[f64; 3], config: &ClaimScoringConfig) -> Option<bool> {
    let Some(covariance) = fix.covariance_m2.as_ref() else { return Some(false) };
    let variance = covariance[2][2];
    if !(variance.is_finite() && variance > 0.0) {
        return Some(false);
    }
    let half_width_m = config.axis_coverage_chi_square_threshold.sqrt() * variance.sqrt();
    if half_width_m > config.height_claim_max_half_width_m {
        return None;
    }
    let error_m = fix.position_m[2] - truth[2];
    Some(error_m * error_m / variance <= config.axis_coverage_chi_square_threshold)
}

pub struct ClaimScoringInputs<'a> {
    pub scene: &'a BakeoffScene,
    pub heard: &'a HeardScore,
    pub scoring: &'a ScoringConfig,
    pub reportability: &'a ReportabilityGateConfig,
    /// The centroid the reportability gate measures range from.
    pub gate_centroid_m: &'a [f64; 3],
}

/// Score one candidate's pre-gate outcomes on all four claim axes.
pub fn score_candidate_claims(inputs: &ClaimScoringInputs<'_>, pre_gate_outcomes: &[CandidateSolveOutcome]) -> Vec<CallClaimScore> {
    let scene = inputs.scene;
    let config = &inputs.scoring.claims;
    let shape = layout_shape(scene, config);
    let centroid = measured_layout_centroid_m(scene);
    let recall_gate = recall_gate_m(scene.aperture_m, inputs.scoring);
    let mut scores = vec![CallClaimScore::default(); scene.calls.len()];
    let mut bearing_taken = vec![false; scene.calls.len()];
    let mut position_taken = vec![false; scene.calls.len()];
    for fix in pre_gate_outcomes.iter().flat_map(|outcome| outcome.fixes.iter()) {
        let Some(call) = attributed_call(scene, fix) else { continue };
        let gate = gated(fix, inputs.gate_centroid_m, inputs.reportability);
        let truth = &scene.calls[call].position_m;
        let frame = CallTruthFrame { truth, centroid: &centroid, recall_gate_m: recall_gate };
        if !bearing_taken[call] && claims_bearing(&gate, fix) {
            bearing_taken[call] = true;
            scores[call].directed = Some(bearing_correct(fix, &frame, config));
        }
        if let (false, Ok(published)) = (position_taken[call], &gate) {
            position_taken[call] = true;
            let axes = axis_normalized_errors(published, truth, &centroid);
            // Same e^T S^-1 e ≤ chi-square₂ test as the primary coverage metric.
            scores[call].bounded_range = Some(horizontal_covariance_covers(published, truth, inputs.scoring));
            scores[call].height = height_claim(published, truth, config);
            scores[call].axis_normalized_errors = axes;
        }
        // Any fix whose cues land on the call is a detection of it, even
        // when no trigger was its own (a second caller inside the first's cooldown).
        scores[call].heard = true;
    }
    for (call, score) in scores.iter_mut().enumerate() {
        score.heard |= inputs.heard.heard_by_call.get(call).copied().unwrap_or(false);
        let within_reach = horizontal_distance_m(&scene.calls[call].position_m, &centroid)
            <= config.range_observable_max_centroid_distance_aperture_multiple * scene.aperture_m;
        score.range_observable = score.heard
            && within_reach
            && shape != LayoutShape::NearCollinear
            && scene.nodes.len() >= config.range_observable_minimum_node_count;
        score.height_observable = score.heard && shape == LayoutShape::Volumetric;
    }
    scores
}
