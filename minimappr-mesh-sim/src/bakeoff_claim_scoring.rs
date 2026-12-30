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
//! - the bearing claim is the first attributed fix that passes every gate
//!   except range observability (out-of-range and non-finite fixes are
//!   demoted to omni and claim no direction).
//! - per-axis errors are recorded for every published primary fix; an axis
//!   without a stated variance counts as not covering.
//!
//! None of this feeds the primary metrics or the adoption rule.

use crate::bakeoff_candidate_fix::{apply_reportability_gates, reportability_gate_rejection, CandidateFix, CandidateSolveOutcome, ReportabilityGateConfig};
use crate::bakeoff_claim_config::{layout_shape, measured_layout_centroid_m, two_sided_normal_quantile, ClaimScoringConfig, LayoutShape};
use crate::bakeoff_config::ScoringConfig;
use crate::bakeoff_scenes::{horizontal_distance_m, BakeoffScene};
use crate::bakeoff_scoring::{attributed_call_with_gap, horizontal_covariance_covers, nearest_call_for_cue, recall_gate_m};
use crate::bakeoff_windows::BakeoffTrigger;

/// Scene-level heard axis: the triggers every candidate solves from.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HeardScore {
    pub heard_by_call: Vec<bool>,
    pub trigger_count: usize,
    /// Triggers further than the tolerance from every call: detections of nothing.
    pub spurious_trigger_count: usize,
}

/// One axis of the published fix's stated covariance against truth.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum AxisError {
    /// |error along axis| / stated std along it.
    Normalized(f64),
    /// No covariance, or a non-positive / non-finite variance on this axis:
    /// a position stated without a region there, so it does not cover.
    NoStatedVariance,
    /// The axis is undefined (radial / tangential for a source at the
    /// centroid); left out of that axis's denominator.
    #[default]
    Undefined,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AxisNormalizedErrors {
    pub radial: AxisError,
    pub tangential: AxisError,
    pub vertical: AxisError,
}

/// One call's claims by one candidate. `Some(correct)` when claimed.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CallClaimScore {
    /// A trigger or one of this candidate's fixes landed on the call within tolerance.
    pub heard: bool,
    pub directed: Option<bool>,
    pub range_observable: bool,
    pub bounded_range: Option<bool>,
    pub height_observable: bool,
    pub height: Option<bool>,
    /// Set for every published primary fix (the bounded-range claim).
    pub axis_normalized_errors: Option<AxisNormalizedErrors>,
}

/// One candidate's claims in one scene.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CandidateClaimScore {
    pub by_call: Vec<CallClaimScore>,
    pub fix_count: usize,
    /// Fixes whose cues lie within the heard tolerance of no call (heard overclaims).
    pub spurious_fix_count: usize,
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

/// Angle between the horizontal directions `origin` → `position` and `origin` → `truth`.
pub fn horizontal_bearing_error_rad(origin: &[f64; 3], position: &[f64; 3], truth: &[f64; 3]) -> f64 {
    wrapped_angle_rad(azimuth_rad(origin, position) - azimuth_rad(origin, truth))
}

fn quadratic_form(covariance: &[[f64; 3]; 3], axis: &[f64; 3]) -> f64 {
    (0..3).map(|row| (0..3).map(|column| axis[row] * 0.5 * (covariance[row][column] + covariance[column][row]) * axis[column]).sum::<f64>()).sum()
}

fn normalized_error_along(error: &[f64; 3], covariance: &[[f64; 3]; 3], axis: &[f64; 3]) -> AxisError {
    let variance = quadratic_form(covariance, axis);
    let along: f64 = (0..3).map(|index| error[index] * axis[index]).sum();
    if variance.is_finite() && variance > 0.0 {
        AxisError::Normalized(along.abs() / variance.sqrt())
    } else {
        AxisError::NoStatedVariance
    }
}

/// Radial = horizontal direction centroid → truth; tangential ⟂ it; vertical
/// = z. Radial and tangential are undefined when the truth is within
/// `radial_axis_minimum_centroid_distance_m` of the centroid horizontally.
pub fn axis_normalized_errors(fix: &CandidateFix, truth: &[f64; 3], centroid: &[f64; 3], radial_axis_minimum_centroid_distance_m: f64) -> AxisNormalizedErrors {
    let Some(covariance) = fix.covariance_m2.as_ref() else {
        let horizontal = if horizontal_distance_m(truth, centroid) > radial_axis_minimum_centroid_distance_m { AxisError::NoStatedVariance } else { AxisError::Undefined };
        return AxisNormalizedErrors { radial: horizontal, tangential: horizontal, vertical: AxisError::NoStatedVariance };
    };
    let error: [f64; 3] = std::array::from_fn(|axis| fix.position_m[axis] - truth[axis]);
    let horizontal_range_m = horizontal_distance_m(truth, centroid);
    let (radial, tangential) = if horizontal_range_m > radial_axis_minimum_centroid_distance_m {
        let radial_axis = [(truth[0] - centroid[0]) / horizontal_range_m, (truth[1] - centroid[1]) / horizontal_range_m, 0.0];
        let tangential_axis = [-radial_axis[1], radial_axis[0], 0.0];
        (normalized_error_along(&error, covariance, &radial_axis), normalized_error_along(&error, covariance, &tangential_axis))
    } else {
        (AxisError::Undefined, AxisError::Undefined)
    };
    AxisNormalizedErrors { radial, tangential, vertical: normalized_error_along(&error, covariance, &[0.0, 0.0, 1.0]) }
}

/// The fix after the reportability gate (clamped covariance), or the rejection reason.
fn gated(fix: &CandidateFix, centroid: &[f64; 3], config: &ReportabilityGateConfig) -> Result<CandidateFix, String> {
    let mut single = CandidateSolveOutcome { fixes: vec![fix.clone()], ..CandidateSolveOutcome::default() };
    apply_reportability_gates(&mut single, centroid, config);
    single.fixes.pop().ok_or_else(|| single.gate_rejections.pop().unwrap_or_default())
}

/// A fix claims a bearing when every gate except range observability passes:
/// published, or a finite in-range bearing ray. Out-of-range and non-finite
/// fixes are demoted to omni whatever their range mode.
fn claims_bearing(fix: &CandidateFix, centroid: &[f64; 3], config: &ReportabilityGateConfig) -> bool {
    let without_range_mode = CandidateFix { range_projection_mode: None, ..fix.clone() };
    reportability_gate_rejection(&without_range_mode, centroid, config).is_none()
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
    horizontal_bearing_error_rad(frame.centroid, &fix.position_m, frame.truth) <= config.bearing_tolerance_deg.to_radians()
}

/// Height claim: `Some(correct)` when the stated vertical half-width is narrow
/// enough to be a claim (a missing or non-positive vertical variance is a
/// height stated without a region, scored as an overclaim).
fn height_claim(fix: &CandidateFix, truth: &[f64; 3], scoring: &ScoringConfig) -> Option<bool> {
    let config = &scoring.claims;
    let normal_quantile = two_sided_normal_quantile(scoring.coverage_confidence_level);
    let Some(covariance) = fix.covariance_m2.as_ref() else { return Some(false) };
    let variance = covariance[2][2];
    if !(variance.is_finite() && variance > 0.0) {
        return Some(false);
    }
    let half_width_m = normal_quantile * variance.sqrt();
    if half_width_m > config.height_claim_max_half_width_m {
        return None;
    }
    let error_m = fix.position_m[2] - truth[2];
    Some(error_m.abs() / variance.sqrt() <= normal_quantile)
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
pub fn score_candidate_claims(inputs: &ClaimScoringInputs<'_>, pre_gate_outcomes: &[CandidateSolveOutcome]) -> CandidateClaimScore {
    let scene = inputs.scene;
    let config = &inputs.scoring.claims;
    let shape = layout_shape(scene, config);
    let centroid = measured_layout_centroid_m(scene);
    let recall_gate = recall_gate_m(scene.aperture_m, inputs.scoring);
    let radial_guard_m = config.radial_axis_minimum_centroid_distance_aperture_fraction * scene.aperture_m;
    let mut score = CandidateClaimScore { by_call: vec![CallClaimScore::default(); scene.calls.len()], ..CandidateClaimScore::default() };
    let mut bearing_taken = vec![false; scene.calls.len()];
    let mut position_taken = vec![false; scene.calls.len()];
    for fix in pre_gate_outcomes.iter().flat_map(|outcome| outcome.fixes.iter()) {
        score.fix_count += 1;
        // Attribution (nearest call, no tolerance) matches the primary metrics;
        // only "heard" applies the tolerance.
        let Some((call, gap_s)) = attributed_call_with_gap(scene, fix) else {
            score.spurious_fix_count += 1;
            continue;
        };
        if gap_s <= config.heard_attribution_tolerance_s {
            score.by_call[call].heard = true;
        } else {
            score.spurious_fix_count += 1;
        }
        let truth = &scene.calls[call].position_m;
        let frame = CallTruthFrame { truth, centroid: &centroid, recall_gate_m: recall_gate };
        if !bearing_taken[call] && claims_bearing(fix, inputs.gate_centroid_m, inputs.reportability) {
            bearing_taken[call] = true;
            score.by_call[call].directed = Some(bearing_correct(fix, &frame, config));
        }
        if let (false, Ok(published)) = (position_taken[call], gated(fix, inputs.gate_centroid_m, inputs.reportability)) {
            position_taken[call] = true;
            let call_score = &mut score.by_call[call];
            // Same e^T S^-1 e ≤ chi-square₂ test as the primary coverage metric.
            call_score.bounded_range = Some(horizontal_covariance_covers(&published, truth, inputs.scoring));
            call_score.height = height_claim(&published, truth, inputs.scoring);
            call_score.axis_normalized_errors = Some(axis_normalized_errors(&published, truth, &centroid, radial_guard_m));
        }
    }
    for (call, call_score) in score.by_call.iter_mut().enumerate() {
        call_score.heard |= inputs.heard.heard_by_call.get(call).copied().unwrap_or(false);
        let within_reach = horizontal_distance_m(&scene.calls[call].position_m, &centroid)
            <= config.range_observable_max_centroid_distance_aperture_multiple * scene.aperture_m;
        call_score.range_observable = call_score.heard
            && within_reach
            && shape != LayoutShape::NearCollinear
            && scene.nodes.len() >= config.range_observable_minimum_node_count;
        call_score.height_observable = call_score.heard && shape == LayoutShape::Volumetric;
    }
    score
}
