//! Aggregates and markdown for E8's claim axes and per-axis coverage.
//!
//! Per axis: `eligible` calls the axis could be claimed for, `claims` made,
//! `correct` claims, `missed` eligible calls with no claim, `overclaims`
//! (claims that are wrong). Miss rate = missed / eligible; overclaim rate =
//! overclaims / claims. Heard is reported twice: from the scene's triggers
//! alone (candidate-independent), and per candidate (a trigger or one of its
//! fixes within the tolerance of the call; overclaims are its fixes near no call).

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::bakeoff_candidate_fix::BakeoffCandidate;
use crate::bakeoff_claim_config::two_sided_normal_quantile;
use crate::bakeoff_claim_scoring::{AxisError, AxisNormalizedErrors};
use crate::bakeoff_scoring::SceneScore;
use crate::bakeoff_summary::quantile;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AxisClaimSummary {
    pub eligible: usize,
    pub claims: usize,
    pub correct: usize,
    pub missed: usize,
    pub overclaims: usize,
}

impl AxisClaimSummary {
    pub fn miss_rate(&self) -> Option<f64> {
        (self.eligible > 0).then(|| self.missed as f64 / self.eligible as f64)
    }

    pub fn overclaim_rate(&self) -> Option<f64> {
        (self.claims > 0).then(|| self.overclaims as f64 / self.claims as f64)
    }

    fn add(&mut self, eligible: bool, claim: Option<bool>) {
        self.eligible += usize::from(eligible);
        self.claims += usize::from(claim.is_some());
        self.correct += usize::from(claim == Some(true));
        self.overclaims += usize::from(claim == Some(false));
        self.missed += usize::from(eligible && claim.is_none());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ClaimSummary {
    pub call_count: usize,
    /// Scene triggers alone (the same for every candidate): claims are
    /// triggers, overclaims triggers near no call.
    pub heard_by_triggers: AxisClaimSummary,
    /// A trigger or one of the candidate's fixes landed on the call: claims
    /// are the candidate's fixes, overclaims fixes near no call.
    pub heard: AxisClaimSummary,
    pub directed: AxisClaimSummary,
    pub bounded_range: AxisClaimSummary,
    pub height: AxisClaimSummary,
}

/// One axis of the published fixes' stated covariance against truth.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AxisCoverage {
    pub fix_count: usize,
    pub coverage: Option<f64>,
    /// Std scale that would make this axis cover at the stated level:
    /// the stated-level quantile of |e|/σ over the normal quantile.
    pub std_scale_needed: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct PerAxisCoverage {
    pub radial: AxisCoverage,
    pub tangential: AxisCoverage,
    pub vertical: AxisCoverage,
}

pub fn summarize_claims(scenes: &[&SceneScore], candidate: BakeoffCandidate) -> ClaimSummary {
    let mut summary = ClaimSummary { call_count: scenes.iter().map(|scene| scene.call_count).sum(), ..ClaimSummary::default() };
    for scene in scenes {
        let triggers = &mut summary.heard_by_triggers;
        triggers.eligible += scene.call_count;
        triggers.claims += scene.heard.trigger_count;
        triggers.overclaims += scene.heard.spurious_trigger_count;
        let trigger_heard_calls = scene.heard.heard_by_call.iter().filter(|heard| **heard).count();
        triggers.correct += trigger_heard_calls;
        triggers.missed += scene.call_count - trigger_heard_calls;
        let claims = scene.by_candidate.get(&candidate).map(|score| &score.claims);
        summary.heard.eligible += scene.call_count;
        summary.heard.claims += claims.map_or(0, |claims| claims.fix_count);
        summary.heard.overclaims += claims.map_or(0, |claims| claims.spurious_fix_count);
        for call in 0..scene.call_count {
            let claim = claims.and_then(|claims| claims.by_call.get(call)).copied().unwrap_or_default();
            let heard = claim.heard || scene.heard.heard_by_call.get(call).copied().unwrap_or(false);
            summary.heard.correct += usize::from(heard);
            summary.heard.missed += usize::from(!heard);
            summary.directed.add(heard, claim.directed);
            summary.bounded_range.add(claim.range_observable, claim.bounded_range);
            summary.height.add(claim.height_observable, claim.height);
        }
    }
    summary
}

/// Defined axes only; an axis with no stated variance does not cover and
/// counts as an unbounded |e|/σ in the quantile.
fn axis_coverage(errors: &[AxisError], confidence_level: f64) -> AxisCoverage {
    let normal_quantile = two_sided_normal_quantile(confidence_level);
    let values: Vec<f64> = errors
        .iter()
        .filter_map(|error| match error {
            AxisError::Normalized(value) => Some(*value),
            AxisError::NoStatedVariance => Some(f64::INFINITY),
            AxisError::Undefined => None,
        })
        .collect();
    AxisCoverage {
        fix_count: values.len(),
        coverage: (!values.is_empty()).then(|| values.iter().filter(|value| **value <= normal_quantile).count() as f64 / values.len() as f64),
        std_scale_needed: quantile(&values, confidence_level).map(|value| value / normal_quantile),
    }
}

pub fn summarize_axis_coverage(scenes: &[&SceneScore], candidate: BakeoffCandidate, confidence_level: f64) -> PerAxisCoverage {
    let axes: Vec<AxisNormalizedErrors> = scenes
        .iter()
        .filter_map(|scene| scene.by_candidate.get(&candidate))
        .flat_map(|score| score.claims.by_call.iter())
        .filter_map(|claim| claim.axis_normalized_errors)
        .collect();
    let collect = |pick: fn(&AxisNormalizedErrors) -> AxisError| axes.iter().map(pick).collect::<Vec<AxisError>>();
    PerAxisCoverage {
        radial: axis_coverage(&collect(|axes| axes.radial), confidence_level),
        tangential: axis_coverage(&collect(|axes| axes.tangential), confidence_level),
        vertical: axis_coverage(&collect(|axes| axes.vertical), confidence_level),
    }
}

fn rate(value: Option<f64>) -> String {
    value.map_or_else(|| "–".to_string(), |value| format!("{value:.3}"))
}

fn axis_cells(axis: &AxisClaimSummary) -> String {
    format!("{} | {} | {} | {}", axis.eligible, axis.claims, rate(axis.miss_rate()), rate(axis.overclaim_rate()))
}

const CLAIM_TABLE_HEADER: &str = "| slice | candidate | calls | trigger heard miss | trigger overclaim | heard miss | fix heard overclaim | directed eligible | directed claims | directed miss | directed overclaim | range observable | range claims | range miss | range overclaim | height observable | height claims | height miss | height overclaim |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";

const AXIS_TABLE_HEADER: &str = "| slice | candidate | radial n | radial coverage | tangential n | tangential coverage | vertical n | vertical coverage | radial std scale needed | tangential std scale needed | vertical std scale needed |\n|---|---|---|---|---|---|---|---|---|---|---|\n";

fn claim_row(label: &str, candidate: BakeoffCandidate, summary: &ClaimSummary) -> String {
    format!(
        "| {label} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
        candidate.label(),
        summary.call_count,
        rate(summary.heard_by_triggers.miss_rate()),
        rate(summary.heard_by_triggers.overclaim_rate()),
        rate(summary.heard.miss_rate()),
        rate(summary.heard.overclaim_rate()),
        axis_cells(&summary.directed),
        axis_cells(&summary.bounded_range),
        axis_cells(&summary.height),
    )
}

fn axis_row(label: &str, candidate: BakeoffCandidate, coverage: &PerAxisCoverage) -> String {
    let scale = |axis: &AxisCoverage| axis.std_scale_needed.map_or_else(|| "–".to_string(), |value| format!("{value:.2}"));
    format!(
        "| {label} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
        candidate.label(),
        coverage.radial.fix_count,
        rate(coverage.radial.coverage),
        coverage.tangential.fix_count,
        rate(coverage.tangential.coverage),
        coverage.vertical.fix_count,
        rate(coverage.vertical.coverage),
        scale(&coverage.radial),
        scale(&coverage.tangential),
        scale(&coverage.vertical),
    )
}

/// Scenes grouped under "all" first, then each slice key in order.
fn sliced<'a>(scores: &'a [SceneScore], slice_keys: &dyn Fn(&SceneScore) -> Vec<String>) -> Vec<(String, Vec<&'a SceneScore>)> {
    let mut slices: BTreeMap<String, Vec<&SceneScore>> = BTreeMap::new();
    for score in scores {
        for key in slice_keys(score) {
            slices.entry(key).or_default().push(score);
        }
    }
    let mut ordered = vec![("all".to_string(), scores.iter().collect())];
    ordered.extend(slices);
    ordered
}

pub fn claim_axes_markdown(scores: &[SceneScore], slice_keys: &dyn Fn(&SceneScore) -> Vec<String>) -> String {
    let mut text = String::from(CLAIM_TABLE_HEADER);
    for (key, members) in sliced(scores, slice_keys) {
        for candidate in BakeoffCandidate::ALL {
            text.push_str(&claim_row(&format!("{key} ({} seeds)", members.len()), candidate, &summarize_claims(&members, candidate)));
        }
    }
    text
}

pub fn axis_coverage_markdown(scores: &[SceneScore], slice_keys: &dyn Fn(&SceneScore) -> Vec<String>, confidence_level: f64) -> String {
    let mut text = String::from(AXIS_TABLE_HEADER);
    for (key, members) in sliced(scores, slice_keys) {
        for candidate in BakeoffCandidate::ALL {
            let coverage = summarize_axis_coverage(&members, candidate, confidence_level);
            let _ = write!(text, "{}", axis_row(&format!("{key} ({} seeds)", members.len()), candidate, &coverage));
        }
    }
    text
}
