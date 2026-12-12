//! Aggregates and markdown for E8's claim axes and per-axis coverage.
//!
//! Per axis: `eligible` calls the axis could be claimed for, `claims` made,
//! `correct` claims, `missed` eligible calls with no claim, `overclaims`
//! (claims that are wrong). Miss rate = missed / eligible; overclaim rate =
//! overclaims / claims. For heard, a call is heard by a candidate when a
//! trigger or one of the candidate's fixes lands on it; heard claims are the
//! scene's triggers and overclaims are triggers near no call.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::bakeoff_candidate_fix::BakeoffCandidate;
use crate::bakeoff_claim_config::ClaimScoringConfig;
use crate::bakeoff_claim_scoring::{AxisNormalizedErrors, CallClaimScore};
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

fn candidate_claims<'a>(scenes: &'a [&SceneScore], candidate: BakeoffCandidate) -> impl Iterator<Item = &'a CallClaimScore> + 'a {
    scenes.iter().filter_map(move |scene| scene.by_candidate.get(&candidate)).flat_map(|score| score.claims_by_call.iter())
}

pub fn summarize_claims(scenes: &[&SceneScore], candidate: BakeoffCandidate) -> ClaimSummary {
    let mut summary = ClaimSummary { call_count: scenes.iter().map(|scene| scene.call_count).sum(), ..ClaimSummary::default() };
    for scene in scenes {
        summary.heard.eligible += scene.call_count;
        summary.heard.claims += scene.heard.trigger_count;
        summary.heard.overclaims += scene.heard.spurious_trigger_count;
    }
    for claim in candidate_claims(scenes, candidate) {
        summary.heard.correct += usize::from(claim.heard);
        summary.heard.missed += usize::from(!claim.heard);
        summary.directed.add(claim.heard, claim.directed);
        summary.bounded_range.add(claim.range_observable, claim.bounded_range);
        summary.height.add(claim.height_observable, claim.height);
    }
    summary
}

fn axis_coverage(values: &[f64], config: &ClaimScoringConfig, confidence_level: f64) -> AxisCoverage {
    let normal_quantile = config.axis_coverage_chi_square_threshold.sqrt();
    AxisCoverage {
        fix_count: values.len(),
        coverage: (!values.is_empty()).then(|| values.iter().filter(|value| **value <= normal_quantile).count() as f64 / values.len() as f64),
        std_scale_needed: quantile(values, confidence_level).map(|value| value / normal_quantile),
    }
}

pub fn summarize_axis_coverage(scenes: &[&SceneScore], candidate: BakeoffCandidate, config: &ClaimScoringConfig, confidence_level: f64) -> PerAxisCoverage {
    let axes: Vec<AxisNormalizedErrors> = candidate_claims(scenes, candidate).filter_map(|claim| claim.axis_normalized_errors).collect();
    let collect = |pick: fn(&AxisNormalizedErrors) -> Option<f64>| axes.iter().filter_map(pick).collect::<Vec<f64>>();
    PerAxisCoverage {
        radial: axis_coverage(&collect(|axes| axes.radial), config, confidence_level),
        tangential: axis_coverage(&collect(|axes| axes.tangential), config, confidence_level),
        vertical: axis_coverage(&collect(|axes| axes.vertical), config, confidence_level),
    }
}

fn rate(value: Option<f64>) -> String {
    value.map_or_else(|| "–".to_string(), |value| format!("{value:.3}"))
}

fn axis_cells(axis: &AxisClaimSummary) -> String {
    format!("{} | {} | {} | {}", axis.eligible, axis.claims, rate(axis.miss_rate()), rate(axis.overclaim_rate()))
}

const CLAIM_TABLE_HEADER: &str = "| slice | candidate | calls | heard miss | heard overclaim | directed eligible | directed claims | directed miss | directed overclaim | range observable | range claims | range miss | range overclaim | height observable | height claims | height miss | height overclaim |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n";

const AXIS_TABLE_HEADER: &str = "| slice | candidate | fixes | radial coverage | tangential coverage | vertical coverage | radial std scale needed | tangential std scale needed | vertical std scale needed |\n|---|---|---|---|---|---|---|---|---|\n";

fn claim_row(label: &str, candidate: BakeoffCandidate, summary: &ClaimSummary) -> String {
    format!(
        "| {label} | {} | {} | {} | {} | {} | {} | {} |\n",
        candidate.label(),
        summary.call_count,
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
        "| {label} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
        candidate.label(),
        coverage.radial.fix_count.max(coverage.vertical.fix_count),
        rate(coverage.radial.coverage),
        rate(coverage.tangential.coverage),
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

pub fn axis_coverage_markdown(
    scores: &[SceneScore],
    slice_keys: &dyn Fn(&SceneScore) -> Vec<String>,
    config: &ClaimScoringConfig,
    confidence_level: f64,
) -> String {
    let mut text = String::from(AXIS_TABLE_HEADER);
    for (key, members) in sliced(scores, slice_keys) {
        for candidate in BakeoffCandidate::ALL {
            let coverage = summarize_axis_coverage(&members, candidate, config, confidence_level);
            let _ = write!(text, "{}", axis_row(&format!("{key} ({} seeds)", members.len()), candidate, &coverage));
        }
    }
    text
}
