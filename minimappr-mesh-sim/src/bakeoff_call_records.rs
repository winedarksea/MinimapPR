//! What the deployed production path said about each call, for paired
//! comparisons between two runs: truth, position, range mode, stated region
//! and whether the network curvature guard changed anything.
//!
//! The guard turns a position into a bearing, which the reportability gate
//! then drops. A table of published fixes alone would show a hole and not say
//! why, so a call without a published fix records its first solve instead.

use std::fmt::Write as _;

use crate::bakeoff_candidate_fix::{BakeoffCandidate, CandidateFix, CandidateSolveOutcome};
use crate::bakeoff_claim_config::measured_layout_centroid_m;
use crate::bakeoff_claim_scoring::horizontal_bearing_error_rad;
use crate::bakeoff_scenes::BakeoffScene;
use crate::bakeoff_scoring::{attributed_call, SceneScore};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallOutcome {
    /// Published with a range.
    Position,
    /// Solved, but the range is unobservable: E8 publishes no position.
    Bearing,
    /// Solved, but beyond the range envelope or not finite.
    OutOfRange,
    /// No solve produced a fix for this call.
    Nothing,
}

impl CallOutcome {
    pub fn label(self) -> &'static str {
        match self {
            Self::Position => "position",
            Self::Bearing => "bearing",
            Self::OutOfRange => "out_of_range",
            Self::Nothing => "nothing",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecordedFix {
    pub position_m: [f64; 3],
    pub range_projection_mode: Option<String>,
    /// Azimuth error seen from the measured layout centroid.
    pub bearing_error_deg: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ProductionCallRecord {
    pub truth_m: [f64; 3],
    pub outcome: CallOutcome,
    /// The published primary fix, else the call's first solve.
    pub recorded_fix: Option<RecordedFix>,
    pub solve_count: usize,
    /// Solves of this call whose range mode or position the network curvature
    /// guard changed; `None` when the guard is off.
    pub guard_changed_solve_count: Option<usize>,
}

/// One trigger's deployed solve, before and after the reportability gates.
pub struct DeployedSolve<'a> {
    pub before_gates: &'a CandidateSolveOutcome,
    pub after_gates: &'a CandidateSolveOutcome,
    /// The same solve with the guard off; `None` when the run has it off.
    pub without_network_guard: Option<&'a CandidateSolveOutcome>,
}

fn guard_changed(solve: &DeployedSolve<'_>) -> Option<bool> {
    let place = |outcome: &CandidateSolveOutcome| -> Vec<([f64; 3], Option<String>)> {
        outcome.fixes.iter().map(|fix| (fix.position_m, fix.range_projection_mode.clone())).collect()
    };
    solve.without_network_guard.map(|unguarded| place(unguarded) != place(solve.before_gates))
}

/// `guard_is_on` is the run's setting: a scene without any solve cannot show it.
pub fn production_call_records(scene: &BakeoffScene, solves: &[DeployedSolve<'_>], guard_is_on: bool) -> Vec<ProductionCallRecord> {
    let centroid_m = measured_layout_centroid_m(scene);
    (0..scene.calls.len())
        .map(|call| {
            let truth_m = scene.calls[call].position_m;
            let of_call = |fix: &&CandidateFix| attributed_call(scene, fix) == Some(call);
            let published = solves.iter().flat_map(|solve| &solve.after_gates.fixes).find(of_call);
            let first_solved = solves.iter().flat_map(|solve| &solve.before_gates.fixes).find(of_call);
            let call_solves: Vec<&DeployedSolve<'_>> =
                solves.iter().filter(|solve| solve.before_gates.fixes.iter().any(|fix| of_call(&fix))).collect();
            let outcome = match (published, first_solved) {
                (Some(_), _) => CallOutcome::Position,
                (None, Some(fix)) if minimappr_core::range_projection::is_unobservable(fix.range_projection_mode.as_deref()) => CallOutcome::Bearing,
                (None, Some(_)) => CallOutcome::OutOfRange,
                (None, None) => CallOutcome::Nothing,
            };
            ProductionCallRecord {
                truth_m,
                outcome,
                recorded_fix: published.or(first_solved).map(|fix| RecordedFix {
                    position_m: fix.position_m,
                    range_projection_mode: fix.range_projection_mode.clone(),
                    bearing_error_deg: horizontal_bearing_error_rad(&centroid_m, &fix.position_m, &truth_m).to_degrees(),
                }),
                solve_count: call_solves.len(),
                guard_changed_solve_count: guard_is_on.then(|| call_solves.iter().filter(|solve| guard_changed(solve) == Some(true)).count()),
            }
        })
        .collect()
}

/// New columns go at the end: `tests/pair_weight_report.py` and saved tables read by name.
const CALLS_TABLE_HEADER: &str = "seed\tcall\tevent\tclocks\tnodes\taperture_m\thand_measured\thorizontal_error_m\tlocalized\tcovered\tregion_radius_m\
\ttruth_x_m\ttruth_y_m\ttruth_z_m\toutcome\tposition_x_m\tposition_y_m\tposition_z_m\trange_mode\tbearing_error_deg\tsolves\tguard_changed_solves\n";

fn record_cells(record: &ProductionCallRecord) -> String {
    let [truth_x, truth_y, truth_z] = record.truth_m;
    let fix = record.recorded_fix.as_ref().map_or("\t\t\t\t".to_string(), |fix| {
        let [x, y, z] = fix.position_m;
        format!("{x}\t{y}\t{z}\t{}\t{}", fix.range_projection_mode.as_deref().unwrap_or(""), fix.bearing_error_deg)
    });
    let guard = record.guard_changed_solve_count.map_or(String::new(), |count| count.to_string());
    format!("{truth_x}\t{truth_y}\t{truth_z}\t{}\t{fix}\t{}\t{guard}", record.outcome.label(), record.solve_count)
}

/// One row per call of the deployed production path.
pub fn production_calls_tsv(scores: &[SceneScore]) -> String {
    let mut table = String::from(CALLS_TABLE_HEADER);
    for score in scores {
        let class = &score.class;
        let production = &score.by_candidate[&BakeoffCandidate::ProductionGccPhatLsq];
        for (call, (primary, record)) in production.primary_by_call.iter().zip(&production.call_records).enumerate() {
            let fix = primary.map_or("\t\t\t".to_string(), |fix| {
                format!("{}\t{}\t{}\t{}", fix.horizontal_error_m, fix.localized, fix.covariance_covers_truth, fix.region_radius_m.unwrap_or(f64::NAN))
            });
            let _ = writeln!(
                table,
                "{}\t{call}\t{:?}\t{:?}\t{}\t{}\t{}\t{fix}\t{}",
                class.seed,
                class.event_kind,
                class.clock_regime,
                class.node_count,
                class.aperture_m,
                class.has_hand_measured_node,
                record_cells(record)
            );
        }
    }
    table
}

/// How often the guard acted on the held-out calls; empty when it is off.
pub fn network_guard_effect_markdown(scores: &[SceneScore]) -> String {
    let changes: Vec<(usize, usize)> = scores
        .iter()
        .filter_map(|score| score.by_candidate.get(&BakeoffCandidate::ProductionGccPhatLsq))
        .flat_map(|production| &production.call_records)
        .filter_map(|record| Some((record.guard_changed_solve_count?, record.solve_count)))
        .collect();
    if changes.is_empty() {
        return String::new();
    }
    let changed_solves: usize = changes.iter().map(|(changed, _)| changed).sum();
    let solves: usize = changes.iter().map(|(_, solves)| solves).sum();
    let changed_calls = changes.iter().filter(|(changed, _)| *changed > 0).count();
    let mut text = format!(
        "### Network curvature guard\n\nOn. It changed {changed_solves} of {solves} deployed solves, in {changed_calls} of {} calls.\n",
        changes.len()
    );
    if changed_solves == 0 {
        text.push_str("\n**The guard never acted, so this run says nothing about it.**\n");
    }
    text.push('\n');
    text
}
