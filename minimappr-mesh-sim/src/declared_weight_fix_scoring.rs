//! Fix scoring for scenes where a phone moves: the host's layout is aligned
//! to truth weighting each phone by the inverse variance the host declared
//! for it. `ScenarioOutcome::scored_fixes` fits with equal weights, which
//! drags the frame toward a walker's stale position and counts the walker's
//! own motion as bird error even when the host had already discounted it.

use minimappr_core::layout::gps_anchor_fit::weighted_kabsch_2d;

use crate::scenario_outcome::ScenarioOutcome;
use crate::scenarios::call_scenarios::{REPORTED_REGION_FLOOR_M, REPORTED_REGION_SIGMA_MULTIPLIER};

/// One fix scored with the declared-variance alignment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeclaredWeightFixError {
    pub call_index: u32,
    pub horizontal_error_m: f64,
    /// The region the fix claims: σ multiple plus floor, as elsewhere.
    pub allowed_m: f64,
}

pub fn declared_weight_fix_errors(outcome: &ScenarioOutcome) -> Vec<DeclaredWeightFixError> {
    let mut errors = Vec::new();
    for trace in &outcome.traces {
        let Some(fix) = &trace.fix else { continue };
        let call = &outcome.world.calls[trace.true_call_index as usize];
        let estimated: Vec<[f64; 2]> = trace.estimated_node_positions_m.iter().map(|p| [p[0], p[1]]).collect();
        let truth: Vec<[f64; 2]> = trace
            .node_ids
            .iter()
            .map(|node| {
                let p = outcome.world.position(node.0 as usize, call.time_s);
                [p[0], p[1]]
            })
            .collect();
        let weights: Vec<f64> = trace.estimated_node_std_m.iter().map(|std_m| 1.0 / (std_m * std_m)).collect();
        let aligned = weighted_kabsch_2d(&estimated, &truth, &weights, false).apply([fix.position_m[0], fix.position_m[1]]);
        errors.push(DeclaredWeightFixError {
            call_index: trace.true_call_index,
            horizontal_error_m: (aligned[0] - call.position_m[0]).hypot(aligned[1] - call.position_m[1]),
            allowed_m: REPORTED_REGION_SIGMA_MULTIPLIER * fix.horizontal_major_sigma_m + REPORTED_REGION_FLOOR_M,
        });
    }
    errors
}

/// Each fix whose declared-variance error exceeds its reported region, as
/// "call i: error / allowed".
pub fn confident_wrong_fixes(outcome: &ScenarioOutcome) -> Vec<String> {
    declared_weight_fix_errors(outcome)
        .into_iter()
        .filter(|error| error.horizontal_error_m > error.allowed_m)
        .map(|error| format!("call {}: {:.2} m > {:.2} m", error.call_index, error.horizontal_error_m, error.allowed_m))
        .collect()
}
