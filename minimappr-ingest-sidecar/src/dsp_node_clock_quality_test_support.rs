//! Test-only access to the node clock tracker's step penalty.

use super::{NodeClockQualityTracker, NodeClockState, StepPenalty};

impl NodeClockQualityTracker {
    /// Sets (or, with `None`, clears) a node's step penalty directly: worker
    /// tests of when a parked solve reads clock evidence.
    pub(crate) fn set_step_penalty_for_test(&mut self, node_id: &str, uncertainty_seconds: Option<f64>) {
        let policy = &self.policy;
        let state = self
            .nodes
            .entry(node_id.to_string())
            .or_insert_with(|| NodeClockState::new(policy));
        state.step_penalty = uncertainty_seconds.map(|uncertainty_seconds| StepPenalty {
            uncertainty_seconds,
            residual_settled_since_sample_index: None,
        });
    }

    /// The node's held step penalty (s), whatever its segment's placement.
    pub(crate) fn step_penalty_seconds_for_test(&self, node_id: &str) -> Option<f64> {
        self.nodes
            .get(node_id)?
            .step_penalty
            .map(|penalty| penalty.uncertainty_seconds)
    }
}

#[path = "dsp_node_clock_trust_parity_tests.rs"]
mod dsp_node_clock_trust_parity_tests;
