//! Consumed-onset memory (plan package 1A): onsets already localized in one
//! analysis window are remembered for `onset_dedupe_ttl_seconds`, so the next
//! overlapping window on the same buffer does not report the same bird again.
//!
//! A sans-IO, per-buffer memory of consumed onset times (absolute packet ns,
//! per template node) with TTL expiry. The sidecar uses one per buffer,
//! serially (`dsp_onset_cluster_window.rs`). Faithful mirror of the Python
//! reference `OnsetSrpLocalizationStage._consumed_samples` / `_remember`
//! (`minimappr/core/onset_srp_localization_stage.py`), including its quirks:
//! - sample offsets use Python `round` (ties to even) and `int` (truncation);
//! - eviction pops only from the front of each node's list while the front
//!   is older than `now - ttl`, so a late-remembered older onset can outlive
//!   its TTL behind a newer one (Python keeps arrival order, not time order);
//! - a node whose list empties is dropped.
//!
//! Exactness: offsets are computed as `exact integer numerator as f64 / 1e9`,
//! which equals Python's correctly rounded int/int division while
//! `|t - span_start| * sample_rate_hz < 2^53` (~190 s at 48 kHz, far above
//! any TTL). Parity fixture: `tests/fixtures/consumed_onset_memory_cases.json`.

use std::collections::{BTreeMap, VecDeque};

const NANOSECONDS_PER_SECOND: i128 = 1_000_000_000;
const NANOSECONDS_PER_SECOND_F64: f64 = 1_000_000_000.0;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ConsumedOnsetMemory {
    /// Template node id -> consumed onset times (ns), in arrival order.
    consumed_onset_time_ns_by_node: BTreeMap<String, VecDeque<i128>>,
}

impl ConsumedOnsetMemory {
    pub fn new() -> Self {
        Self::default()
    }

    /// The remembered onsets as sample offsets from `span_start_ns`, the form
    /// `OnsetClusteringInput::consumed_onset_samples_by_node` takes. Offsets
    /// before the span are negative: they still suppress an onset within the
    /// separation tolerance of the span start.
    pub fn consumed_samples_relative_to(
        &self,
        span_start_ns: i128,
        sample_rate_hz: u32,
    ) -> BTreeMap<String, Vec<i64>> {
        let sample_rate = i128::from(sample_rate_hz);
        self.consumed_onset_time_ns_by_node
            .iter()
            .map(|(node_id, onset_times_ns)| {
                let samples = onset_times_ns
                    .iter()
                    .map(|onset_time_ns| {
                        let numerator = (onset_time_ns - span_start_ns) * sample_rate;
                        (numerator as f64 / NANOSECONDS_PER_SECOND_F64).round_ties_even() as i64
                    })
                    .collect();
                (node_id.clone(), samples)
            })
            .collect()
    }

    /// Record the onsets one window consumed (`OnsetClusteringResult::
    /// consumed_onset_samples_by_node`, samples from `span_start_ns`), then
    /// expire everything older than `now_ns - dedupe_ttl_seconds`. `now_ns`
    /// is the window's trigger event time (packet clock, as in Python).
    pub fn remember(
        &mut self,
        consumed_onset_samples_by_node: &BTreeMap<String, Vec<usize>>,
        span_start_ns: i128,
        sample_rate_hz: u32,
        now_ns: i128,
        dedupe_ttl_seconds: f64,
    ) {
        let ttl_ns = (dedupe_ttl_seconds * NANOSECONDS_PER_SECOND_F64).trunc() as i128;
        let sample_rate = f64::from(sample_rate_hz);
        for (node_id, samples) in consumed_onset_samples_by_node {
            let remembered = self
                .consumed_onset_time_ns_by_node
                .entry(node_id.clone())
                .or_default();
            remembered.extend(samples.iter().map(|&sample| {
                let offset_ns = (sample as i128 * NANOSECONDS_PER_SECOND) as f64 / sample_rate;
                span_start_ns + offset_ns.trunc() as i128
            }));
        }
        let expiry_cutoff_ns = now_ns - ttl_ns;
        self.consumed_onset_time_ns_by_node.retain(|_, remembered| {
            while remembered
                .front()
                .is_some_and(|&oldest_ns| oldest_ns < expiry_cutoff_ns)
            {
                remembered.pop_front();
            }
            // Idle nodes go too, so removed/renamed nodes do not linger.
            !remembered.is_empty()
        });
    }

    /// Remembered onset times per node, arrival order (diagnostics, tests).
    pub fn consumed_onset_times_ns(&self) -> BTreeMap<String, Vec<i128>> {
        self.consumed_onset_time_ns_by_node
            .iter()
            .map(|(node_id, times)| (node_id.clone(), times.iter().copied().collect()))
            .collect()
    }

    pub fn is_empty(&self) -> bool {
        self.consumed_onset_time_ns_by_node.is_empty()
    }
}

#[cfg(test)]
#[path = "consumed_onset_memory_tests.rs"]
mod consumed_onset_memory_tests;
