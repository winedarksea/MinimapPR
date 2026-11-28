//! Sustained narrowband family on the live sidecar path (plan package 2C;
//! pre-declared with a no-op call site by 0A).
//!
//! Intended contract: `sustained_narrowband_family_trigger_opening` is called
//! for every buffered frame of a solve-eligible buffer while the family is
//! enabled, after the broadband and impulse checks (earlier sources win).
//! It feeds the node's frame to the core detector
//! (`minimappr_core::detector_families::sustained_narrowband_detector`) and,
//! on close (or when the open span reaches the policy's
//! `max_solve_span_seconds`), opens
//! `LocalizationTriggerSource::SustainedNarrowband` with a solve span from
//! open to close, so cross-node correlation covers the whole call. Per-family
//! same-event state is kept under `detector_family_gate_key(gate_key,
//! SustainedNarrowband)`. The open/close state is also what
//! `dsp_continuous_source_cadence.rs` reads.

use super::*;

#[derive(Default)]
pub(crate) struct SustainedNarrowbandFamilyState {}

impl SustainedNarrowbandFamilyState {
    pub(crate) fn forget_gate(&mut self, _gate_key: &str) {}
}

impl DspWorker {
    /// No-op until plan 2C. Call site: `resolve_buffered_manifest_timing_gates`.
    pub(super) fn sustained_narrowband_family_trigger_opening(
        &mut self,
        _gate_key: &str,
        _audio_end_ns: u128,
        _evidence: LocalizationTriggerEvidence<'_>,
    ) -> Option<LocalizationTriggerSource> {
        None
    }
}

#[cfg(test)]
#[path = "dsp_sustained_narrowband_family_tests.rs"]
mod dsp_sustained_narrowband_family_tests;
