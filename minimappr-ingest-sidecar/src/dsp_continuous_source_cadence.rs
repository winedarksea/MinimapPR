//! Continuous-source cadence on the live sidecar path (plan package 2D;
//! pre-declared with a no-op call site by 0A).
//!
//! Intended contract: `continuous_source_cadence_opening` is called for every
//! buffered frame of a solve-eligible buffer while the continuous-source
//! family is enabled, after the other families (earlier sources win). While
//! a sustained trigger is open on the buffer it opens
//! `LocalizationTriggerSource::ContinuousSourceCadence` once per policy
//! `cadence_seconds` (core `detector_families::continuous_source_cadence`),
//! bypassing the broadband event cooldown; its cadence state lives under
//! `detector_family_gate_key(gate_key, ContinuousSource)`. Such solves are
//! `continuous_source_cadence` in provenance and may update but not start a
//! track (Python reads `may_start_track` from the policy).

use super::*;

#[derive(Default)]
pub(crate) struct ContinuousSourceCadenceState {}

impl ContinuousSourceCadenceState {
    pub(crate) fn forget_gate(&mut self, _gate_key: &str) {}
}

impl DspWorker {
    /// No-op until plan 2D. Call site: `resolve_buffered_manifest_timing_gates`.
    pub(super) fn continuous_source_cadence_opening(
        &mut self,
        _gate_key: &str,
        _audio_end_ns: u128,
        _evidence: LocalizationTriggerEvidence<'_>,
    ) -> Option<LocalizationTriggerSource> {
        None
    }
}

#[cfg(test)]
#[path = "dsp_continuous_source_cadence_tests.rs"]
mod dsp_continuous_source_cadence_tests;
