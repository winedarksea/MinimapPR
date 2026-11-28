//! Impulse detector family on the live sidecar path (plan package 2A;
//! pre-declared with a no-op call site by 0A).
//!
//! Intended contract: `impulse_family_trigger_opening` is called for every
//! buffered frame of a solve-eligible buffer while the impulse family is
//! enabled (`config.detector_families.policies`), whether or not the
//! broadband trigger fired (so its state sees every frame); the broadband
//! trigger wins when both fire. It runs the short-block excess sub-decision
//! (`minimappr_core::stage1::short_block_excess_decision`) and opens
//! `LocalizationTriggerSource::Impulse` when its own cooldown and cadence,
//! kept under `detector_family_gate_key(gate_key, Impulse)`, are open.
//! The commit uses that family gate key (`dispatch_buffered_manifest`).
//! `ImpulseDetectorFamilyState::forget_gate` drops the family state of a
//! purged rate gate key (every family suffix under it).

use super::*;

#[derive(Default)]
pub(crate) struct ImpulseDetectorFamilyState {}

impl ImpulseDetectorFamilyState {
    pub(crate) fn forget_gate(&mut self, _gate_key: &str) {}
}

impl DspWorker {
    /// No-op until plan 2A. Call site: `resolve_buffered_manifest_timing_gates`.
    pub(super) fn impulse_family_trigger_opening(
        &mut self,
        _gate_key: &str,
        _audio_end_ns: u128,
        _evidence: LocalizationTriggerEvidence<'_>,
    ) -> Option<LocalizationTriggerSource> {
        None
    }
}

#[cfg(test)]
#[path = "dsp_impulse_detector_family_tests.rs"]
mod dsp_impulse_detector_family_tests;
