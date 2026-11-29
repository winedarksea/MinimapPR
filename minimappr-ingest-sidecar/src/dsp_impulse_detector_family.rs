//! Impulse detector family on the live sidecar path (plan package 2A).
//! Python mirror: `minimappr/core/impulse_detector_family.py`; both read
//! `tests/fixtures/impulse_detector_family_cases.json`.
//!
//! `impulse_family_trigger_opening` is called for every buffered frame of a
//! solve-eligible buffer while the impulse family is enabled, after the
//! reporter's frame was observed (`LocalizationEventTrigger::observe_node_frame`
//! keeps that frame's short-block sub-decision,
//! `minimappr_core::stage1::short_block_excess_decision`). It opens
//! `LocalizationTriggerSource::Impulse` when the frame's loudest short block
//! cleared the block bar while the whole-frame decision did not: a 12-30 ms
//! transient diluted by its frame. A frame whose frame decision fired belongs
//! to the broadband trigger (which wins a tie), so a loud sustained call never
//! spawns impulse solves.
//!
//! The family cooldown (`cooldown_seconds`, 0.2 s built in: a volley's shots
//! are 0.1-0.3 s apart) is checked against the last impulse trigger committed
//! under `detector_family_gate_key(gate_key, Impulse)` (committed by
//! `dispatch_buffered_manifest` only once the solve is dispatched), widened by
//! the sound's travel time between the two trigger nodes as for broadband. It
//! never waits out, nor consumes, the broadband cooldown. The global
//! localization cadence does not apply (the family has `cadence_seconds`
//! null); a policy that sets one is honoured.

use super::*;
use minimappr_core::detector_families::SolveSpanPolicy;

const NANOSECONDS_PER_SECOND_F64: f64 = 1_000_000_000.0;

/// The family's trigger state lives in `LocalizationEventTrigger` under the
/// family gate key (cleared by `forget_stream` for every family suffix), so
/// nothing is kept here; the type stays as the worker's per-family slot.
#[derive(Default)]
pub(crate) struct ImpulseDetectorFamilyState {}

impl ImpulseDetectorFamilyState {
    pub(crate) fn forget_gate(&mut self, _gate_key: &str) {}
}

/// The sub-decision opens the family: block fired, frame did not, onset found.
pub(crate) fn impulse_family_opens(frame: &ImpulseFrameEvidence) -> bool {
    frame.short_block.fired && !frame.frame_triggered && frame.onset_offset_seconds.is_some()
}

/// Seconds from an event onset to its solve window's centre under `policy`:
/// `onset_centred` centres the window on the onset; `fixed_window` starts it
/// there (the broadband placement). `None` for `trigger_open_to_close`, which
/// needs a trigger close no impulse has.
pub(crate) fn onset_to_solve_center_seconds(
    policy: SolveSpanPolicy,
    solve_window_seconds: f64,
) -> Option<f64> {
    match policy {
        SolveSpanPolicy::OnsetCentred => Some(0.0),
        SolveSpanPolicy::FixedWindow => Some(0.5 * solve_window_seconds),
        SolveSpanPolicy::TriggerOpenToClose => None,
    }
}

impl DspWorker {
    /// Call site: `resolve_buffered_manifest_timing_gates`. Commits nothing.
    pub(super) fn impulse_family_trigger_opening(
        &mut self,
        gate_key: &str,
        audio_end_ns: u128,
        evidence: LocalizationTriggerEvidence<'_>,
    ) -> Option<LocalizationTriggerSource> {
        let reporting_node_id = &evidence.layout.reporting_node_id;
        let frame = self
            .localization_trigger
            .take_impulse_frame_evidence(reporting_node_id)?;
        if !impulse_family_opens(&frame) {
            return None;
        }
        let policy = self.config.detector_families.policies.policy(DetectorFamily::Impulse);
        let cooldown_seconds = policy.effective_cooldown_seconds(self.config.trigger_cooldown_seconds);
        let family_gate_key = detector_family_gate_key(gate_key, DetectorFamily::Impulse);
        if let Some((last_audio_ns, last_node_id)) = self
            .localization_trigger
            .last_dispatched_trigger(&family_gate_key)
            .map(|(audio_ns, node_id)| (audio_ns, node_id.to_string()))
        {
            let same_event_seconds = same_event_window_seconds_for_cooldown(
                evidence.layout,
                &self.config,
                evidence.sound_speed_mps,
                &last_node_id,
                reporting_node_id,
                |node_id| {
                    self.node_clock_quality
                        .assessment(node_id)
                        .timing_uncertainty_seconds
                },
                cooldown_seconds,
            );
            let same_event_ns = (same_event_seconds * NANOSECONDS_PER_SECOND_F64).round() as u128;
            if audio_end_ns.abs_diff(last_audio_ns) < same_event_ns {
                return None;
            }
        }
        if let Some(cadence_seconds) = policy.cadence_seconds {
            let cadence_ns = (cadence_seconds * NANOSECONDS_PER_SECOND_F64).round() as u128;
            let cadence_closed = self
                .last_localization_ns_by_stream
                .get(&family_gate_key)
                .is_some_and(|last_ns| audio_end_ns.saturating_sub(*last_ns) < cadence_ns);
            if cadence_closed {
                return None;
            }
        }
        Some(LocalizationTriggerSource::Impulse)
    }
}

#[cfg(test)]
#[path = "dsp_impulse_detector_family_tests.rs"]
mod dsp_impulse_detector_family_tests;
