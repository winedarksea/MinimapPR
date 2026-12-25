//! Continuous-source cadence on the live sidecar path (plan package 2D).
//!
//! `continuous_source_cadence_opening` is called for every buffered frame of
//! a solve-eligible buffer while `localization_continuous_source_cadence_enabled`
//! is on, after the other families (earlier sources win a tie). While the
//! buffer's trigger is open it opens
//! `LocalizationTriggerSource::ContinuousSourceCadence` once per policy
//! `cadence_seconds` (core `detector_families::continuous_source_cadence`),
//! bypassing the broadband event cooldown; its scheduler lives under
//! `detector_family_gate_key(gate_key, ContinuousSource)`, and so does the
//! dispatch commit, so a cadence solve never consumes the broadband cooldown.
//!
//! Trigger-open rule: the broadband trigger's level condition with its
//! cooldown ignored: the strongest localization window at or over
//! `localization_rms_gate` (a gate `<= 0` passes every frame, as the absolute
//! trigger does), or the reporter's frame stood above its noise floor with the
//! relative trigger on, or a sustained narrowband call (plan 2C) is open on
//! this gate (a faint drone tone under the level gates keeps the period open;
//! Python's dispatcher passes the same state to its cadence family).
//!
//! A broadband trigger opening on the same frame is a fix: it re-phases the
//! cadence grid (see the core scheduler), so the two do not stack.
//!
//! Downstream: attempt kind `continuous_source_cadence` is not an event
//! trigger, so the solve is never remembered for covering renders and never
//! gets an event classifier clip; with `classifier_continuous_clip_enabled`
//! a rate-limited cadence solve gets a continuous clip instead (plan 3E,
//! `dsp_continuous_classifier_clip`). Python's position observation lets a
//! cadence solve update a track but not start one (a provisional one only
//! with `live_track_provisional_tracks_visible_enabled`). The solve window is
//! the policy's `solve_window_seconds` ending at the frame
//! (`continuous_source_cadence_solve_center_time_ns`, as Python places it).

use std::collections::HashMap;

use super::*;
use minimappr_core::detector_families::continuous_source_cadence::{
    ContinuousSourceCadenceConfig, ContinuousSourceCadenceFrame, ContinuousSourceCadenceScheduler,
};

#[derive(Default)]
pub(crate) struct ContinuousSourceCadenceState {
    /// Keyed by the family gate key (`...@detector_family=continuous_source`).
    schedulers_by_family_gate_key: HashMap<String, ContinuousSourceCadenceScheduler>,
}

impl ContinuousSourceCadenceState {
    /// `gate_key` is the rate gate key the stale-stream purge passes.
    pub(crate) fn forget_gate(&mut self, gate_key: &str) {
        self.schedulers_by_family_gate_key
            .remove(&detector_family_gate_key(gate_key, DetectorFamily::ContinuousSource));
    }

    #[cfg(test)]
    pub(crate) fn tracked_gate_count(&self) -> usize {
        self.schedulers_by_family_gate_key.len()
    }
}

/// Centre of a cadence solve's window: half the continuous policy's
/// `solve_window_seconds` before the end of the frame the cadence fired on.
/// A continuous source has no onset, so the window holds the newest audio;
/// Python ingest places it the same way (`ContinuousSourceIngestFamily`,
/// shared fixture `continuous_classifier_clip_cases.json`
/// `cadence_solve_centre_cases`).
pub(crate) fn continuous_source_cadence_solve_center_time_ns(
    frame_end_time_ns: i128,
    solve_window_seconds: f64,
) -> i128 {
    frame_end_time_ns - (0.5 * solve_window_seconds * 1.0e9).round() as i128
}

/// The broadband trigger's level condition, cooldown ignored.
pub(crate) fn continuous_source_trigger_open_evidence(
    absolute_rms_gate: f32,
    evidence: &LocalizationTriggerEvidence<'_>,
) -> bool {
    if evidence.frame.node_frame.relatively_loud || absolute_rms_gate <= 0.0 {
        return true;
    }
    evidence
        .windows
        .iter()
        .map(|window| window_rms(window))
        .fold(0.0_f32, f32::max)
        >= absolute_rms_gate
}

impl DspWorker {
    /// Call site: `resolve_buffered_manifest_timing_gates`, last in the
    /// family precedence. `earlier_solve_opened`: broadband, impulse or
    /// sustained opened a solve on this frame. That solve is the frame's fix,
    /// so the scheduler re-phases on it instead of consuming its slot on a
    /// cadence solve that never dispatches (a lost slot would skip a whole
    /// period). Python's dispatcher passes the same flag.
    pub(super) fn continuous_source_cadence_opening(
        &mut self,
        gate_key: &str,
        audio_end_ns: u128,
        evidence: LocalizationTriggerEvidence<'_>,
        earlier_solve_opened: bool,
    ) -> Option<LocalizationTriggerSource> {
        let policy = self
            .config
            .detector_families
            .policies
            .policy(DetectorFamily::ContinuousSource);
        // Resolution requires a cadence for this family; none means the
        // family cannot schedule, not a reason to guess one.
        let cadence_config = ContinuousSourceCadenceConfig::from_policy(policy)?;
        let level_evidence =
            continuous_source_trigger_open_evidence(self.config.localization_rms_gate, &evidence);
        // The sustained family saw this frame first (dispatch precedence).
        let trigger_open_evidence =
            level_evidence || self.sustained_narrowband_call_is_open(gate_key);
        let decision = self
            .continuous_source_cadence
            .schedulers_by_family_gate_key
            .entry(detector_family_gate_key(gate_key, DetectorFamily::ContinuousSource))
            .or_insert_with(|| ContinuousSourceCadenceScheduler::new(cadence_config))
            .observe(ContinuousSourceCadenceFrame {
                audio_ns: audio_end_ns,
                trigger_open_evidence,
                other_solve_opened: earlier_solve_opened,
            });
        decision
            .cadence_solve_due
            .then_some(LocalizationTriggerSource::ContinuousSourceCadence)
    }
}

#[cfg(test)]
#[path = "dsp_continuous_source_cadence_tests.rs"]
mod dsp_continuous_source_cadence_tests;
