//! Continuous-source classifier clips (plan 3E: fast drone label).
//!
//! A continuous-source cadence solve (plan 2D) updates a track every cadence
//! but was never classified, so a drone track stayed provisional until the
//! 28 s survey render labelled it. With `classifier_continuous_clip_enabled`
//! (and the continuous-source family) on, a rate-limited cadence solve also
//! sends a short clip (`clip_kind = continuous`) that the classifier helper
//! runs through the `continuous_clip` routing context (YAMNet + drone head).
//! The clip repeats the cadence solve (same `solve_id`, inputs and shared SRP
//! evaluation, attached in `dsp_covered_event_solve::remember_or_attach`),
//! publishes no `localization_result` of its own, and its label binds on the
//! Python side to the track the cadence fix updated.
//!
//! Rule (Python mirror `minimappr/core/continuous_classifier_clip.py`, shared
//! fixture `tests/fixtures/continuous_classifier_clip_cases.json`): the clip
//! is the policy's `classifier_clip_seconds` ending at the end of the frame
//! the cadence fired on (solve centre + half the window the centre was placed
//! with), so its audio is already buffered and the clip is cut at once (no
//! pending tail); per dispatch gate, one clip per
//! `classifier_continuous_clip_min_interval_seconds` of clip-end time. The
//! sidecar places a cadence solve's centre half the global
//! `localization_window_seconds` before the frame end (the buffered
//! placement); Python ingest half the policy's `solve_window_seconds`.

use super::*;

/// Clips ride cadence solves: no family, no clips.
pub(crate) fn continuous_classifier_clips_wanted(families: &DetectorFamilyLaunchConfig) -> bool {
    families.classifier_continuous_clip.enabled
        && families.policies.is_enabled(DetectorFamily::ContinuousSource)
}

/// A cadence solve itself (not a clip repeating one).
pub(crate) fn is_continuous_source_cadence_solve(payload: &ComputePayload) -> bool {
    payload.run_srp
        && payload.attempt_kind == SolveAttemptKind::ContinuousSourceCadence
        && payload.classifier_clip_kind == ClassifierClipKind::Survey
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ContinuousClassifierClipBounds {
    pub(crate) clip_start_ns: i128,
    pub(crate) clip_end_ns: i128,
}

/// `placement_window_seconds`: the window the solve centre was placed with
/// (centre = frame end - half of it), so the clip ends at the frame end.
pub(crate) fn continuous_classifier_clip_bounds(
    solve_center_time_ns: i128,
    placement_window_seconds: f64,
    clip_seconds: f64,
) -> ContinuousClassifierClipBounds {
    let clip_end_ns = solve_center_time_ns + seconds_to_ns(0.5 * placement_window_seconds);
    ContinuousClassifierClipBounds {
        clip_start_ns: clip_end_ns - seconds_to_ns(clip_seconds),
        clip_end_ns,
    }
}

impl DspWorker {
    /// A cadence solve's clip: buffered placement (global window), the
    /// continuous policy's clip length (global event-clip length if it inherits).
    pub(crate) fn continuous_classifier_clip_bounds_of(
        &self,
        solve_payload: &ComputePayload,
    ) -> ContinuousClassifierClipBounds {
        let families = &self.config.detector_families;
        continuous_classifier_clip_bounds(
            solve_payload.localization_window_center_time_ns,
            self.config.window_seconds,
            families
                .policies
                .policy(DetectorFamily::ContinuousSource)
                .effective_classifier_clip_seconds(families.classifier_event_clip.clip_seconds),
        )
    }
}

pub(crate) fn continuous_classifier_clip_admitted(
    last_clip_end_ns: Option<i128>,
    clip_end_ns: i128,
    min_interval_ns: i128,
) -> bool {
    last_clip_end_ns
        .is_none_or(|last_ns| clip_end_ns > last_ns && clip_end_ns - last_ns >= min_interval_ns)
}

/// The rate limit's memory, per dispatch gate.
#[derive(Default)]
pub(crate) struct ContinuousClassifierClipState {
    last_clip_end_ns_by_gate_key: HashMap<String, i128>,
}

impl ContinuousClassifierClipState {
    pub(crate) fn forget_buffer(&mut self, buffer_key: &str) {
        self.last_clip_end_ns_by_gate_key
            .retain(|gate_key, _| buffer_key_of_dispatch_gate_key(gate_key) != buffer_key);
    }
}

/// A cadence solve that may be clipped shares its SRP evaluation, so the clip
/// (dispatched beside it) never solves twice. Every cadence solve gets one:
/// the rate limit is decided later, and an unused evaluation cell costs nothing.
pub(crate) fn share_cadence_solve_evaluation_for_clips(payload: &mut ComputePayload) {
    if is_continuous_source_cadence_solve(payload)
        && continuous_classifier_clips_wanted(&payload.config.detector_families)
        && payload.shared_event_solve.is_none()
    {
        payload.shared_event_solve = Some(SharedEventSolveEvaluation::default());
    }
}

impl DspWorker {
    /// The continuous clip of `solve_payload` (a cadence solve), or `None`
    /// when clips are off, it is rate-limited, or no channel covers it.
    pub(super) fn continuous_classifier_clip_for(
        &mut self,
        solve_payload: &ComputePayload,
    ) -> Option<ComputePayload> {
        let families = &self.config.detector_families;
        if !continuous_classifier_clips_wanted(families) || !is_continuous_source_cadence_solve(solve_payload) {
            return None;
        }
        let min_interval_ns = seconds_to_ns(families.classifier_continuous_clip.min_interval_seconds);
        let bounds = self.continuous_classifier_clip_bounds_of(solve_payload);
        let gate_key = remembered_solve_key(solve_payload);
        let last_clip_end_ns = self
            .event_classifier_clips
            .continuous
            .last_clip_end_ns_by_gate_key
            .get(&gate_key)
            .copied();
        if !continuous_classifier_clip_admitted(last_clip_end_ns, bounds.clip_end_ns, min_interval_ns) {
            return None;
        }
        let clip = self.cut_continuous_classifier_clip(&gate_key, solve_payload, bounds)?;
        self.event_classifier_clips
            .continuous
            .last_clip_end_ns_by_gate_key
            .insert(gate_key, bounds.clip_end_ns);
        Some(clip)
    }

    fn cut_continuous_classifier_clip(
        &self,
        gate_key: &str,
        solve_payload: &ComputePayload,
        bounds: ContinuousClassifierClipBounds,
    ) -> Option<ComputePayload> {
        let mut clip = localization_only_template(solve_payload, solve_payload.attempt_kind);
        // Repeat the cadence solve exactly (its inputs and shared evaluation).
        clip.solve_id = solve_payload.solve_id.clone();
        clip.channel_states = solve_payload.channel_states.clone();
        clip.active_channels = solve_payload.active_channels.clone();
        clip.run_srp = solve_payload.run_srp;
        clip.shared_event_solve = solve_payload.shared_event_solve.clone();
        let clip_seconds = (bounds.clip_end_ns - bounds.clip_start_ns) as f64 / NANOSECONDS_PER_SECOND_F64;
        if !self.fill_classifier_clip_render(gate_key, &mut clip, bounds.clip_end_ns, clip_seconds) {
            return None;
        }
        clip.classifier_clip_kind = ClassifierClipKind::Continuous;
        Some(clip)
    }
}

#[cfg(test)]
#[path = "dsp_continuous_classifier_clip_tests.rs"]
mod dsp_continuous_classifier_clip_tests;
