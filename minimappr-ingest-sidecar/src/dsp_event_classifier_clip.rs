//! Per-event short classifier clips (plan package 1E; pre-declared with a
//! no-op call site by 0A).
//!
//! Intended contract: `event_classifier_clip_for` is called in
//! `DspWorker::prepare_dispatch` for every payload leaving for compute while
//! `config.detector_families.classifier_event_clip.enabled`. For an
//! event-triggered solve it returns one extra render-only payload
//! (`classifier_clip_kind = event`, `run_srp = false`) whose classification
//! windows span the family policy's clip (`classifier_clip_seconds`, starting
//! `classifier_clip_pre_onset_seconds` before the onset), repeating the
//! solve's `solve_id` so the label binds to that solve. At most one clip per
//! `classifier_event_clip_min_interval_seconds` per dispatch gate; the
//! scheduled long render stays as the low-priority survey.

use super::*;

/// Per dispatch gate: the last event clip's audio time (rate limit).
#[derive(Default)]
pub(crate) struct EventClassifierClipState {}

impl EventClassifierClipState {
    pub(crate) fn forget_buffer(&mut self, _buffer_key: &str) {}
}

impl DspWorker {
    /// No-op until plan 1E.
    pub(super) fn event_classifier_clip_for(
        &mut self,
        _solve_payload: &ComputePayload,
    ) -> Option<ComputePayload> {
        None
    }
}

#[cfg(test)]
#[path = "dsp_event_classifier_clip_tests.rs"]
mod dsp_event_classifier_clip_tests;
