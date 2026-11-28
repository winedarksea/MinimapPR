//! Classification order: event clips before the survey render (plan 1E).
//!
//! A survey render is a 30 s clip, an event clip a few seconds; behind a FIFO
//! a backlog of surveys delayed every event label by several helper calls,
//! and a full channel dropped the event clip at `try_send`. Once an event (or
//! continuous) clip has been seen, the worker drains the channel into this
//! queue on every turn and serves event clips first. Until then (event clips
//! disabled) the queue holds one request at a time and order stays FIFO,
//! exactly as before.
//!
//! While prioritising, each kind's backlog is bounded by the channel
//! capacity (the backlog the channel allowed before); beyond it the oldest
//! request of that kind is shed (published unlabelled), keeping the freshest
//! audio.

use std::collections::VecDeque;

use minimappr_core::detector_families::ClassifierClipKind;

use crate::dsp_worker::ClassificationRequest;

/// What kind of clip a request carries (`classifier_render.clip_kind`).
pub(super) fn classification_request_clip_kind(
    request: &ClassificationRequest,
) -> ClassifierClipKind {
    request
        .pending_manifest
        .classifier_render
        .as_ref()
        .and_then(|render| render.clip_kind)
        .unwrap_or_default()
}

#[derive(Default)]
pub(super) struct ClassificationPriorityQueue {
    event_clips_oldest_first: VecDeque<ClassificationRequest>,
    survey_renders_oldest_first: VecDeque<ClassificationRequest>,
    /// Set by the first non-survey clip; event clips only exist when enabled.
    prioritising_event_clips: bool,
}

impl ClassificationPriorityQueue {
    pub(super) fn push(&mut self, request: ClassificationRequest) {
        if classification_request_clip_kind(&request) == ClassifierClipKind::Survey {
            self.survey_renders_oldest_first.push_back(request);
        } else {
            self.prioritising_event_clips = true;
            self.event_clips_oldest_first.push_back(request);
        }
    }

    /// True once event clips are flowing: drain the channel every turn.
    pub(super) fn prioritising_event_clips(&self) -> bool {
        self.prioritising_event_clips
    }

    pub(super) fn is_empty(&self) -> bool {
        self.event_clips_oldest_first.is_empty() && self.survey_renders_oldest_first.is_empty()
    }

    /// The next request to classify: the oldest event clip, else the oldest
    /// survey render.
    pub(super) fn pop_next(&mut self) -> Option<ClassificationRequest> {
        self.event_clips_oldest_first
            .pop_front()
            .or_else(|| self.survey_renders_oldest_first.pop_front())
    }

    /// Requests shed so that no kind's backlog exceeds `max_backlog_per_kind`.
    pub(super) fn shed_backlog_beyond(
        &mut self,
        max_backlog_per_kind: usize,
    ) -> Vec<ClassificationRequest> {
        let mut shed = Vec::new();
        for backlog in [
            &mut self.event_clips_oldest_first,
            &mut self.survey_renders_oldest_first,
        ] {
            while backlog.len() > max_backlog_per_kind {
                shed.extend(backlog.pop_front());
            }
        }
        shed
    }
}
