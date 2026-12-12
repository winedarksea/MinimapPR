//! Per-event short classifier clips (plan package 1E).
//!
//! The scheduled survey render classifies a 30 s window every ~28 s, so in a
//! chorus one label covers many events and its scores are pooled over all of
//! them. An event clip classifies only the audio around one event-triggered
//! solve: `classifier_clip_seconds` starting `classifier_clip_pre_onset_seconds`
//! before the onset (the family policy wins over the global
//! `classifier_event_clip_*` Settings), asking the helper for the family's
//! score pooling (protocol v2). The clip repeats its event's solve (same
//! `solve_id`, layout snapshot and shared SRP evaluation, from the recent
//! event-solve ledger), so its label binds to that solve and its beamformed
//! render steers at that solve; it publishes no `localization_result` of its
//! own (the event solve already did).
//!
//! The trigger fires on the onset frame, before the clip's tail has arrived,
//! so a clip is registered at the trigger and cut once every channel the
//! event solved on covers the clip end (or the stream has run a coverage
//! stall budget past it, a dead member; its uncovered channels are left out
//! rather than truncating the clip). A pending clip goes out with the next
//! payload of its dispatch gate (the heartbeat cadence guarantees one).
//!
//! Rate limit, per dispatch gate: one clip per
//! `classifier_event_clip_min_interval_seconds` of onset time, spent when a
//! clip is emitted (not at registration, so a clip later dropped for lost
//! coverage or ledger eviction does not block the next event). Onsets must
//! advance past every emitted and pending clip. A render or re-solve of an
//! event already clipped or pending (same solve window centre) is the same
//! event, not a drop, and is not counted; every other event solve that gets
//! no clip is counted in the detection funnel's
//! `classifier_clip_drops_by_reason` (an earlier-onset event arriving after
//! a later one as `onset_not_advancing`).
//!
//! Impulse family (plan 2A): an impulse solve always gets its clip while the
//! family is enabled, even with `classifier_event_clip_enabled` off. A single
//! shot has no other way to be labelled: the survey render mean-pools a 30 s
//! window, so the clip (1 s, `max_over_frames` from the family policy) is the
//! impulse's label path (`event_classifier_clips_wanted`).
//!
//! Continuous-source cadence solves (plan 3E) get trailing clips instead
//! (`dsp_continuous_classifier_clip`, a child module so the dispatch call
//! site stays this file's `event_classifier_clip_for`).

use std::collections::VecDeque;

use super::*;
use crate::{
    classifier_helper_protocol::ClassifierHelperRequestOptions,
    dsp_render_output::ClassifierRenderClipFields,
};
use crate::detector_family_config::DetectorFamilyLaunchConfig;
use crate::dsp_detection_funnel_counters::{record_detection_funnel, ClassifierClipDropReason};
use minimappr_core::detector_families::{ClassifierScorePooling, DetectorFamilyPolicy};

#[path = "dsp_continuous_classifier_clip.rs"]
mod dsp_continuous_classifier_clip;
pub(crate) use self::dsp_continuous_classifier_clip::{
    continuous_classifier_clips_wanted, share_cadence_solve_evaluation_for_clips,
    ContinuousClassifierClipState,
};

/// Whether payloads leaving for compute go through `event_classifier_clip_for`:
/// event clips are on, or the impulse family is (its clips are its labels),
/// or continuous-source clips are (plan 3E).
pub(crate) fn event_classifier_clips_wanted(families: &DetectorFamilyLaunchConfig) -> bool {
    families.classifier_event_clip.enabled
        || families.policies.is_enabled(DetectorFamily::Impulse)
        || continuous_classifier_clips_wanted(families)
}

/// Whether a solve of `family` gets an event clip: every family while event
/// clips are on, otherwise only the impulse family (when enabled).
fn event_clip_wanted_for_family(families: &DetectorFamilyLaunchConfig, family: DetectorFamily) -> bool {
    families.classifier_event_clip.enabled
        || (family == DetectorFamily::Impulse && families.policies.is_enabled(DetectorFamily::Impulse))
}

const NANOSECONDS_PER_SECOND_F64: f64 = 1.0e9;

fn seconds_to_ns(seconds: f64) -> i128 {
    (seconds * NANOSECONDS_PER_SECOND_F64).round() as i128
}

/// Where an event's clip lies: `pre_onset` before the onset, `clip_seconds`
/// long, each from the family policy (`None` = the global
/// `classifier_event_clip_*`). Python mirror: `OnsetClusterClassifierClipPlan`
/// (shared fixture `tests/fixtures/event_classifier_clip_bounds_cases.json`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct EventClassifierClipBounds {
    pub(crate) clip_start_ns: i128,
    pub(crate) clip_end_ns: i128,
    pub(crate) clip_seconds: f64,
}

pub(crate) fn event_classifier_clip_bounds(
    policy: &DetectorFamilyPolicy,
    global_clip_seconds: f64,
    global_pre_onset_seconds: f64,
    onset_ns: i128,
) -> EventClassifierClipBounds {
    let clip_seconds = policy.effective_classifier_clip_seconds(global_clip_seconds);
    let pre_onset_seconds =
        policy.effective_classifier_clip_pre_onset_seconds(global_pre_onset_seconds);
    let clip_start_ns = onset_ns - seconds_to_ns(pre_onset_seconds);
    EventClassifierClipBounds {
        clip_start_ns,
        clip_end_ns: clip_start_ns + seconds_to_ns(clip_seconds),
        clip_seconds,
    }
}

/// A clip waiting for its tail audio.
struct PendingEventClip {
    /// Render-only copy of the trigger payload; the solve is re-read from
    /// the ledger when the clip is cut (a fuller re-solve may have replaced it).
    template: ComputePayload,
    /// The event's onset: the rate limit is checked and spent on it at emission.
    onset_ns: i128,
    event_window_center_time_ns: i128,
    clip_end_ns: i128,
    clip_seconds: f64,
    /// Buffer channels the event solved on: the clip waits for all of them.
    event_active_channels: Vec<usize>,
}

#[derive(Default)]
struct GateEventClips {
    /// Onset of the last clip actually emitted (the rate limit's anchor).
    last_emitted_onset_ns: Option<i128>,
    /// Solve window centre (event identity) of that clip.
    last_emitted_event_window_center_time_ns: Option<i128>,
    /// Pending onsets strictly increase (see `register_event_classifier_clip`).
    pending_oldest_first: VecDeque<PendingEventClip>,
}

impl GateEventClips {
    /// Whether a clip at `onset_ns` falls inside the minimum interval after
    /// the last emitted clip (or does not advance past it).
    fn emission_rate_limited(&self, onset_ns: i128, min_interval_ns: i128) -> bool {
        self.last_emitted_onset_ns
            .is_some_and(|last_ns| onset_ns <= last_ns || onset_ns - last_ns < min_interval_ns)
    }

    /// The same event as the newest pending or the last emitted clip (a
    /// covering render or a fuller re-solve repeats its window centre).
    fn is_clipped_or_pending_event(&self, event_window_center_time_ns: i128) -> bool {
        let newest_pending_center_ns = self
            .pending_oldest_first
            .back()
            .map(|pending| pending.event_window_center_time_ns);
        self.last_emitted_event_window_center_time_ns
            .into_iter()
            .chain(newest_pending_center_ns)
            .any(|center_ns| center_ns == event_window_center_time_ns)
    }

    /// An onset at or before an emitted or pending clip's: never registered.
    fn onset_already_covered(&self, onset_ns: i128) -> bool {
        let newest_pending_ns = self.pending_oldest_first.back().map(|pending| pending.onset_ns);
        self.last_emitted_onset_ns
            .into_iter()
            .chain(newest_pending_ns)
            .any(|covered_ns| onset_ns <= covered_ns)
    }
}

/// Per dispatch gate: the rate limit and the clips waiting for audio.
#[derive(Default)]
pub(crate) struct EventClassifierClipState {
    gates_by_key: HashMap<String, GateEventClips>,
    /// Continuous-source clips' rate limit (plan 3E).
    continuous: ContinuousClassifierClipState,
}

impl EventClassifierClipState {
    pub(crate) fn forget_buffer(&mut self, buffer_key: &str) {
        self.gates_by_key
            .retain(|gate_key, _| buffer_key_of_dispatch_gate_key(gate_key) != buffer_key);
        self.continuous.forget_buffer(buffer_key);
    }

    #[cfg(test)]
    pub(crate) fn pending_clip_count(&self) -> usize {
        self.gates_by_key
            .values()
            .map(|gate| gate.pending_oldest_first.len())
            .sum()
    }
}

/// Onset of an event solve: where its family's placement put the window
/// relative to the onset (`localization_event_onset::family_event_solve_window_placement`):
/// half a node-local window before the centre for `fixed_window` (broadband),
/// the centre itself for the impulse family's `onset_centred`. A
/// `trigger_open_to_close` solve keeps the broadband rule.
pub(crate) fn event_onset_time_ns(payload: &ComputePayload) -> i128 {
    let policy = payload.config.detector_families.policies.policy(payload.detector_family);
    let window_seconds = policy.effective_solve_window_seconds(payload.config.window_seconds);
    let onset_to_center_seconds = onset_to_solve_center_seconds(policy.solve_span_policy, window_seconds)
        .unwrap_or(0.5 * payload.config.window_seconds);
    payload.localization_window_center_time_ns - seconds_to_ns(onset_to_center_seconds)
}

impl ComputePayload {
    /// An event (or continuous-source) clip repeats its solve, already
    /// published (shared SRP evaluation), so it is not another localization
    /// attempt or result.
    pub(crate) fn repeats_published_event_solve(&self) -> bool {
        matches!(
            self.classifier_clip_kind,
            ClassifierClipKind::Event | ClassifierClipKind::Continuous
        )
    }

    /// `classifier_render.{clip_kind, detector_family, clip_start_ns}` and
    /// the helper request options of this payload's render. The survey render
    /// keeps every field omitted and a v1 request, unless segment rows are
    /// wanted (onset attribution): then it asks for rows with the global
    /// pooling and stamps `clip_start_ns`, the rows' time origin.
    pub(crate) fn classifier_render_clip(&self) -> ClassifierRenderClipFields {
        let families = &self.config.detector_families;
        let clip_start_ns = self
            .classifier_render_start_ns
            .and_then(|start_ns| i64::try_from(start_ns).ok());
        if self.classifier_clip_kind == ClassifierClipKind::Survey {
            if !families.classifier_include_segment_rows {
                return ClassifierRenderClipFields::default();
            }
            return ClassifierRenderClipFields {
                clip_kind: Some(ClassifierClipKind::Survey),
                detector_family: None,
                clip_start_ns,
                helper_options: ClassifierHelperRequestOptions::when_needed(
                    families.classifier_score_pooling,
                    true,
                    Some(ClassifierClipKind::Survey),
                    None,
                    clip_start_ns,
                ),
            };
        }
        let score_pooling = families
            .policies
            .policy(self.detector_family)
            .effective_classifier_score_pooling(families.classifier_score_pooling);
        ClassifierRenderClipFields {
            clip_kind: Some(self.classifier_clip_kind),
            detector_family: Some(self.detector_family),
            clip_start_ns,
            helper_options: ClassifierHelperRequestOptions::when_needed(
                score_pooling,
                // Per-segment pooling is only meaningful with the timed rows;
                // attribution binds labels by the rows' times.
                score_pooling == ClassifierScorePooling::PerSegment
                    || families.classifier_include_segment_rows,
                Some(self.classifier_clip_kind),
                Some(self.detector_family),
                clip_start_ns,
            ),
        }
    }
}

impl DspWorker {
    /// Called for every payload leaving for compute while event clips are
    /// enabled: a cadence solve's continuous clip when one is due (its audio
    /// is already buffered); otherwise registers a clip for a newly
    /// remembered event solve, then returns the oldest clip of the payload's
    /// gate whose audio is complete (one clip per payload: a ready event clip
    /// waits for the gate's next payload, the heartbeat at worst).
    pub(super) fn event_classifier_clip_for(
        &mut self,
        solve_payload: &ComputePayload,
    ) -> Option<ComputePayload> {
        if let Some(continuous_clip) = self.continuous_classifier_clip_for(solve_payload) {
            return Some(continuous_clip);
        }
        let gate_key = remembered_solve_key(solve_payload);
        if self.is_newly_remembered_event_solve(&gate_key, solve_payload) {
            self.register_event_classifier_clip(&gate_key, solve_payload);
        }
        self.take_ready_event_classifier_clip(&gate_key)
    }

    fn is_newly_remembered_event_solve(&self, gate_key: &str, payload: &ComputePayload) -> bool {
        payload.run_srp
            && is_event_trigger(payload.attempt_kind)
            && event_clip_wanted_for_family(&self.config.detector_families, payload.detector_family)
            && self
                .recent_event_trigger_solves
                .remembered_solve_id(gate_key, payload.localization_window_center_time_ns)
                == Some(payload.solve_id.as_str())
    }

    fn register_event_classifier_clip(&mut self, gate_key: &str, payload: &ComputePayload) {
        let clip_config = &self.config.detector_families.classifier_event_clip;
        let policy = self
            .config
            .detector_families
            .policies
            .policy(payload.detector_family);
        let onset_ns = event_onset_time_ns(payload);
        let bounds = event_classifier_clip_bounds(
            policy,
            clip_config.clip_seconds,
            clip_config.pre_onset_seconds,
            onset_ns,
        );
        let min_interval_ns = seconds_to_ns(clip_config.min_interval_seconds);
        let diagnostics = self.diagnostics.clone();
        let max_pending_clips = self
            .config
            .detector_families
            .localization_recent_event_solve_ledger_max_entries;
        let gate = self
            .event_classifier_clips
            .gates_by_key
            .entry(gate_key.to_string())
            .or_default();
        if gate.is_clipped_or_pending_event(payload.localization_window_center_time_ns) {
            return;
        }
        if gate.onset_already_covered(onset_ns) {
            record_detection_funnel(diagnostics.as_ref(), |funnel| {
                funnel.record_classifier_clip_drop(ClassifierClipDropReason::OnsetNotAdvancing)
            });
            return;
        }
        // Already inside the interval of an emitted clip: it can never be
        // emitted, so it is not held (a pending earlier clip may still drop,
        // so pending ones do not block registration).
        if gate.emission_rate_limited(onset_ns, min_interval_ns) {
            record_detection_funnel(diagnostics.as_ref(), |funnel| {
                funnel.record_classifier_clip_drop(ClassifierClipDropReason::RateLimited)
            });
            return;
        }
        let mut template = localization_only_template(payload, payload.attempt_kind);
        template.classifier_clip_kind = ClassifierClipKind::Event;
        gate.pending_oldest_first.push_back(PendingEventClip {
            template,
            onset_ns,
            event_window_center_time_ns: payload.localization_window_center_time_ns,
            clip_end_ns: bounds.clip_end_ns,
            clip_seconds: bounds.clip_seconds,
            event_active_channels: payload.active_channels.clone(),
        });
        // A clip binds to its solve through the ledger; one older than the
        // ledger could not, so pending clips are bounded by its capacity.
        while gate.pending_oldest_first.len() > max_pending_clips {
            if let Some(dropped) = gate.pending_oldest_first.pop_front() {
                debug!(
                    solve_id = %dropped.template.solve_id,
                    "event classifier clip dropped: more pending than the event-solve ledger holds"
                );
                record_detection_funnel(diagnostics.as_ref(), |funnel| {
                    funnel.record_classifier_clip_drop(
                        ClassifierClipDropReason::PendingOverLedgerCapacity,
                    )
                });
            }
        }
    }

    fn take_ready_event_classifier_clip(&mut self, gate_key: &str) -> Option<ComputePayload> {
        let min_interval_ns =
            seconds_to_ns(self.config.detector_families.classifier_event_clip.min_interval_seconds);
        loop {
            let pending = {
                let buffers = self
                    .buffers
                    .get(buffer_key_of_dispatch_gate_key(gate_key))?;
                let stall_budget_ns =
                    seconds_to_ns(self.config.localization_coverage_stall_budget_seconds);
                let gate = self.event_classifier_clips.gates_by_key.get_mut(gate_key)?;
                let oldest = gate.pending_oldest_first.front()?;
                if !event_clip_audio_complete(oldest, buffers, stall_budget_ns) {
                    return None;
                }
                let pending = gate.pending_oldest_first.pop_front()?;
                if gate.emission_rate_limited(pending.onset_ns, min_interval_ns) {
                    self.record_classifier_clip_drop(ClassifierClipDropReason::RateLimited);
                    continue;
                }
                pending
            };
            let onset_ns = pending.onset_ns;
            let event_window_center_time_ns = pending.event_window_center_time_ns;
            if let Some(clip) = self.cut_event_classifier_clip(gate_key, pending) {
                // Spent only now: a clip dropped above leaves the interval open.
                if let Some(gate) = self.event_classifier_clips.gates_by_key.get_mut(gate_key) {
                    gate.last_emitted_onset_ns = Some(onset_ns);
                    gate.last_emitted_event_window_center_time_ns =
                        Some(event_window_center_time_ns);
                }
                return Some(clip);
            }
        }
    }

    pub(super) fn record_classifier_clip_drop(&self, reason: ClassifierClipDropReason) {
        record_detection_funnel(self.diagnostics.as_ref(), |funnel| {
            funnel.record_classifier_clip_drop(reason)
        });
    }

    /// The render-only clip payload, or `None` (logged) when it can no
    /// longer bind to its solve or its channels have moved.
    fn cut_event_classifier_clip(
        &self,
        gate_key: &str,
        pending: PendingEventClip,
    ) -> Option<ComputePayload> {
        let PendingEventClip {
            mut template,
            event_window_center_time_ns,
            clip_end_ns,
            clip_seconds,
            ..
        } = pending;
        if !self.recent_event_trigger_solves.repeat_remembered_solve(
            gate_key,
            event_window_center_time_ns,
            &mut template,
        ) {
            debug!(
                gate_key,
                "event classifier clip dropped: its solve left the ledger"
            );
            self.record_classifier_clip_drop(ClassifierClipDropReason::SolveLeftLedger);
            return None;
        }
        if !self.fill_classifier_clip_render(gate_key, &mut template, clip_end_ns, clip_seconds) {
            return None;
        }
        template.classifier_clip_kind = ClassifierClipKind::Event;
        Some(template)
    }

    /// Turns `template` (repeating its solve) into a render of the clip
    /// `clip_seconds` ending at `clip_end_ns`, beamformed with the solve's
    /// layout snapshot; false (logged) when that snapshot no longer indexes
    /// the buffer's channels or no channel covers the clip.
    fn fill_classifier_clip_render(
        &self,
        gate_key: &str,
        template: &mut ComputePayload,
        clip_end_ns: i128,
        clip_seconds: f64,
    ) -> bool {
        let (Some(buffers), Some(current_sensor_ids)) = (
            self.buffers.get(&template.stream_key),
            // The render beamforms with the solve's positions, so the snapshot
            // must still index the buffer's channels (a registry reorder moves them).
            self.buffer_channel_sensor_ids.get(&template.stream_key),
        ) else {
            self.record_classifier_clip_drop(ClassifierClipDropReason::BufferForgotten);
            return false;
        };
        let layout = template.sensor_layout.clone();
        let layout_still_indexes_buffers = layout.sensors.len() <= current_sensor_ids.len()
            && layout
                .sensors
                .iter()
                .zip(current_sensor_ids.iter())
                .all(|(sensor, current_id)| &sensor.sensor_id == current_id);
        if !layout_still_indexes_buffers {
            debug!(
                gate_key,
                "classifier clip dropped: buffer channels were reordered"
            );
            self.record_classifier_clip_drop(ClassifierClipDropReason::ChannelsReordered);
            return false;
        }
        let layout_buffers = &buffers[..layout.sensor_count().min(buffers.len())];
        let mut windows = channel_windows_ending_at(layout_buffers, clip_end_ns, clip_seconds);
        let mut listenable_windows = channel_windows_ending_at_with_gap_concealment(
            layout_buffers,
            clip_end_ns,
            clip_seconds,
        );
        let mut coverage = channel_coverage_ending_at(layout_buffers, clip_end_ns, clip_seconds);
        layout.clear_solve_excluded_channels(&mut windows);
        layout.clear_solve_excluded_channels(&mut listenable_windows);
        layout.clear_solve_excluded_channels(&mut coverage);
        // A partly covered channel would truncate the whole mix to its length.
        let covered_channels =
            eligible_coverage_channels(&coverage, self.config.min_coverage_ratio);
        for channel_index in 0..windows.len() {
            if !covered_channels.contains(&channel_index) {
                windows[channel_index].clear();
                listenable_windows[channel_index].clear();
            }
        }
        let (render_start_ns, render_end_ns) =
            classifier_render_bounds_from_windows(clip_end_ns, &windows, template.sr);
        if render_start_ns.is_none() {
            debug!(gate_key, "classifier clip dropped: no channel covers it");
            self.record_classifier_clip_drop(ClassifierClipDropReason::NoChannelCoverage);
            return false;
        }
        template.classification_windows = windows;
        template.listenable_classification_windows = listenable_windows;
        template.classification_coverage = coverage;
        template.classifier_render_start_ns = render_start_ns;
        template.classifier_render_end_ns = render_end_ns;
        template.run_classifier_render = true;
        // The solve published its own localization_result; the clip's
        // classifier_render carries the same solve.
        template.skip_localization_result = true;
        template.now_ns = system_now_ns();
        true
    }
}

/// Every channel the event solved on holds the clip's end, or the newest
/// channel is a stall budget past it (a member stopped streaming).
fn event_clip_audio_complete(
    pending: &PendingEventClip,
    buffers: &[SensorStreamBuffer],
    stall_budget_ns: i128,
) -> bool {
    let channel_end_ns = |channel_index: usize| {
        buffers
            .get(channel_index)
            .and_then(SensorStreamBuffer::end_time_ns)
    };
    let all_event_channels_cover = pending.event_active_channels.iter().all(|channel_index| {
        channel_end_ns(*channel_index).is_some_and(|end_ns| end_ns >= pending.clip_end_ns)
    });
    let newest_end_ns = (0..buffers.len()).filter_map(channel_end_ns).max();
    all_event_channels_cover
        || newest_end_ns.is_some_and(|end_ns| end_ns >= pending.clip_end_ns + stall_budget_ns)
}

#[cfg(test)]
#[path = "dsp_event_classifier_clip_tests.rs"]
mod dsp_event_classifier_clip_tests;

#[cfg(test)]
#[path = "dsp_event_classifier_clip_bounds_parity_tests.rs"]
mod dsp_event_classifier_clip_bounds_parity_tests;
