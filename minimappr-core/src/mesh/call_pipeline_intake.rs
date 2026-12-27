//! Call pipeline intake: a logged detection → the event matcher → its call's
//! membership record, and for a call that just became localizable, the
//! readiness queries that start its clip fetch.
//!
//! Clip span: a call with an onset (its earliest member anchor) is fetched
//! over [onset − `clip_pre_onset_s`, onset + `clip_post_onset_s`] plus the
//! island delay margin each side, so the leading edge is in the clip. The
//! pipeline carries that span as centre ± half-window (the form alignment,
//! readiness and the localizers already take). A call with no onset keeps
//! its window centre with the same span length. The span is fixed when the
//! call opens (see the merge arm of `on_detection`); the logged call onset
//! still follows the earliest member anchor.
//!
//! A call promoted by faint-call agreement is charged to the route's own
//! per-island clip budget when it opens (on top of the main budget charged
//! at clip request); short of it, the call goes back to listed-only.

use std::collections::BTreeMap;

use crate::protocol::detection_messages::{CallMembership, DetectionEvent, ReadinessQuery};
use crate::protocol::wire_codes::{FrequencyBandHz, SpeciesScore};
use crate::protocol::FieldMessage;

use super::super::config::DEVICE_SAMPLE_RATE_HZ;
use super::super::couple_bearing::reference_seconds_to_ns;
use super::super::event_matcher::{merge_species, top_label_id, CallWindow, DetectionToMatch, MatchDecision};
use super::super::clip_budget::IslandClipBudget;
use super::super::{MeshMilliseconds, MessageRecipient, OutboundMessage};
use super::{island_aperture_m, CallContext, CallPipeline, LocalizedCallRecord, PendingCall, PendingStage, READINESS_RETRY_FRACTION_DIVISOR};

/// What the host does with one logged detection.
#[derive(Debug, Clone, PartialEq)]
pub struct DetectionIntake {
    /// Readiness queries when the detection made a call localizable.
    pub messages: Vec<OutboundMessage>,
    /// The call the detection joined, for the event log.
    pub membership: CallMembership,
}

/// Where a call's shared clip sits on the island reference clock.
#[derive(Debug, Clone, Copy, PartialEq)]
struct CallClipSpan {
    call_onset_reference_s: Option<f64>,
    centre_reference_s: f64,
    half_window_s: f64,
}

fn clip_span(call: &CallWindow, island_delay_margin_s: f64, ctx: &CallContext<'_>) -> CallClipSpan {
    let config = &ctx.config.clip_fetch;
    let call_onset_reference_s = call.onset_reference_s();
    let Some(onset_s) = call_onset_reference_s else {
        return CallClipSpan { call_onset_reference_s, centre_reference_s: call.centre_reference_s, half_window_s: call.half_window_s };
    };
    CallClipSpan {
        call_onset_reference_s,
        centre_reference_s: onset_s + (config.clip_post_onset_s - config.clip_pre_onset_s) / 2.0,
        half_window_s: (config.clip_pre_onset_s + config.clip_post_onset_s) / 2.0 + island_delay_margin_s,
    }
}

/// How long to hold the readiness queries so every phone has captured the
/// whole clip. The window that opened the call was wholly captured when it
/// was cut; an anchor late in it (a call's trigger adopted into a window a
/// chirp round opened) puts the onset-centred clip's end beyond that, and a
/// query sent at once is answered "not buffered" (FFI couple test: 2 of 3
/// calls lost their bearing). Shrinking the clip instead left too little
/// audio for onset detection, so the fetch waits.
fn capture_wait_ms(span: &CallClipSpan, opening_window_end_reference_s: f64) -> MeshMilliseconds {
    const MILLISECONDS_PER_SECOND: f64 = 1_000.0;
    let clip_end_reference_s = span.centre_reference_s + span.half_window_s;
    ((clip_end_reference_s - opening_window_end_reference_s).max(0.0) * MILLISECONDS_PER_SECOND).ceil() as MeshMilliseconds
}

impl CallPipeline {
    /// Learns a species' mark before the detection is placed. A report that
    /// came without it may have opened the call already: that call becomes a
    /// listed-only one, so the marked report still joins it.
    pub fn observe_mark(&mut self, detection: &DetectionEvent) {
        if self.regionally_uncertain_labels.observe_mark(detection) {
            let labels = &self.regionally_uncertain_labels;
            self.matcher.list_only_calls_where_every_member(|member| labels.is_uncertain(&member.species_scores));
        }
    }

    /// A detection the host just logged: which call it joins, and the
    /// readiness queries if that call is now to be localized.
    pub fn on_detection(&mut self, detection: &DetectionEvent, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) -> DetectionIntake {
        let top_label = top_label_id(&detection.species_scores);
        let membership = |call_id, island_id, call: Option<&CallWindow>| CallMembership {
            call_id,
            island_id,
            anchor_reference_time_ns: call.and_then(CallWindow::onset_reference_s).map(reference_seconds_to_ns),
            member_node_id: detection.node_id,
            member_local_sequence: detection.local_sequence,
            top_label_id: top_label,
            localizable: call.is_some_and(|call| call.localizable),
        };
        let (Some(island), Some(mapping)) = (ctx.engine.island_of(detection.node_id), ctx.engine.clock_mapping(detection.node_id)) else {
            // No island clock to place it on: listed as its own call.
            self.counters.detections_without_island_clock += 1;
            let call_id = self.matcher.allocate_call_id();
            return DetectionIntake { messages: Vec::new(), membership: membership(call_id, None, None) };
        };
        let config = &ctx.config.clip_fetch;
        let island_id = island.island_id;
        let island_delay_s = island_aperture_m(ctx, island_id) / ctx.config.island_sync.sound_speed_mps;
        let reference_s_of = |device_sample_index: u64| mapping.reference_seconds_from_node_sample(device_sample_index as f64);
        let window_centre_sample = detection.window_first_device_sample_index as f64 + detection.window_sample_count as f64 / 2.0;
        let onset_reference_s: Vec<f64> = detection.onset_device_sample_indices.iter().flatten().copied().map(reference_s_of).collect();
        let candidate = DetectionToMatch {
            island_id,
            node_id: detection.node_id,
            classifier_model_id: detection.classifier_model_id,
            centre_reference_s: mapping.reference_seconds_from_node_sample(window_centre_sample),
            half_window_s: (config.clip_pre_onset_s + config.clip_post_onset_s) / 2.0 + island_delay_s + config.inter_node_delay_margin_s,
            species_scores: &detection.species_scores,
            anchor_reference_s: detection.anchor_onset_device_sample_index.map(reference_s_of),
            onset_reference_s: &onset_reference_s,
            island_delay_s,
            listed_only: self.regionally_uncertain_labels.is_uncertain(&detection.species_scores),
        };
        let mut decision = self.matcher.decide(&candidate, &ctx.config.matcher);
        let call_id = decision.call_id();
        if matches!(decision, MatchDecision::PromotedByAgreement { .. }) && !self.take_agreement_clip_budget(island_id, detection.node_id, ctx, now_ms) {
            self.matcher.withdraw_agreement(call_id);
            self.counters.agreed_calls_skipped_for_clip_budget += 1;
            decision = MatchDecision::MergedInto { call_id };
        }
        let call = self.matcher.call(call_id).cloned().expect("the matcher just placed the detection in this call");
        let span = clip_span(&call, island_delay_s + config.inter_node_delay_margin_s, ctx);
        let window_end_sample = detection.window_first_device_sample_index as f64 + detection.window_sample_count as f64;
        let wait_ms = capture_wait_ms(&span, mapping.reference_seconds_from_node_sample(window_end_sample));
        let messages = match decision {
            MatchDecision::NewUnlocalizableCall { .. } => {
                self.counters.weak_calls_listed += 1;
                Vec::new()
            }
            MatchDecision::MergedInto { .. } | MatchDecision::SameNodeDuplicateOf { .. } => {
                // A call already localized keeps its record: a late merge
                // only adds its membership to the log.
                if let Some(pending) = self.pending.iter_mut().find(|pending| pending.call_id == call_id) {
                    merge_species(&mut pending.species_belief, &detection.species_scores);
                    // The clip stays where the call opened it, even when a
                    // later member's anchor is earlier: moving it after the
                    // readiness queries went out cost rendered-audio
                    // `countersinging_pair` 4 of its 5 passing seeds
                    // (docs/field_mode_progress/app_round2_A.md).
                    pending.detections.push((detection.node_id, detection.local_sequence));
                }
                self.counters.detections_merged_into_calls += 1;
                if matches!(decision, MatchDecision::SameNodeDuplicateOf { .. }) {
                    self.counters.same_node_duplicate_detections_folded += 1;
                }
                Vec::new()
            }
            MatchDecision::NewCall { .. } | MatchDecision::PromotedToLocalizable { .. } | MatchDecision::PromotedByAgreement { .. } => {
                match decision {
                    MatchDecision::PromotedToLocalizable { .. } => self.counters.weak_calls_promoted += 1,
                    MatchDecision::PromotedByAgreement { .. } => self.counters.weak_calls_promoted_by_agreement += 1,
                    _ => {}
                }
                // An agreed call starts from its agreeing members' merged
                // scores; any other from the opening detection's.
                let initial_belief = if matches!(decision, MatchDecision::PromotedByAgreement { .. }) { call.agreed_species_belief.clone() } else { detection.species_scores.clone() };
                self.open_localizable_call(call_id, island_id, island.tracker_epoch, span, wait_ms, initial_belief, detection, ctx, now_ms)
            }
        };
        DetectionIntake { messages, membership: membership(call_id, Some(island_id), Some(&call)) }
    }

    /// Charge an agreed call's clips (at most the readiness cap, the
    /// route's burst, and every present phone in the detecting phone's clock
    /// domain) to the
    /// agreement route's budget. False when the budget is short.
    fn take_agreement_clip_budget(&mut self, island_id: u32, detecting_node: crate::protocol::NodeId, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) -> bool {
        if !ctx.clip_fetch_enabled {
            return true;
        }
        let route = &ctx.config.matcher.faint_call_agreement;
        let peers_in_domain = ctx.present.iter().filter(|node| **node != detecting_node && ctx.engine.share_clock_domain(**node, detecting_node)).count();
        // Capped at the burst too, so a readiness cap above the burst
        // cannot leave the route refusing every call forever.
        let expected_clips = (peers_in_domain + 1).min(ctx.config.clip_fetch.readiness_clip_cap).min(route.clip_budget_burst.floor() as usize);
        let budget = self
            .agreement_budgets
            .entry(island_id)
            .or_insert_with(|| IslandClipBudget::new(route.clip_budget_burst, route.clip_budget_refill_per_s, now_ms));
        // A burst under one clip leaves the route nothing to spend.
        if expected_clips == 0 || budget.available(now_ms) < expected_clips {
            return false;
        }
        budget.take(expected_clips, now_ms);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn open_localizable_call(
        &mut self,
        call_id: u64,
        island_id: u32,
        island_epoch: u64,
        span: CallClipSpan,
        capture_wait_ms: MeshMilliseconds,
        initial_species_belief: Vec<SpeciesScore>,
        detection: &DetectionEvent,
        ctx: &CallContext<'_>,
        now_ms: MeshMilliseconds,
    ) -> Vec<OutboundMessage> {
        let config = &ctx.config.clip_fetch;
        let species_belief = initial_species_belief;
        if !ctx.clip_fetch_enabled {
            self.counters.calls_without_clip_fetch += 1;
            self.completed.push(LocalizedCallRecord {
                call_id,
                island_id,
                completed_ms: now_ms,
                received_ms: now_ms,
                centre_reference_s: span.centre_reference_s,
                call_onset_reference_s: span.call_onset_reference_s,
                classifying_node: detection.node_id,
                species_belief,
                failure: Some("clip fetch disabled on this transport".to_string()),
                ..LocalizedCallRecord::default()
            });
            return Vec::new();
        }
        let band = detection.stage1_active_band.unwrap_or(FrequencyBandHz {
            low_hz: config.default_query_band_hz[0],
            high_hz: config.default_query_band_hz[1],
        });
        let mut call = PendingCall {
            call_id,
            island_id,
            island_epoch,
            classifying_node: detection.node_id,
            centre_reference_s: span.centre_reference_s,
            call_onset_reference_s: span.call_onset_reference_s,
            half_window_s: span.half_window_s,
            received_ms: now_ms,
            species_belief,
            detections: vec![(detection.node_id, detection.local_sequence)],
            call_band: band,
            held_for_clock_model: false,
            stage: PendingStage::AwaitingCapture { release_at_ms: now_ms + capture_wait_ms },
        };
        // Calls in a deferred solve still hold clips and a record, so they
        // count. The oldest pending call makes room; when solving calls hold
        // the whole capacity, nothing pending can, so the new call is dropped.
        if self.matcher_held_call_count() >= ctx.config.matcher.pending_call_capacity {
            self.counters.calls_dropped_backpressure += 1;
            let Some(dropped) = self.pending.pop_front() else {
                self.completed.push(LocalizedCallRecord::abandoned(&call, now_ms, "dropped new call: solving calls hold the capacity"));
                return Vec::new();
            };
            self.completed.push(LocalizedCallRecord::abandoned(&dropped, now_ms, "dropped oldest pending call"));
        }
        let messages = if capture_wait_ms == 0 { self.start_readiness(&mut call, ctx, now_ms) } else { Vec::new() };
        self.pending.push_back(call);
        messages
    }

    /// Query every peer in the classifying node's clock domain about the
    /// call's clip span; the call then awaits their answers.
    pub(super) fn start_readiness(&mut self, call: &mut PendingCall, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) -> Vec<OutboundMessage> {
        let config = &ctx.config.clip_fetch;
        let mut queries = BTreeMap::new();
        let mut messages = Vec::new();
        for node in ctx.present.iter().copied() {
            if node == call.classifying_node || !ctx.engine.share_clock_domain(node, call.classifying_node) {
                continue;
            }
            let Some(node_mapping) = ctx.engine.clock_mapping(node) else { continue };
            let query_id = self.allocate_message_id();
            let query = ReadinessQuery {
                query_id,
                target_node_id: node,
                centre_device_sample_index: node_mapping.node_sample_index_from_reference_seconds(call.centre_reference_s),
                half_window_samples: (call.half_window_s * DEVICE_SAMPLE_RATE_HZ) as u32,
                band: call.call_band,
            };
            queries.insert(node, query.clone());
            self.counters.readiness_queries_sent += 1;
            messages.push(OutboundMessage::control(MessageRecipient::Node(node), FieldMessage::ReadinessQuery(query)));
        }
        call.stage = PendingStage::AwaitingReadiness {
            deadline_ms: now_ms + config.readiness_answer_timeout_ms,
            retry_at_ms: Some(now_ms + config.readiness_answer_timeout_ms / READINESS_RETRY_FRACTION_DIVISOR),
            queries,
            answers: BTreeMap::new(),
        };
        messages
    }
}

#[cfg(test)]
#[path = "call_pipeline_intake_tests.rs"]
mod agreement_tests;

#[cfg(test)]
mod tests {
    use super::super::clock_model_tests::{context, engine_after_one_round, node, pipeline_with_clips_in, RECEIVED_MS};
    use super::*;
    use crate::mesh::call_solve::CallSolveExecution;
    use crate::mesh::config::MeshConfig;
    use crate::mesh::host_membership::SessionMembership;

    #[test]
    fn solving_calls_holding_the_capacity_drop_the_new_call_not_overrun_the_cap() {
        let mut config = MeshConfig::default();
        config.matcher.pending_call_capacity = 1;
        let engine = engine_after_one_round(&config);
        let membership = SessionMembership::default();
        let ctx = context(&engine, &membership, &config);
        let mut pipeline = pipeline_with_clips_in();
        // The fixture call goes to a deferred solve: it holds the one slot, nothing is pending.
        pipeline.tick_with_solver(&ctx, CallSolveExecution::Deferred, RECEIVED_MS + config.clip_fetch.clock_hold_maximum_wait_ms);
        assert_eq!(pipeline.take_planned_solves().len(), 1);
        assert!(pipeline.pending.is_empty());
        let detection = DetectionEvent {
            node_id: node(1),
            local_sequence: 9,
            window_first_device_sample_index: 0,
            window_sample_count: 48_000,
            classifier_model_id: 0,
            species_scores: Vec::new(),
            stage1_contrast_db: 6.0,
            stage1_active_band: None,
            anchor_onset_device_sample_index: None,
            onset_device_sample_indices: None,
            regionally_unlikely_in: None,
        };
        let span = CallClipSpan { call_onset_reference_s: None, centre_reference_s: 200.0, half_window_s: 0.8 };
        let messages = pipeline.open_localizable_call(8, 1, 1, span, 0, Vec::new(), &detection, &ctx, RECEIVED_MS);
        assert!(messages.is_empty());
        assert_eq!(pipeline.matcher_held_call_count(), 1, "the cap holds");
        assert_eq!(pipeline.counters.calls_dropped_backpressure, 1);
        let dropped = pipeline.completed.last().expect("the new call is completed as dropped");
        assert_eq!(dropped.call_id, 8);
        assert!(dropped.failure.as_deref().is_some_and(|failure| failure.starts_with("dropped new call")));
    }

    #[test]
    fn readiness_waits_only_for_a_clip_ending_after_the_opening_window() {
        // Clip [onset − 0.35, onset + 1.35] about an onset at 27.0 s.
        let span = CallClipSpan { call_onset_reference_s: Some(27.0), centre_reference_s: 27.5, half_window_s: 0.85 };
        assert_eq!(capture_wait_ms(&span, 29.0), 0, "an early anchor: the window already holds the clip");
        let wait_ms = capture_wait_ms(&span, 27.9);
        assert!((450..=451).contains(&wait_ms), "an anchor late in its window waits for the clip's end (0.45 s, rounded up): {wait_ms}");
    }
}
