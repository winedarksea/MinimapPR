//! Host call pipeline: detection → event matcher → readiness query to the
//! island → capped, budgeted clip fetch → localization → entity update.
//!
//! Every clip remembers the node's clock epoch at request time; a clip
//! whose node was invalidated (route change, gap, merge) before it is used
//! is discarded and counted, never solved against the new clock model.
//! Late clips are abandoned, not retried. Nothing is dropped silently.

use std::collections::{BTreeMap, VecDeque};

use crate::protocol::detection_messages::{ClipPayload, ClipRequest, ReadinessAnswer, ReadinessQuery};
use crate::protocol::{FieldMessage, NodeId};

use super::call_solve::{CallSolveExecution, CallSolveJob};
use super::clip_budget::IslandClipBudget;
use super::event_matcher::EventMatcher;
use super::regionally_uncertain_labels::RegionallyUncertainLabels;
use super::readiness_selection::{readiness_answer_is_usable, select_clip_nodes, ReadinessCandidate};
use super::{MeshMilliseconds, MessageRecipient, OutboundMessage};

pub use super::call_pipeline_types::*;
pub use intake::DetectionIntake;

#[path = "call_pipeline_intake.rs"]
mod intake;
#[path = "call_pipeline_solve.rs"]
mod solve;
#[path = "call_pipeline_attribution.rs"]
mod attribution;

/// Unanswered readiness queries are re-sent once at timeout / this.
const READINESS_RETRY_FRACTION_DIVISOR: u64 = 2;

#[derive(Debug, Clone, Default)]
pub struct CallPipeline {
    pending: VecDeque<PendingCall>,
    pub matcher: EventMatcher,
    budgets: BTreeMap<u32, IslandClipBudget>,
    /// Faint-call agreement route's own per-island clip budget.
    agreement_budgets: BTreeMap<u32, IslandClipBudget>,
    next_message_id: u32,
    pub completed: Vec<LocalizedCallRecord>,
    pub counters: CallPipelineCounters,
    /// Calls whose deferred solve is out, by call id (`solve`).
    solving: BTreeMap<u64, solve::SolvingCall>,
    /// Deferred solve jobs not yet handed to the host.
    planned_solves: Vec<CallSolveJob>,
    /// Solved calls waiting on phones' rescores, by call id (`attribution`).
    attributing: BTreeMap<u64, attribution::AttributingCall>,
    /// Rescore requests not yet sent (drained by `tick_with_solver` and the host).
    planned_rescore_requests: Vec<OutboundMessage>,
    /// Set by the hosting shell; empty while the session has no region.
    pub regionally_uncertain_labels: RegionallyUncertainLabels,
}

fn island_aperture_m(ctx: &CallContext<'_>, island_id: u32) -> f64 {
    let Some(layout) = ctx.engine.islands.get(&island_id).and_then(|island| island.layout.as_ref()) else {
        return 0.0;
    };
    let positions: Vec<[f64; 3]> = layout.local_positions_m.values().copied().collect();
    let mut widest: f64 = 0.0;
    for (i, a) in positions.iter().enumerate() {
        for b in &positions[i + 1..] {
            widest = widest.max(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt());
        }
    }
    widest
}

fn walked_at_call(payload: &ClipPayload, threshold: f32) -> bool {
    if payload.sensor_frames.is_empty() {
        return false;
    }
    let mean_square: f32 = payload
        .sensor_frames
        .iter()
        .map(|frame| frame.linear_acceleration_m_per_s2.iter().map(|a| a * a).sum::<f32>())
        .sum::<f32>()
        / payload.sensor_frames.len() as f32;
    mean_square.sqrt() > threshold
}

impl CallPipeline {
    /// A successor host numbers readiness queries and clip requests from
    /// here, so a late answer or clip addressed to the dead host's id space
    /// never matches one of its own requests.
    pub fn reserve_message_ids_from(&mut self, first_message_id: u32) {
        self.next_message_id = self.next_message_id.max(first_message_id);
    }

    fn allocate_message_id(&mut self) -> u32 {
        self.next_message_id = self.next_message_id.wrapping_add(1);
        self.next_message_id
    }

    pub fn on_readiness_answer(&mut self, answer: &ReadinessAnswer) {
        self.counters.readiness_answers_received += 1;
        for call in self.pending.iter_mut() {
            if let PendingStage::AwaitingReadiness { queries, answers, .. } = &mut call.stage {
                if queries.get(&answer.node_id).map(|query| query.query_id) == Some(answer.query_id) {
                    answers.insert(answer.node_id, answer.clone());
                    return;
                }
            }
        }
    }

    pub fn on_clip_payload(&mut self, payload: ClipPayload, ctx: &CallContext<'_>) {
        for call in self.pending.iter_mut() {
            if let PendingStage::FetchingClips { requests, received, .. } = &mut call.stage {
                let Some(request) = requests.get(&payload.node_id) else { continue };
                if request.request_id != payload.request_id {
                    continue;
                }
                if ctx.engine.node_clock_epoch(payload.node_id) != request.clock_epoch_at_request {
                    self.counters.stale_clips_discarded += 1;
                } else {
                    self.counters.clips_received += 1;
                    received.insert(payload.node_id, payload);
                }
                return;
            }
        }
        self.counters.late_clips_discarded += 1;
    }

    fn request_clips(&mut self, index: usize, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) -> Vec<OutboundMessage> {
        let config = &ctx.config.clip_fetch;
        let call = &self.pending[index];
        let PendingStage::AwaitingReadiness { answers, .. } = &call.stage else { return Vec::new() };
        let position_of = |node: NodeId| {
            ctx.engine
                .node_position_for_solve(node, call.received_ms, false, &ctx.config.island_sync)
                .map(|estimate| estimate.position_m)
        };
        let classifier = ReadinessCandidate {
            node_id: call.classifying_node,
            in_band_level_over_floor_db: Some(f32::INFINITY),
            position_m: position_of(call.classifying_node),
        };
        let ready: Vec<ReadinessCandidate> = answers
            .values()
            .filter(|a| readiness_answer_is_usable(a))
            .filter(|a| ctx.engine.share_clock_domain(a.node_id, call.classifying_node))
            .map(|a| ReadinessCandidate {
                node_id: a.node_id,
                in_band_level_over_floor_db: a.in_band_level_over_floor_db,
                position_m: position_of(a.node_id),
            })
            .collect();
        self.counters.readiness_not_ready += (answers.len() - ready.len()) as u64;
        let selection = select_clip_nodes(&classifier, &ready, config.readiness_clip_cap, config);
        self.counters.readiness_excluded_by_cap += selection.excluded_by_cap.len() as u64;
        let island_id = call.island_id;
        let budget = self
            .budgets
            .entry(island_id)
            .or_insert_with(|| IslandClipBudget::new(config.island_clip_budget_burst, config.island_clip_budget_refill_per_s, now_ms));
        let wanted = selection.selected.len();
        let required = ctx.config.couple_bearing.minimum_clips_to_fetch(config.minimum_clips_for_fix);
        if wanted < required || budget.available(now_ms) < required {
            let reason = if wanted < required { "too few ready nodes" } else { "island clip budget exhausted" };
            if wanted >= required {
                self.counters.calls_skipped_for_clip_budget += 1;
            }
            let call = self.pending.remove(index).expect("index valid");
            self.completed.push(LocalizedCallRecord::abandoned(&call, now_ms, reason));
            return Vec::new();
        }
        let granted = budget.take(wanted, now_ms);
        self.counters.clips_denied_by_budget += (wanted - granted) as u64;
        let excluded_by_cap = selection.excluded_by_cap.len();
        let (centre, half) = (call.centre_reference_s, call.half_window_s);
        let mut requests = BTreeMap::new();
        let mut messages = Vec::new();
        for node in selection.selected.into_iter().take(granted) {
            let Some(mapping) = ctx.engine.clock_mapping(node) else { continue };
            let request_id = self.allocate_message_id();
            let first = mapping.node_sample_index_from_reference_seconds(centre - half);
            let last = mapping.node_sample_index_from_reference_seconds(centre + half);
            requests.insert(node, RequestedClip { request_id, clock_epoch_at_request: mapping.clock_epoch });
            self.counters.clip_requests_sent += 1;
            messages.push(OutboundMessage::control(
                MessageRecipient::Node(node),
                FieldMessage::ClipRequest(ClipRequest {
                    request_id,
                    target_node_id: node,
                    window_first_device_sample_index: first,
                    window_sample_count: last.saturating_sub(first) as u32,
                    decimation_filter_id: config.decimation_filter_id,
                    abandon_after_milliseconds: config.clip_abandon_after_ms as u32,
                }),
            ));
        }
        let call = &mut self.pending[index];
        call.stage = PendingStage::FetchingClips {
            deadline_ms: now_ms + config.clip_abandon_after_ms,
            requests,
            received: BTreeMap::new(),
            readiness_excluded_by_cap: excluded_by_cap,
        };
        messages
    }

    /// Hold a call whose clips are in while a clip's clock σ at the call
    /// (`clock_mapping_at`) is far above one round's pick σ and no round has
    /// landed after the call. That is a model resting on a single round with
    /// no rate yet, as after a merge or rejoin; solving now extrapolates a
    /// ±100 ppm prior over the time since that round (ms after a minute).
    /// The post-detection round, already scheduled, pins those offsets next
    /// to the call and gives the rate a baseline. The clock σ is honest
    /// either way; this keeps the fix precise too. Bounded in time.
    fn hold_for_clock_model(&mut self, index: usize, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) -> bool {
        let config = &ctx.config.clip_fetch;
        let hold_sigma_s = config.clock_hold_sigma_pick_multiple * ctx.config.island_sync.clock_graph.pick_offset_sigma_s;
        let call = &self.pending[index];
        let PendingStage::FetchingClips { received, .. } = &call.stage else { return false };
        let waiting_on_round = received.keys().any(|node| {
            let no_round_since_call = ctx.engine.last_round_reference_s(*node).is_some_and(|last_s| last_s < call.centre_reference_s);
            no_round_since_call
                && ctx
                    .engine
                    .clock_mapping_at(*node, call.centre_reference_s)
                    .is_some_and(|mapping| mapping.offset_sigma_s > hold_sigma_s)
        });
        if !waiting_on_round {
            return false;
        }
        if !call.held_for_clock_model {
            self.counters.calls_held_for_clock_model += 1;
            self.pending[index].held_for_clock_model = true;
        }
        let expired = now_ms >= self.pending[index].received_ms + config.clock_hold_maximum_wait_ms;
        if expired {
            self.counters.clock_model_waits_expired += 1;
        }
        !expired
    }

    /// Advance timeouts, solving settled calls inline. Returns messages.
    pub fn tick(&mut self, ctx: &CallContext<'_>, localizer: &dyn ClipSetLocalizer, now_ms: MeshMilliseconds) -> Vec<OutboundMessage> {
        self.tick_with_solver(ctx, CallSolveExecution::Inline(localizer), now_ms)
    }

    /// Advance timeouts. A deferred solve leaves its job in
    /// `take_planned_solves`. Returns messages.
    pub fn tick_with_solver(&mut self, ctx: &CallContext<'_>, execution: CallSolveExecution<'_>, now_ms: MeshMilliseconds) -> Vec<OutboundMessage> {
        let mut messages = Vec::new();
        let mut index = 0;
        while index < self.pending.len() {
            let before = self.pending.len();
            match &self.pending[index].stage {
                PendingStage::AwaitingCapture { release_at_ms } => {
                    if now_ms >= *release_at_ms {
                        let mut call = self.pending[index].clone();
                        messages.extend(self.start_readiness(&mut call, ctx, now_ms));
                        self.pending[index] = call;
                    }
                }
                PendingStage::AwaitingReadiness { deadline_ms, queries, answers, retry_at_ms } => {
                    if now_ms >= *deadline_ms || answers.len() == queries.len() {
                        messages.extend(self.request_clips(index, ctx, now_ms));
                    } else if retry_at_ms.is_some_and(|retry| now_ms >= retry) {
                        let unanswered: Vec<ReadinessQuery> = queries
                            .iter()
                            .filter(|(node, _)| !answers.contains_key(node))
                            .map(|(_, query)| query.clone())
                            .collect();
                        if let PendingStage::AwaitingReadiness { retry_at_ms, .. } = &mut self.pending[index].stage {
                            *retry_at_ms = None;
                        }
                        self.counters.readiness_queries_sent += unanswered.len() as u64;
                        messages.extend(unanswered.into_iter().map(|query| {
                            OutboundMessage::control(MessageRecipient::Node(query.target_node_id), FieldMessage::ReadinessQuery(query))
                        }));
                    }
                }
                PendingStage::FetchingClips { deadline_ms, requests, received, .. } => {
                    let clips_settled = now_ms >= *deadline_ms || received.len() == requests.len();
                    if clips_settled && !self.hold_for_clock_model(index, ctx, now_ms) {
                        self.start_solve(index, ctx, execution, now_ms);
                    }
                }
            }
            if self.pending.len() == before {
                index += 1;
            }
        }
        self.finish_remote_attributions(&ctx.config.attribution, now_ms);
        messages.extend(self.take_planned_rescore_requests());
        messages
    }

    /// Calls not yet completed, solving and attributing ones included.
    pub fn pending_call_count(&self) -> usize {
        self.matcher_held_call_count() + self.attributing.len()
    }

    /// Calls the matcher's pending capacity bounds. Calls waiting on
    /// rescores have their own bound (`max_attributing_calls`), so a slow
    /// phone never pushes an unrelated pending call out.
    pub(super) fn matcher_held_call_count(&self) -> usize {
        self.pending.len() + self.solving.len()
    }
}

#[cfg(test)]
#[path = "call_pipeline_clock_model_tests.rs"]
mod clock_model_tests;

#[cfg(test)]
#[path = "call_pipeline_solve_tests.rs"]
mod solve_tests;

#[cfg(test)]
#[path = "call_pipeline_regionally_uncertain_tests.rs"]
mod regionally_uncertain_tests;
