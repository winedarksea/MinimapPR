//! The pipeline's side of a call solve: plan a job from a call's settled
//! clips (with host state at hand), and apply its outcome only if every
//! clip's clock epoch, the island layout and its map anchor still match
//! what the job was planned against. A changed clock re-maps the clips: the
//! result is discarded and counted. A new layout, anchor refit or chirality
//! cue only moves the frame positions were given in, and a chirp round
//! triggered by the same detection often lands mid-solve, so the call is
//! re-planned against the current frame and solved once more; a second
//! change discards it.

use crate::protocol::NodeId;

use super::super::couple_bearing::{couple_bearing_from_measurement, COUPLE_NODE_COUNT};
use super::super::call_solve::{run_call_solve, CallSolveExecution, CallSolveJob, CallSolveKind, CallSolveOutcome, CallSolveResult};
use super::super::MeshMilliseconds;
use super::attribution::needs_remote_attribution;
use super::{walked_at_call, CallContext, CallLocalizationRequest, CallPipeline, ClipLocalizationInput, LocalizedCallRecord, PendingCall, PendingStage};

/// (island id, tracker epoch, layout epoch, anchor generation) of the
/// classifying node's island: what positions, region and chirality rest on.
type SolveFrame = (u32, u64, u32, u32);

/// A call whose solve is out with a solver.
#[derive(Debug, Clone)]
pub(super) struct SolvingCall {
    /// Kept (clips included) so a layout change can re-plan it.
    call: PendingCall,
    record: LocalizedCallRecord,
    solve_frame: Option<SolveFrame>,
    replanned_for_layout: bool,
}

/// What an outcome's host state check found.
enum SolveStaleness {
    Current,
    ClockChanged,
    LayoutChanged,
}

fn solve_frame(ctx: &CallContext<'_>, classifying_node: NodeId) -> Option<SolveFrame> {
    ctx.engine.island_of(classifying_node).map(|island| (island.island_id, island.tracker_epoch, island.layout_epoch, island.anchor_generation))
}

impl CallPipeline {
    /// Settled clips → a solve (inline, or handed out), or a completed
    /// record when too few clips are usable.
    pub(super) fn start_solve(&mut self, index: usize, ctx: &CallContext<'_>, execution: CallSolveExecution<'_>, now_ms: MeshMilliseconds) {
        let Some((solving, job)) = self.plan_solve(index, ctx, now_ms) else { return };
        match execution {
            CallSolveExecution::Inline(localizer) => {
                let outcome = run_call_solve(job, localizer);
                self.apply_solve(solving, outcome, ctx, now_ms);
            }
            CallSolveExecution::Deferred => {
                self.solving.insert(job.call_id(), solving);
                self.planned_solves.push(job);
            }
        }
    }

    /// Jobs planned since the last call, for the host to hand out.
    pub fn take_planned_solves(&mut self) -> Vec<CallSolveJob> {
        std::mem::take(&mut self.planned_solves)
    }

    pub fn solving_call_count(&self) -> usize {
        self.solving.len()
    }

    /// A deferred solve came back. An outcome for no solving call (a
    /// successor host, or one already applied) is counted and dropped.
    pub fn on_call_solved(&mut self, outcome: CallSolveOutcome, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) {
        match self.solving.remove(&outcome.job.call_id()) {
            Some(solving) => self.apply_solve(solving, outcome, ctx, now_ms),
            None => self.counters.solve_outcomes_without_call += 1,
        }
    }

    fn plan_solve(&mut self, index: usize, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) -> Option<(SolvingCall, CallSolveJob)> {
        let call = self.pending.remove(index).expect("index valid");
        self.plan_call_solve(call, ctx, now_ms)
    }

    fn plan_call_solve(&mut self, mut call: PendingCall, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) -> Option<(SolvingCall, CallSolveJob)> {
        let PendingStage::FetchingClips { requests, received, readiness_excluded_by_cap, .. } = &call.stage else { return None };
        let mut clips = Vec::new();
        let mut stale_nodes = Vec::new();
        for (node, payload) in received {
            let clock_still_valid = ctx.engine.clock_mapping_at(*node, call.centre_reference_s).filter(|mapping| {
                mapping.clock_epoch == requests[node].clock_epoch_at_request && ctx.engine.share_clock_domain(*node, call.classifying_node)
            });
            let Some(mapping) = clock_still_valid else {
                self.counters.stale_clips_discarded += 1;
                stale_nodes.push(*node);
                continue;
            };
            let walked = walked_at_call(payload, ctx.config.clip_fetch.walking_linear_acceleration_threshold_m_per_s2);
            let Some(position) = ctx.engine.node_position_for_solve(*node, call.received_ms, walked, &ctx.config.island_sync) else { continue };
            clips.push(ClipLocalizationInput {
                node_id: *node,
                payload: payload.clone(),
                clock: mapping,
                position,
                walked_at_call: walked,
                island_id: ctx.engine.island_of(*node).map_or(0, |island| island.island_id),
                island_epoch: ctx.engine.island_of(*node).map_or(0, |island| island.tracker_epoch),
                clock_epoch_at_request: requests[node].clock_epoch_at_request,
            });
        }
        let mut record = LocalizedCallRecord::from_call(&call, now_ms, *readiness_excluded_by_cap);
        record.requested_nodes = requests.keys().copied().collect();
        record.clip_nodes = clips.iter().map(|clip| clip.node_id).collect();
        record.walked_nodes = clips.iter().filter(|clip| clip.walked_at_call).map(|clip| clip.node_id).collect();
        record.chirality_confidence = ctx.engine.chirality_confidence(call.classifying_node);
        record.chirality_locked = ctx.engine.chirality_locked(call.classifying_node);
        record.region_context = ctx.engine.region_context(call.classifying_node);
        record.clip_domains = clips
            .iter()
            .map(|clip| (clip.node_id, clip.island_id, clip.island_epoch, clip.clock_epoch_at_request, clip.clock.clock_epoch))
            .collect();
        let request = CallLocalizationRequest {
            call_id: call.call_id,
            island_id: call.island_id,
            classifying_node: call.classifying_node,
            centre_reference_s: call.centre_reference_s,
            half_window_s: call.half_window_s,
            clips,
            chirality_confidence: record.chirality_confidence,
            chirality_locked: record.chirality_locked,
            region_context: record.region_context,
        };
        let minimum_clips_for_fix = ctx.config.clip_fetch.minimum_clips_for_fix;
        let couple_only = ctx.config.couple_bearing.enabled && request.clips.len() == COUPLE_NODE_COUNT && request.clips.len() < minimum_clips_for_fix;
        let kind = if couple_only {
            // No fix from two phones: the call stays unlocalized (it binds to
            // an entity by species) and carries the couple's cone.
            CallSolveKind::CoupleTdoa { call_band: call.call_band, config: ctx.config.couple_bearing.clone() }
        } else if request.clips.len() < minimum_clips_for_fix {
            record.failure = Some(format!("only {} usable clips", request.clips.len()));
            self.counters.calls_abandoned += 1;
            self.completed.push(record);
            return None;
        } else {
            CallSolveKind::SourceClusters { attribution: ctx.config.attribution }
        };
        // A re-plan must neither use nor count a stale clip again.
        if let PendingStage::FetchingClips { received, .. } = &mut call.stage {
            for node in stale_nodes {
                received.remove(&node);
            }
        }
        let solve_frame = solve_frame(ctx, call.classifying_node);
        let solving = SolvingCall { call, record, solve_frame, replanned_for_layout: false };
        Some((solving, CallSolveJob { request, kind }))
    }

    fn solve_staleness(&self, solving: &SolvingCall, request: &CallLocalizationRequest, ctx: &CallContext<'_>) -> SolveStaleness {
        let classifying_node = solving.record.classifying_node;
        let clock_changed = request.clips.iter().any(|clip| {
            ctx.engine.node_clock_epoch(clip.node_id) != clip.clock_epoch_at_request || !ctx.engine.share_clock_domain(clip.node_id, classifying_node)
        });
        if clock_changed {
            SolveStaleness::ClockChanged
        } else if solve_frame(ctx, classifying_node) != solving.solve_frame {
            SolveStaleness::LayoutChanged
        } else {
            SolveStaleness::Current
        }
    }

    fn discard_solve(&mut self, mut record: LocalizedCallRecord, reason: &str) {
        self.counters.calls_abandoned += 1;
        record.failure = Some(reason.to_string());
        self.completed.push(record);
    }

    /// Plan the call again against the current layout and anchor and hand
    /// the job out.
    fn replan_for_layout(&mut self, solving: SolvingCall, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) {
        self.counters.solves_replanned_for_changed_layout += 1;
        let Some((mut replanned, job)) = self.plan_call_solve(solving.call, ctx, now_ms) else { return };
        replanned.replanned_for_layout = true;
        self.solving.insert(job.call_id(), replanned);
        self.planned_solves.push(job);
    }

    fn apply_solve(&mut self, solving: SolvingCall, outcome: CallSolveOutcome, ctx: &CallContext<'_>, now_ms: MeshMilliseconds) {
        match self.solve_staleness(&solving, &outcome.job.request, ctx) {
            SolveStaleness::Current => {}
            SolveStaleness::ClockChanged => {
                self.counters.solves_discarded_for_changed_clock += 1;
                return self.discard_solve(LocalizedCallRecord { completed_ms: now_ms, ..solving.record }, "a clip's clock epoch changed during the solve");
            }
            SolveStaleness::LayoutChanged if !solving.replanned_for_layout => return self.replan_for_layout(solving, ctx, now_ms),
            SolveStaleness::LayoutChanged => {
                self.counters.solves_discarded_for_changed_layout += 1;
                return self.discard_solve(
                    LocalizedCallRecord { completed_ms: now_ms, ..solving.record },
                    "the island layout or map anchor changed during the solve and again during its re-plan",
                );
            }
        }
        let mut record = solving.record;
        record.completed_ms = now_ms;
        match outcome.result {
            CallSolveResult::CoupleTdoa(measurement) => {
                match measurement.and_then(|measurement| couple_bearing_from_measurement(&outcome.job.request, measurement, ctx)) {
                    Ok(estimate) => {
                        self.counters.couple_bearings_estimated += 1;
                        record.couple_bearing = Some(estimate);
                        record.failure = Some("two clips: couple bearing, no fix".to_string());
                    }
                    Err(reason) => {
                        self.counters.couple_bearings_failed += 1;
                        self.counters.calls_abandoned += 1;
                        record.failure = Some(format!("couple bearing failed: {reason}"));
                    }
                }
            }
            CallSolveResult::SourceClusters(Ok(clusters)) if !clusters.is_empty() => {
                self.counters.calls_localized += 1;
                record.fix = Some(clusters[0].fix.clone());
                record.clusters = clusters;
                if needs_remote_attribution(&record, &ctx.config.attribution) {
                    return self.start_remote_attribution(record, outcome.job.receipt().request, ctx, now_ms);
                }
            }
            CallSolveResult::SourceClusters(Ok(_)) => {
                self.counters.calls_abandoned += 1;
                record.failure = Some("no source cluster".to_string());
            }
            CallSolveResult::SourceClusters(Err(reason)) => {
                self.counters.calls_abandoned += 1;
                record.failure = Some(reason);
            }
        }
        self.completed.push(record);
    }
}
