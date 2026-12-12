//! Host: completed calls become entity updates (and couple cones) in the
//! log, whether the call finished in a tick or its deferred solve came back
//! as `HostInput::CallSolved`.

use crate::protocol::FieldMessage;

use super::super::call_pipeline::LocalizedCallRecord;
use super::super::call_solve::CallSolveOutcome;
use super::super::MeshMilliseconds;
use super::{FieldHostStateMachine, HostAction};

impl FieldHostStateMachine {
    /// Log every call record completed since the last publication.
    pub(super) fn publish_completed_calls(&mut self, now_ms: MeshMilliseconds) {
        let fresh: Vec<LocalizedCallRecord> = self.calls.completed[self.published_call_records..].to_vec();
        self.published_call_records = self.calls.completed.len();
        for record in &fresh {
            if self.config.entity_tracking.enabled {
                self.track_entity_for(record, now_ms);
            } else {
                let update = self.entity_update_for(record);
                self.append(&FieldMessage::BirdEntityUpdate(update));
            }
            self.log_couple_bearing(record);
        }
    }

    /// Apply a deferred solve against the host's current clocks and layout
    /// (or re-plan it); log entries go out with the next tick's broadcast.
    pub(super) fn on_call_solved(&mut self, outcome: CallSolveOutcome, now_ms: MeshMilliseconds) -> Vec<HostAction> {
        let present = self.present_nodes(now_ms);
        let mut calls = std::mem::take(&mut self.calls);
        calls.on_call_solved(outcome, &self.call_context(&present), now_ms);
        self.calls = calls;
        self.publish_completed_calls(now_ms);
        // A layout change mid-solve re-plans the call: its new job goes out,
        // as do rescore requests for a multi-source call (package 10).
        let mut actions: Vec<HostAction> = self.calls.take_planned_rescore_requests().into_iter().map(HostAction::Send).collect();
        actions.extend(self.calls.take_planned_solves().into_iter().map(HostAction::SolveCall));
        actions
    }
}
