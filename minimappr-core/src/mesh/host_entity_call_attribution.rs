//! Which entity each call source belongs to after a perched-hop revert.
//! The host's own `call_outcomes` change in place; the phones only see the
//! log, so a detach is queued and rides the next `BirdEntityUpdate`
//! (`detached_call_sources`), and a resolution rides the resolving
//! entity's update (`attributed_call_sources`).

use crate::protocol::detection_messages::EntityCallSource;
use crate::wildlife_tracking::perched_relocation::RelocationRevert;

use super::host_entity_tracking::{HostEntityCallOutcome, HostEntityTracking};

fn source_of(call: &HostEntityCallOutcome) -> EntityCallSource {
    EntityCallSource { call_id: call.call_id, cluster_index: u16::try_from(call.cluster_index).unwrap_or(u16::MAX) }
}

impl HostEntityTracking {
    /// A perched hop was undone: the calls the track took since the hop were
    /// another bird's (the split track). They wait for that track's entity.
    /// (The server keeps such rows on the old track: S-fixes open issue.)
    pub(super) fn repoint_reverted_calls(&mut self, island_id: u32, revert: RelocationRevert) {
        for call in self.call_outcomes.iter_mut().filter(|call| {
            call.island_id == island_id && call.track_id == Some(revert.track_id) && call.event_time_ns >= revert.hop_time_ns
        }) {
            call.track_id = Some(revert.split_track_id);
            if call.bird_entity_id.take().is_some() {
                self.pending_detached_call_sources.push(source_of(call));
            }
            call.repointed_by_revert = true;
        }
    }

    /// Returns the resolved sources, so the entity's update re-attributes
    /// them; a detach not yet logged is dropped (the attribution supersedes it).
    pub(super) fn resolve_repointed_calls(&mut self, island_id: u32, track_id: u64, wire_id: u64) -> Vec<EntityCallSource> {
        let mut resolved = Vec::new();
        for call in self.call_outcomes.iter_mut().filter(|call| {
            call.island_id == island_id && call.repointed_by_revert && call.bird_entity_id.is_none() && call.track_id == Some(track_id)
        }) {
            call.bird_entity_id = Some(wire_id);
            resolved.push(source_of(call));
        }
        self.pending_detached_call_sources.retain(|source| !resolved.contains(source));
        resolved
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bird_entity::reporting_decision::EntityReportingAction;

    const ISLAND: u32 = 1;
    const HOP_TIME_NS: i64 = 10_000;

    fn outcome(call_id: u64, event_time_ns: i64) -> HostEntityCallOutcome {
        HostEntityCallOutcome {
            call_id,
            cluster_index: 0,
            island_id: ISLAND,
            bird_entity_id: Some(100),
            action: EntityReportingAction::EnrichExisting,
            change: None,
            track_id: Some(7),
            event_time_ns,
            repointed_by_revert: false,
        }
    }

    fn reverted_tracking() -> HostEntityTracking {
        let mut tracking = HostEntityTracking::default();
        tracking.call_outcomes.extend([outcome(1, HOP_TIME_NS - 1), outcome(2, HOP_TIME_NS + 1)]);
        tracking.repoint_reverted_calls(ISLAND, RelocationRevert { track_id: 7, split_track_id: 8, hop_time_ns: HOP_TIME_NS, reverted_at_ns: HOP_TIME_NS + 5 });
        tracking
    }

    #[test]
    fn a_revert_queues_a_detach_for_the_calls_since_the_hop() {
        let tracking = reverted_tracking();
        assert_eq!(tracking.pending_detached_call_sources, vec![EntityCallSource { call_id: 2, cluster_index: 0 }]);
        assert_eq!(tracking.call_outcomes[0].bird_entity_id, Some(100), "before the hop: still the old bird");
    }

    #[test]
    fn resolving_a_source_drops_its_pending_detach() {
        let mut tracking = reverted_tracking();
        let resolved = tracking.resolve_repointed_calls(ISLAND, 8, 300);
        assert_eq!(resolved, vec![EntityCallSource { call_id: 2, cluster_index: 0 }]);
        assert!(tracking.pending_detached_call_sources.is_empty());
    }
}
