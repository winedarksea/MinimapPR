//! Host: a two-clip call's couple cone goes into the event log right after
//! the call's entity update, so every mirror (and the phones' session
//! pictures) carries it with the entity it bound to.

use crate::protocol::FieldMessage;

use super::call_pipeline::LocalizedCallRecord;
use super::host_state_machine::FieldHostStateMachine;

impl FieldHostStateMachine {
    /// Log the record's couple bearing, if any. Binding is the entity
    /// layer's own: the unlocalized call was absorbed by species (and node
    /// distance) within `BirdEntityConfig::absorption_window_seconds`, or
    /// started a heard-nearby entity.
    pub(super) fn log_couple_bearing(&mut self, record: &LocalizedCallRecord) {
        let Some(estimate) = &record.couple_bearing else { return };
        let bird_entity_id = if self.config.entity_tracking.enabled {
            self.entities.call_outcomes.iter().rev().find(|outcome| outcome.call_id == record.call_id).and_then(|outcome| outcome.bird_entity_id)
        } else {
            // One entity per call: `entity_update_for` just assigned this id.
            Some(self.next_bird_entity_id)
        };
        let wire = estimate.wire_record(record.call_id, record.island_id, record.centre_reference_s, &record.species_belief, bird_entity_id);
        self.append(&FieldMessage::CoupleBearing(wire));
    }
}
