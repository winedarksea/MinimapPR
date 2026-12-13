//! Node side of the classification rota: the rota in force, the rotas it
//! replaced (still honoured for a short overlap so a re-deal leaves no slot
//! uncovered while phones switch epochs at different times), dropping a rota
//! once this node leaves its island or the host changes, and models that
//! failed to load.

use crate::protocol::mesh_messages::ClassificationRota;
use crate::protocol::session_messages::IslandMembership;

use super::classification_rota::{self, ClassificationDuty};
use super::config::DEVICE_SAMPLE_RATE_HZ;
use super::node_state_machine::FieldNodeStateMachine;

const MILLISECONDS_PER_SECOND: f64 = 1_000.0;

/// A replaced rota and the window starts it still covers.
#[derive(Debug, Clone, PartialEq)]
struct SupersededRota {
    /// `None`: no rota was in force (full duty).
    rota: Option<ClassificationRota>,
    /// Windows starting before this device sample also run its duty.
    honoured_before_window_start_device_sample: u64,
}

#[derive(Debug, Clone, Default)]
pub struct NodeRotaState {
    current: Option<ClassificationRota>,
    superseded: Vec<SupersededRota>,
}

impl NodeRotaState {
    pub fn current(&self) -> Option<&ClassificationRota> {
        self.current.as_ref()
    }

    /// Switch to `next` (normalised: a rota with no clump of this node is no
    /// rota). The replaced one stays honoured for windows starting within
    /// `overlap_samples` of now.
    fn replace(&mut self, next: Option<ClassificationRota>, device_sample_index_now: u64, overlap_samples: u64) {
        if next == self.current {
            return;
        }
        // A window is classified after it ends, so an entry is kept a further
        // overlap past its deadline before it can no longer matter.
        self.superseded
            .retain(|entry| device_sample_index_now < entry.honoured_before_window_start_device_sample.saturating_add(overlap_samples));
        let previous = std::mem::replace(&mut self.current, next);
        self.superseded.push(SupersededRota {
            rota: previous,
            honoured_before_window_start_device_sample: device_sample_index_now.saturating_add(overlap_samples),
        });
    }

    /// Models off duty for this window: off under the current rota and
    /// under every superseded one still honoured for it (union of duty).
    fn off_duty_classifier_model_ids(
        &self,
        own_node: crate::protocol::NodeId,
        own_clock: Option<&super::clock_mapping::NodeClockMapping>,
        window_first_device_sample_index: u64,
    ) -> Vec<u16> {
        let window_start_s = window_first_device_sample_index as f64 / DEVICE_SAMPLE_RATE_HZ;
        let mut off_duty = classification_rota::off_duty_classifier_model_ids(self.current.as_ref(), own_node, own_clock, window_start_s);
        for entry in &self.superseded {
            if window_first_device_sample_index < entry.honoured_before_window_start_device_sample {
                let previously_off = classification_rota::off_duty_classifier_model_ids(entry.rota.as_ref(), own_node, own_clock, window_start_s);
                off_duty.retain(|model| previously_off.contains(model));
            }
        }
        off_duty
    }
}

impl FieldNodeStateMachine {
    fn rota_transition_overlap_samples(&self) -> u64 {
        (self.config.rota.rota_transition_overlap_ms as f64 / MILLISECONDS_PER_SECOND * DEVICE_SAMPLE_RATE_HZ) as u64
    }

    /// A logged rota: adopted when it deals this node a clump, or when it
    /// re-deals (or withdraws) the island this node's rota came from.
    pub(super) fn apply_logged_rota(&mut self, rota: ClassificationRota, device_sample_index_now: u64) {
        let mine = rota.clumps.iter().any(|clump| clump.member_node_ids.contains(&self.node_id));
        let replaces_mine = self.rota.current().is_some_and(|current| current.island_id == rota.island_id);
        if mine || replaces_mine {
            let overlap = self.rota_transition_overlap_samples();
            self.rota.replace(mine.then_some(rota), device_sample_index_now, overlap);
        }
    }

    /// A rota is island-scoped: once this node is listed in another island,
    /// or its rota's island no longer lists it, the rota no longer applies.
    pub(super) fn apply_logged_island_membership(&mut self, island: &IslandMembership, device_sample_index_now: u64) {
        let Some(rota_island_id) = self.rota.current().map(|rota| rota.island_id) else { return };
        let listed = island.member_node_ids.contains(&self.node_id);
        let left_rota_island = (island.island_id == rota_island_id && !listed) || (island.island_id != rota_island_id && listed);
        if left_rota_island {
            let overlap = self.rota_transition_overlap_samples();
            self.rota.replace(None, device_sample_index_now, overlap);
        }
    }

    /// A new host (or a new term of one): the rota came from the old host's
    /// dealer, and a successor starts with nothing published, so it would
    /// never withdraw it. Full duty (after the overlap) until the new host
    /// deals again.
    pub(super) fn drop_rota_for_host_change(&mut self, device_sample_index_now: u64) {
        let overlap = self.rota_transition_overlap_samples();
        self.rota.replace(None, device_sample_index_now, overlap);
    }

    /// Which models run on the window starting at this device sample.
    pub fn classification_duty(&self, window_first_device_sample_index: u64) -> ClassificationDuty {
        let off_duty = self.rota.off_duty_classifier_model_ids(self.node_id, self.own_clock.as_ref(), window_first_device_sample_index);
        let runnable = classification_rota::runnable_duty_model_ids(self.session_settings.as_ref(), &self.available_classifier_model_ids);
        classification_rota::classification_duty(self.mic_only, &runnable, off_duty)
    }

    /// Whether any model runs on the window starting at this device sample.
    pub fn has_classification_duty(&self, window_first_device_sample_index: u64) -> bool {
        self.classification_duty(window_first_device_sample_index).on_duty
    }

    /// A declared model failed to load at runtime: stop counting it as
    /// runnable and tell the host on the next tick (heartbeat), so it re-deals
    /// that model's duty to phones that can run it.
    pub fn mark_classifier_model_unavailable(&mut self, classifier_model_id: u16) {
        let before = self.available_classifier_model_ids.len();
        self.available_classifier_model_ids.retain(|model| *model != classifier_model_id);
        if self.available_classifier_model_ids.len() != before {
            self.force_heartbeat_on_next_tick();
        }
    }
}

#[cfg(test)]
#[path = "node_classification_duty_tests.rs"]
mod tests;
