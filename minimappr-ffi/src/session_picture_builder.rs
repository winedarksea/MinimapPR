//! The event-log mirror folded into session state (no device-local
//! clocks): members, layouts, clock models, entities, bearings, detections
//! and calls. A rewritten log tail (new host term) rebuilds from scratch.

use std::collections::{BTreeMap, VecDeque};

use minimappr_core::mesh::clock_mapping::NodeClockMapping;
use minimappr_core::mesh::event_log::decode_entry;
use minimappr_core::mesh::regionally_uncertain_labels::RegionallyUncertainLabels;
use minimappr_core::protocol::detection_messages::{BirdEntityUpdate, CoupleBearingRecord, DetectionEvent, SessionLabelName};
use minimappr_core::protocol::mesh_messages::{EventLogEntry, SessionMemberRecord};
use minimappr_core::protocol::session_messages::{ClockModel, LayoutModel};
use minimappr_core::protocol::wire_codes::{BirdEntityState, SpeciesScore};
use minimappr_core::protocol::{FieldMessage, NodeId};

use super::calls::{PictureCallAggregate, PictureDetectionEntry};
use super::entities::PictureEntityEntry;
use super::SessionPictureLimits;
use crate::mesh_device_classification::FieldSpeciesScore;

/// A node's logged clock model: its mapping onto its island's reference.
#[derive(Debug, Clone)]
pub(super) struct PictureNodeClock {
    pub(super) mapping: NodeClockMapping,
    pub(super) reference_node: NodeId,
    pub(super) island_id: u32,
}

impl PictureNodeClock {
    /// Whether a reference time logged in `island_id` under `logged_epoch`
    /// is still on this clock's reference.
    pub(super) fn holds_logged_frame(&self, island_id: u32, logged_epoch: Option<u32>) -> bool {
        self.island_id == island_id && Some(self.mapping.clock_epoch) == logged_epoch
    }
}

#[derive(Debug, Default)]
pub(crate) struct SessionPictureBuilder {
    pub(super) limits: SessionPictureLimits,
    pub(crate) regionally_uncertain_labels: RegionallyUncertainLabels,
    /// Entries read for marks and settings; never fewer than are folded.
    observed_entries: usize,
    /// Sequence and host term of the last of them.
    last_observed: Option<(u64, u32)>,
    consumed_entries: usize,
    pub(super) members: BTreeMap<NodeId, SessionMemberRecord>,
    pub(super) layouts: BTreeMap<u32, LayoutModel>,
    /// Each node's mapping from the latest clock model listing it.
    pub(super) clocks: BTreeMap<NodeId, PictureNodeClock>,
    /// Latest clock model per island: a node it no longer lists has lost sync.
    pub(super) clock_models: BTreeMap<u32, ClockModel>,
    /// Latest clock epoch per island, as the log stood when each entry applied.
    pub(super) island_clock_epochs: BTreeMap<u32, u32>,
    pub(super) entities: BTreeMap<u64, PictureEntityEntry>,
    pub(super) couple_bearings: VecDeque<(u64, CoupleBearingRecord, Option<u32>)>,
    pub(super) detections: VecDeque<PictureDetectionEntry>,
    pub(super) calls: VecDeque<PictureCallAggregate>,
    /// Host-logged label names by label id (kind 37; one per label).
    pub(super) label_names: BTreeMap<u32, SessionLabelName>,
}

pub(super) fn species_list(scores: &[SpeciesScore]) -> Vec<FieldSpeciesScore> {
    let mut list: Vec<FieldSpeciesScore> = scores.iter().map(|species| FieldSpeciesScore { label_id: species.label_id, score: species.score }).collect();
    list.sort_by(|a, b| b.score.total_cmp(&a.score));
    list
}

pub(super) fn push_capped<T>(queue: &mut VecDeque<T>, item: T, capacity: usize) {
    queue.push_back(item);
    while queue.len() > capacity {
        queue.pop_front();
    }
}

/// Drops the oldest items of one kind until at most `capacity` are left.
pub(super) fn drop_oldest_above<T>(queue: &mut VecDeque<T>, capacity: usize, is_of_kind: impl Fn(&T) -> bool) {
    let mut excess = queue.iter().filter(|item| is_of_kind(item)).count().saturating_sub(capacity);
    queue.retain(|item| {
        let drops = excess > 0 && is_of_kind(item);
        excess -= usize::from(drops);
        !drops
    });
}

impl SessionPictureBuilder {
    /// Folds the log again when the labels change: what was dropped before
    /// they were known comes back, so a phone that learned them late shows
    /// the same calls as the others.
    pub fn set_regionally_uncertain_labels(&mut self, own_labels: RegionallyUncertainLabels) {
        let labels = self.regionally_uncertain_labels.with_own_labels_of(own_labels);
        if labels != self.regionally_uncertain_labels {
            self.regionally_uncertain_labels = labels;
            self.forget_folded_entries();
        }
    }

    fn forget_folded_entries(&mut self) {
        *self = Self {
            limits: self.limits.clone(),
            regionally_uncertain_labels: self.regionally_uncertain_labels.clone(),
            observed_entries: self.observed_entries,
            last_observed: self.last_observed,
            ..Self::default()
        };
    }

    /// Folds the whole log at once. Only where nobody waits for the lock.
    #[cfg(test)]
    pub fn absorb(&mut self, entries: &[EventLogEntry]) {
        while !self.absorb_slice(entries) {}
    }

    /// Reads on in the log for at most `entries_read_per_slice` entries; true
    /// once all of it is folded. The caller lets go of the device lock between
    /// two slices: a night's log takes longer to fold than capture can wait.
    pub fn absorb_slice(&mut self, entries: &[EventLogEntry]) -> bool {
        let tail_rewritten = self.last_observed.is_some_and(|(sequence, term)| {
            entries.get(self.observed_entries - 1).is_none_or(|entry| entry.sequence != sequence || entry.host_term != term)
        });
        if tail_rewritten {
            self.forget_folded_entries();
            self.observed_entries = 0;
            self.last_observed = None;
        }
        let slice_length = self.limits.entries_read_per_slice.max(1);
        // Marks first: a call reported before its species was marked is folded with the mark too.
        if self.observed_entries < entries.len() {
            let start = self.observed_entries;
            let end = entries.len().min(start + slice_length);
            let messages: Vec<_> = entries[start..end].iter().map(decode_entry).collect();
            let mut marks_changed = false;
            for message in messages.iter().flatten() {
                marks_changed |= self.regionally_uncertain_labels.observe_logged_record(message);
            }
            if marks_changed && self.consumed_entries > 0 {
                self.forget_folded_entries();
            }
            self.observed_entries = end;
            self.last_observed = entries[start..end].last().map(|entry| (entry.sequence, entry.host_term));
            // The usual poll: a few new entries, already decoded.
            if end == entries.len() && self.consumed_entries == start {
                self.fold(&entries[start..end], messages);
                return true;
            }
            return false;
        }
        let start = self.consumed_entries;
        let end = entries.len().min(start + slice_length);
        self.fold(&entries[start..end], entries[start..end].iter().map(decode_entry).collect());
        end == entries.len()
    }

    fn fold(&mut self, entries: &[EventLogEntry], messages: Vec<Option<FieldMessage>>) {
        for (entry, message) in entries.iter().zip(messages) {
            if let Some(message) = message {
                self.apply(entry.sequence, message);
            }
        }
        self.consumed_entries += entries.len();
    }

    fn apply(&mut self, sequence: u64, message: FieldMessage) {
        match message {
            FieldMessage::SessionMemberRecord(record) => {
                self.members.insert(record.node_id, record);
            }
            FieldMessage::LayoutModel(layout) => {
                self.layouts.insert(layout.island_id, layout);
            }
            FieldMessage::ClockModel(model) => self.apply_clock_model(model),
            FieldMessage::BirdEntityUpdate(update) => self.apply_entity_update(update),
            FieldMessage::CoupleBearing(record) => {
                let logged_epoch = self.island_clock_epochs.get(&record.island_id).copied();
                push_capped(&mut self.couple_bearings, (sequence, record, logged_epoch), self.limits.recent_couple_bearing_capacity);
            }
            FieldMessage::DetectionEvent(detection) => self.push_detection(sequence, detection),
            FieldMessage::QueuedDetectionUpload(upload) => {
                for detection in upload.detections {
                    self.push_detection(sequence, detection);
                }
            }
            FieldMessage::CallMembership(membership) => self.apply_call_membership(membership),
            FieldMessage::SessionLabelName(name) => {
                self.label_names.entry(name.label_id).or_insert(name);
            }
            _ => {}
        }
    }

    fn apply_entity_update(&mut self, update: BirdEntityUpdate) {
        self.attribute_call_sources(&update);
        if update.state == BirdEntityState::Expired {
            self.entities.remove(&update.bird_entity_id);
        } else {
            let logged_epoch = self.island_clock_epochs.get(&update.island_id).copied();
            let entry = PictureEntityEntry::following(self.entities.get(&update.bird_entity_id), update, logged_epoch);
            self.entities.insert(entry.update.bird_entity_id, entry);
        }
    }

    fn push_detection(&mut self, event_log_sequence: u64, detection: DetectionEvent) {
        let entry = PictureDetectionEntry { event_log_sequence, detection, call_id: None };
        self.detections.push_back(entry);
        let is_uncertain = |entry: &PictureDetectionEntry| self.regionally_uncertain_labels.is_uncertain(&entry.detection.species_scores);
        drop_oldest_above(&mut self.detections, self.limits.recent_uncertain_detection_capacity, is_uncertain);
        drop_oldest_above(&mut self.detections, self.limits.recent_detection_capacity, |entry| !is_uncertain(entry));
    }

    fn apply_clock_model(&mut self, model: ClockModel) {
        self.island_clock_epochs.insert(model.island_id, model.clock_epoch);
        let node_clock = |mapping| PictureNodeClock { mapping, reference_node: model.reference_node_id, island_id: model.island_id };
        self.clocks.insert(model.reference_node_id, node_clock(NodeClockMapping::identity(model.clock_epoch, 0.0)));
        for estimate in &model.node_clocks {
            self.clocks.insert(estimate.node_id, node_clock(NodeClockMapping::from_wire(model.clock_epoch, estimate)));
        }
        self.clock_models.insert(model.island_id, model);
    }
}
