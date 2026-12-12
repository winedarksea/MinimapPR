//! Calls in the session picture (FFI v5): the host logs a `CallMembership`
//! right after each accepted detection, so every phone folds the same calls
//! from its mirror. A call lists once however many windows and phones heard
//! it; `recent_detections` keeps one entry per window for debugging, each
//! tagged with its call.

use std::collections::{BTreeMap, BTreeSet};

use minimappr_core::protocol::detection_messages::{BirdEntityUpdate, CallMembership, DetectionEvent};

use super::{push_capped, species_list, PictureClocks, SessionPictureBuilder, NANOSECONDS_PER_SECOND};

/// One call as every phone lists it.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldPictureCall {
    pub call_id: u64,
    /// Top label of the call's best-scoring detection (BirdNET V3 CSV row).
    pub label_id: Option<u32>,
    pub best_score: Option<f32>,
    /// Every phone with a detection in the call, ascending.
    pub heard_by_node_ids: Vec<u32>,
    /// Classification windows folded into the call (≥ heard_by count).
    pub detection_count: u32,
    /// Call onset (earliest member anchor) on the island reference clock
    /// and as session time; None for an anchorless call or before the
    /// clock links exist (see the module notes on logged times).
    pub onset_reference_s: Option<f64>,
    pub onset_session_time_ns: Option<i64>,
    /// False while every detection scored below the localize-to-track score.
    pub localizable: bool,
    /// `FieldPictureCoupleBearing.call_id` of the call's couple bearing, if
    /// one is in the picture's recent bearings (at most one per call).
    pub couple_bearing_call_id: Option<u64>,
    /// v8: the bird entity the call fed, when it fed exactly one; None
    /// before the host tracked it, or when its sources went to different
    /// birds (see `bird_entity_ids`). The Live join key, not the label.
    #[uniffi(default = None)]
    pub bird_entity_id: Option<u64>,
    /// v8: every entity the call's sources fed, distinct, in source order.
    #[uniffi(default = [])]
    pub bird_entity_ids: Vec<u64>,
}

/// One detection in `recent_detections`, with the call the host put it in.
#[derive(Debug, Clone)]
pub(super) struct PictureDetectionEntry {
    pub event_log_sequence: u64,
    pub detection: DetectionEvent,
    pub call_id: Option<u64>,
}

/// A call folded from its memberships.
#[derive(Debug, Clone)]
pub(super) struct PictureCallAggregate {
    pub(super) call_id: u64,
    pub(super) island_id: Option<u32>,
    pub(super) onset_reference_s: Option<f64>,
    /// Island clock epoch current when the onset was logged.
    pub(super) onset_logged_epoch: Option<u32>,
    pub(super) label_id: Option<u32>,
    pub(super) best_score: Option<f32>,
    pub(super) heard_by: BTreeSet<u32>,
    pub(super) detection_count: u32,
    pub(super) localizable: bool,
    /// Entity per source (cluster index), as the latest update naming it said.
    pub(super) entity_by_source: BTreeMap<u16, u64>,
}

impl PictureCallAggregate {
    pub(super) fn bird_entity_ids(&self) -> Vec<u64> {
        let mut distinct = Vec::new();
        for entity in self.entity_by_source.values() {
            if !distinct.contains(entity) {
                distinct.push(*entity);
            }
        }
        distinct
    }

    /// The entity when the call fed exactly one.
    pub(super) fn sole_bird_entity_id(&self) -> Option<u64> {
        match self.bird_entity_ids().as_slice() {
            [only] => Some(*only),
            _ => None,
        }
    }
}

impl SessionPictureBuilder {
    pub(super) fn apply_call_membership(&mut self, membership: CallMembership) {
        // The detection was logged just before its membership, so it is
        // still in the recent list unless the list was cut very small.
        let member_score = self
            .detections
            .iter_mut()
            .rev()
            .find(|entry| entry.detection.node_id == membership.member_node_id && entry.detection.local_sequence == membership.member_local_sequence)
            .and_then(|entry| {
                entry.call_id = Some(membership.call_id);
                species_list(&entry.detection.species_scores).first().map(|top| top.score)
            });
        let logged_epoch = membership.island_id.and_then(|island_id| self.island_clock_epochs.get(&island_id).copied());
        if !self.calls.iter().any(|call| call.call_id == membership.call_id) {
            let fresh = PictureCallAggregate {
                call_id: membership.call_id,
                island_id: membership.island_id,
                onset_reference_s: None,
                onset_logged_epoch: None,
                label_id: None,
                best_score: None,
                heard_by: BTreeSet::new(),
                detection_count: 0,
                localizable: false,
                entity_by_source: BTreeMap::new(),
            };
            push_capped(&mut self.calls, fresh, self.limits.recent_call_capacity);
        }
        let Some(call) = self.calls.iter_mut().find(|call| call.call_id == membership.call_id) else { return };
        call.island_id = call.island_id.or(membership.island_id);
        call.heard_by.insert(membership.member_node_id.0);
        call.detection_count += 1;
        call.localizable |= membership.localizable;
        let anchor_s = membership.anchor_reference_time_ns.map(|ns| ns as f64 / NANOSECONDS_PER_SECOND);
        if let Some(anchor_s) = anchor_s.filter(|anchor_s| call.onset_reference_s.is_none_or(|onset_s| *anchor_s < onset_s)) {
            call.onset_reference_s = Some(anchor_s);
            call.onset_logged_epoch = logged_epoch;
        }
        let improves = match (member_score, call.best_score) {
            (Some(score), Some(best)) => score > best,
            (Some(_), None) => true,
            (None, _) => call.label_id.is_none(),
        };
        if improves {
            call.label_id = membership.top_label_id;
            call.best_score = member_score.or(call.best_score);
        }
    }
}

impl SessionPictureBuilder {
    /// Entity updates are logged after the call's memberships (localization
    /// follows acceptance), so the call is still in the recent list unless
    /// it aged out, and then nothing shows it anyway.
    pub(super) fn attribute_call_sources(&mut self, update: &BirdEntityUpdate) {
        for source in &update.detached_call_sources {
            if let Some(call) = self.calls.iter_mut().find(|call| call.call_id == source.call_id) {
                call.entity_by_source.remove(&source.cluster_index);
            }
        }
        for source in &update.attributed_call_sources {
            if let Some(call) = self.calls.iter_mut().find(|call| call.call_id == source.call_id) {
                call.entity_by_source.insert(source.cluster_index, update.bird_entity_id);
            }
        }
    }
}

pub(super) fn picture_calls(builder: &SessionPictureBuilder, clocks: &PictureClocks<'_>) -> Vec<FieldPictureCall> {
    builder
        .calls
        .iter()
        .map(|call| FieldPictureCall {
            call_id: call.call_id,
            label_id: call.label_id,
            best_score: call.best_score,
            heard_by_node_ids: call.heard_by.iter().copied().collect(),
            detection_count: call.detection_count,
            onset_reference_s: call.onset_reference_s,
            onset_session_time_ns: call
                .onset_reference_s
                .zip(call.island_id)
                .and_then(|(onset_s, island_id)| clocks.session_ns_of_logged_reference_s(onset_s, island_id, call.onset_logged_epoch)),
            localizable: call.localizable,
            couple_bearing_call_id: builder.couple_bearings.iter().any(|(_, record, _)| record.call_id == call.call_id).then_some(call.call_id),
            bird_entity_id: call.sole_bird_entity_id(),
            bird_entity_ids: call.bird_entity_ids(),
        })
        .collect()
}
