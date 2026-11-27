//! `FieldSessionPicture`: what the session knows, for the live screen and
//! the `SESSION_PICTURE` dumpsys JSON. Built only from this phone's mirror
//! of the host's event log, so host and joiners show the same picture:
//! members and layout positions, bird entities, couple bearings, calls
//! ([`calls`]) and recent detections. Folded incrementally; a rewritten log tail (new host term)
//! rebuilds from scratch.
//!
//! Times: `*_reference_s` is the island reference audio clock (logged clock
//! models); `*_session_time_ns` is the shared session clock, derived on this
//! phone (remote device sample → reference via that node's clock model →
//! own device sample via ours → local ns via the capture anchor → session
//! ns via the session clock alignment). None while any link is missing.
//! A logged reference time (couple bearing centre, entity last-heard) is on
//! its island's reference clock under the clock epoch current when it was
//! logged; it converts only on a phone in that island whose own clock model
//! still has that epoch (an epoch bump is a re-reference or domain reset).

use std::collections::{BTreeMap, VecDeque};

use minimappr_core::mesh::clock_mapping::NodeClockMapping;
use minimappr_core::mesh::config::DEVICE_SAMPLE_RATE_HZ;
use minimappr_core::mesh::couple_bearing::{couple_frame_hyperbola_point, CoupleBearingConfig};
use minimappr_core::mesh::event_log::decode_entry;
use minimappr_core::protocol::detection_messages::{BirdEntityUpdate, CoupleBearingRecord};
use minimappr_core::protocol::mesh_messages::{EventLogEntry, SessionMemberRecord};
use minimappr_core::protocol::session_messages::{ClockModel, LayoutModel};
use minimappr_core::protocol::wire_codes::BirdEntityState;
use minimappr_core::protocol::{FieldMessage, NodeId};

use crate::mesh_device::DeviceState;
use crate::mesh_device_classification::FieldSpeciesScore;

pub use calls::FieldPictureCall;
use calls::{picture_calls, PictureCallAggregate, PictureDetectionEntry};

#[path = "session_picture_calls.rs"]
mod calls;

/// Reference-clock ns as logged → seconds.
const NANOSECONDS_PER_SECOND: f64 = 1e9;

/// How much history a picture carries (it is polled ~1 Hz and dumped as JSON).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionPictureLimits {
    pub recent_detection_capacity: usize,
    pub recent_couple_bearing_capacity: usize,
    pub recent_call_capacity: usize,
}

impl Default for SessionPictureLimits {
    fn default() -> Self {
        Self { recent_detection_capacity: 50, recent_couple_bearing_capacity: 32, recent_call_capacity: 50 }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FieldEntityState {
    HeardNearby,
    DirectionKnown,
    Pinpointed,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldPictureNode {
    pub node_id: u32,
    pub is_self: bool,
    pub platform_name: String,
    pub can_classify: bool,
    /// Latest layout containing the node (island ENU / layout frame, metres).
    pub island_id: Option<u32>,
    pub east_m: Option<f64>,
    pub north_m: Option<f64>,
    pub up_m: Option<f64>,
    pub horizontal_sigma_m: Option<f64>,
    /// User-set phone name from the join record; the UI prefers it over
    /// `platform_name` (which stays the per-model config key). Last, with a
    /// default, so existing Kotlin constructors keep compiling.
    #[uniffi(default = None)]
    pub display_name: Option<String>,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldPictureEntity {
    pub bird_entity_id: u64,
    pub state: FieldEntityState,
    pub island_id: u32,
    pub east_m: Option<f64>,
    pub north_m: Option<f64>,
    pub up_m: Option<f64>,
    /// Bearing fan (ENU azimuth from north, clockwise) when DirectionKnown.
    pub bearing_from_node_id: Option<u32>,
    pub bearing_azimuth_rad: Option<f64>,
    pub bearing_sigma_rad: Option<f64>,
    /// Species belief, highest first (label = BirdNET V3 CSV row).
    pub species: Vec<FieldSpeciesScore>,
    pub last_heard_reference_s: f64,
    pub last_heard_session_time_ns: Option<i64>,
    pub event_log_sequence: u64,
}

/// A point of the near-field hyperbola in the couple frame: origin at the
/// couple's midpoint, x along node_a → node_b, y ≥ 0 (mirror ray: −y).
#[derive(Debug, Clone, Copy, PartialEq, uniffi::Record)]
pub struct FieldCouplePoint {
    pub x_m: f64,
    pub y_m: f64,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldPictureCoupleBearing {
    pub call_id: u64,
    pub island_id: u32,
    pub node_a: u32,
    pub node_b: u32,
    /// arrival(A) − arrival(B): positive when the source is toward B.
    pub tdoa_s: f64,
    pub tdoa_sigma_s: f64,
    pub baseline_m: f64,
    pub baseline_sigma_m: f64,
    /// θ ∈ [0, π] from the A → B axis (0 beyond B, π/2 broadside, π beyond
    /// A); far field cos θ = c·τ / d. Mirror-ambiguous about the axis.
    pub cone_angle_rad: f64,
    pub cone_sigma_rad: f64,
    /// The phone the source is nearer to; None within σ of broadside.
    pub nearer_node: Option<u32>,
    /// Top species of the call's belief.
    pub label_id: Option<u32>,
    pub score: Option<f32>,
    pub bird_entity_id: Option<u64>,
    pub contributing_onset_frames: u32,
    /// The call's time: its onset when it has one (v5), else the window centre.
    pub centre_reference_s: f64,
    pub centre_session_time_ns: Option<i64>,
    /// v5: the call onset the clip was centred on, as session time (None
    /// for an anchorless call or without the clock links).
    pub call_onset_session_time_ns: Option<i64>,
    /// v5 diagnostic: first host-detected onset, seconds after the nominal
    /// clip start (onset − 0.25 s); ≈ 0.25 when the leading edge was caught.
    pub first_detected_onset_offset_s: Option<f64>,
    /// Near-field branch (y ≥ 0), nearest the vertex first.
    pub hyperbola_points: Vec<FieldCouplePoint>,
    pub event_log_sequence: u64,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldPictureDetection {
    pub node_id: u32,
    pub local_sequence: u64,
    pub label_id: Option<u32>,
    pub score: Option<f32>,
    pub species: Vec<FieldSpeciesScore>,
    pub window_first_device_sample_index: u64,
    pub window_sample_count: u32,
    /// Session time of the window's first sample.
    pub session_time_ns: Option<i64>,
    pub reference_time_s: Option<f64>,
    pub stage1_contrast_db: f32,
    pub event_log_sequence: u64,
    /// v5: the call the host put this window in (`FieldPictureCall.call_id`).
    pub call_id: Option<u64>,
    /// v5: session time of the window's call onset (its anchor).
    pub anchor_onset_session_time_ns: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldSessionPicture {
    /// Session time when the picture was built (None before clock lock).
    pub session_time_ns: Option<i64>,
    pub own_node_id: u32,
    pub host_node_id: Option<u32>,
    pub event_log_head_sequence: u64,
    pub nodes: Vec<FieldPictureNode>,
    pub entities: Vec<FieldPictureEntity>,
    /// Oldest first.
    pub couple_bearings: Vec<FieldPictureCoupleBearing>,
    /// Oldest first; one per classification window (debugging).
    pub recent_detections: Vec<FieldPictureDetection>,
    /// v5: oldest first; one per call, however many windows and phones
    /// heard it. What the species list should count.
    pub calls: Vec<FieldPictureCall>,
}

/// A node's logged clock model: its mapping onto its island's reference.
#[derive(Debug, Clone)]
struct PictureNodeClock {
    mapping: NodeClockMapping,
    reference_node: NodeId,
    island_id: u32,
}

impl PictureNodeClock {
    /// Whether a reference time logged in `island_id` under `logged_epoch`
    /// is still on this clock's reference.
    fn holds_logged_frame(&self, island_id: u32, logged_epoch: Option<u32>) -> bool {
        self.island_id == island_id && Some(self.mapping.clock_epoch) == logged_epoch
    }
}

/// The mirror folded into session state (no device-local clocks).
#[derive(Debug, Default)]
pub(crate) struct SessionPictureBuilder {
    limits: SessionPictureLimits,
    consumed_entries: usize,
    last_consumed: Option<(u64, u32)>,
    members: BTreeMap<NodeId, SessionMemberRecord>,
    layouts: BTreeMap<u32, LayoutModel>,
    clocks: BTreeMap<NodeId, PictureNodeClock>,
    /// Latest clock epoch per island, as the log stood when each entry applied.
    island_clock_epochs: BTreeMap<u32, u32>,
    entities: BTreeMap<u64, (BirdEntityUpdate, Option<u32>)>,
    couple_bearings: VecDeque<(u64, CoupleBearingRecord, Option<u32>)>,
    detections: VecDeque<PictureDetectionEntry>,
    calls: VecDeque<PictureCallAggregate>,
}

fn species_list(scores: &[minimappr_core::protocol::wire_codes::SpeciesScore]) -> Vec<FieldSpeciesScore> {
    let mut list: Vec<FieldSpeciesScore> = scores.iter().map(|species| FieldSpeciesScore { label_id: species.label_id, score: species.score }).collect();
    list.sort_by(|a, b| b.score.total_cmp(&a.score));
    list
}

fn push_capped<T>(queue: &mut VecDeque<T>, item: T, capacity: usize) {
    queue.push_back(item);
    while queue.len() > capacity {
        queue.pop_front();
    }
}

impl SessionPictureBuilder {
    pub fn absorb(&mut self, entries: &[EventLogEntry]) {
        let tail_rewritten = self.consumed_entries > entries.len()
            || self.last_consumed.is_some_and(|(sequence, term)| {
                entries.get(self.consumed_entries - 1).is_none_or(|entry| entry.sequence != sequence || entry.host_term != term)
            });
        if tail_rewritten {
            *self = Self { limits: self.limits.clone(), ..Self::default() };
        }
        for entry in &entries[self.consumed_entries..] {
            if let Some(message) = decode_entry(entry) {
                self.apply(entry.sequence, message);
            }
            self.last_consumed = Some((entry.sequence, entry.host_term));
        }
        self.consumed_entries = entries.len();
    }

    fn apply(&mut self, sequence: u64, message: FieldMessage) {
        match message {
            FieldMessage::SessionMemberRecord(record) => {
                self.members.insert(record.node_id, record);
            }
            FieldMessage::LayoutModel(layout) => {
                self.layouts.insert(layout.island_id, layout);
            }
            FieldMessage::ClockModel(model) => self.apply_clock_model(&model),
            FieldMessage::BirdEntityUpdate(update) => {
                if update.state == BirdEntityState::Expired {
                    self.entities.remove(&update.bird_entity_id);
                } else {
                    let logged_epoch = self.island_clock_epochs.get(&update.island_id).copied();
                    self.entities.insert(update.bird_entity_id, (update, logged_epoch));
                }
            }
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
            _ => {}
        }
    }

    fn push_detection(&mut self, event_log_sequence: u64, detection: minimappr_core::protocol::detection_messages::DetectionEvent) {
        let entry = PictureDetectionEntry { event_log_sequence, detection, call_id: None };
        push_capped(&mut self.detections, entry, self.limits.recent_detection_capacity);
    }

    fn apply_clock_model(&mut self, model: &ClockModel) {
        self.island_clock_epochs.insert(model.island_id, model.clock_epoch);
        let node_clock = |mapping| PictureNodeClock { mapping, reference_node: model.reference_node_id, island_id: model.island_id };
        self.clocks.insert(model.reference_node_id, node_clock(NodeClockMapping::identity(model.clock_epoch, 0.0)));
        for estimate in &model.node_clocks {
            self.clocks.insert(estimate.node_id, node_clock(NodeClockMapping::from_wire(model.clock_epoch, estimate)));
        }
    }
}

/// This phone's clocks, for turning logged times into session time.
struct PictureClocks<'state> {
    state: &'state DeviceState,
    builder: &'state SessionPictureBuilder,
}

impl PictureClocks<'_> {
    fn session_ns_of_own_sample(&self, own_sample_index: f64) -> Option<i64> {
        let local_ns = self.state.capture_anchor.local_ns_at(own_sample_index)?;
        self.state.alignment.session_ns_at(local_ns)
    }

    fn reference_s_of_node_sample(&self, node: NodeId, sample_index: f64) -> Option<f64> {
        let clock = self.builder.clocks.get(&node)?;
        Some(clock.mapping.reference_seconds_from_node_sample(sample_index))
    }

    fn session_ns_of_reference_s(&self, reference_s: f64, reference_node: NodeId) -> Option<i64> {
        let own = self.builder.clocks.get(&self.state.node_id)?;
        if reference_node != own.reference_node {
            return None;
        }
        self.session_ns_of_own_sample(own.mapping.node_seconds_from_reference_seconds(reference_s) * DEVICE_SAMPLE_RATE_HZ)
    }

    /// A reference time logged in `island_id` under `logged_epoch`: None on a
    /// phone in another island, or once our clock epoch has moved on (the
    /// reference it was on may no longer be ours).
    fn session_ns_of_logged_reference_s(&self, reference_s: f64, island_id: u32, logged_epoch: Option<u32>) -> Option<i64> {
        let own = self.builder.clocks.get(&self.state.node_id)?;
        if !own.holds_logged_frame(island_id, logged_epoch) {
            return None;
        }
        self.session_ns_of_reference_s(reference_s, own.reference_node)
    }

    fn session_ns_of_node_sample(&self, node: NodeId, sample_index: f64) -> Option<i64> {
        if node == self.state.node_id {
            return self.session_ns_of_own_sample(sample_index);
        }
        let reference_node = self.builder.clocks.get(&node)?.reference_node;
        self.session_ns_of_reference_s(self.reference_s_of_node_sample(node, sample_index)?, reference_node)
    }
}

fn hyperbola_points(record: &CoupleBearingRecord, sound_speed_mps: f64, config: &CoupleBearingConfig) -> Vec<FieldCouplePoint> {
    let path_difference_m = sound_speed_mps * record.tdoa_s;
    let nearest_m = path_difference_m.abs() / 2.0;
    let farthest_m = config.display_hyperbola_maximum_range_baselines * record.baseline_m;
    let steps = config.display_hyperbola_point_count.max(2) - 1;
    (0..=steps)
        .filter_map(|step| {
            let range_m = nearest_m + (farthest_m - nearest_m) * step as f64 / steps as f64;
            couple_frame_hyperbola_point(path_difference_m, record.baseline_m, range_m)
        })
        .map(|[x_m, y_m]| FieldCouplePoint { x_m, y_m })
        .collect()
}

impl DeviceState {
    pub(crate) fn session_picture(&mut self, local_now_ns: i64) -> FieldSessionPicture {
        let mut builder = std::mem::take(&mut self.picture);
        if let Some(node) = self.node.as_ref() {
            builder.absorb(node.mirror.entries());
        }
        let picture = self.picture_from(&builder, local_now_ns);
        self.picture = builder;
        picture
    }

    fn picture_from(&self, builder: &SessionPictureBuilder, local_now_ns: i64) -> FieldSessionPicture {
        let clocks = PictureClocks { state: self, builder };
        let sound_speed_mps = self.config.island_sync.sound_speed_mps;
        let nodes = builder
            .members
            .values()
            .map(|member| {
                let placed = builder.layouts.values().find_map(|layout| {
                    layout.node_positions.iter().find(|position| position.node_id == member.node_id).map(|position| (layout.island_id, position))
                });
                let coordinate = |axis: usize| placed.map(|(_, position)| f64::from(position.east_north_up_m[axis]));
                FieldPictureNode {
                    node_id: member.node_id.0,
                    is_self: member.node_id == self.node_id,
                    platform_name: member.node_descriptor.platform_name.clone(),
                    can_classify: member.node_descriptor.can_classify,
                    island_id: placed.map(|(island_id, _)| island_id),
                    east_m: coordinate(0),
                    north_m: coordinate(1),
                    up_m: coordinate(2),
                    horizontal_sigma_m: placed.map(|(_, position)| {
                        f64::from(position.position_standard_deviation_m[0]).hypot(f64::from(position.position_standard_deviation_m[1]))
                    }),
                    display_name: member.display_name.clone(),
                }
            })
            .collect();
        let entities = builder
            .entities
            .values()
            .filter_map(|(update, logged_epoch)| {
                let state = match update.state {
                    BirdEntityState::HeardNearby => FieldEntityState::HeardNearby,
                    BirdEntityState::DirectionKnown => FieldEntityState::DirectionKnown,
                    BirdEntityState::Pinpointed => FieldEntityState::Pinpointed,
                    // Expired, or a state from a newer peer this build cannot draw.
                    BirdEntityState::Expired | BirdEntityState::Unrecognized(_) => return None,
                };
                let coordinate = |axis: usize| update.position_east_north_up_m.map(|position| f64::from(position[axis]));
                let last_heard_reference_s = update.last_heard_reference_sample_index as f64 / DEVICE_SAMPLE_RATE_HZ;
                Some(FieldPictureEntity {
                    bird_entity_id: update.bird_entity_id,
                    state,
                    island_id: update.island_id,
                    east_m: coordinate(0),
                    north_m: coordinate(1),
                    up_m: coordinate(2),
                    bearing_from_node_id: update.bearing.as_ref().map(|bearing| bearing.from_node_id.0),
                    bearing_azimuth_rad: update.bearing.as_ref().map(|bearing| f64::from(bearing.azimuth_deg).to_radians()),
                    bearing_sigma_rad: update.bearing.as_ref().map(|bearing| f64::from(bearing.azimuth_standard_deviation_deg).to_radians()),
                    species: species_list(&update.species_belief),
                    last_heard_reference_s,
                    last_heard_session_time_ns: clocks.session_ns_of_logged_reference_s(last_heard_reference_s, update.island_id, *logged_epoch),
                    event_log_sequence: update.event_log_sequence,
                })
            })
            .collect();
        let couple_bearings = builder
            .couple_bearings
            .iter()
            .map(|(sequence, record, logged_epoch)| {
                let top = species_list(&record.species_belief).first().copied();
                FieldPictureCoupleBearing {
                    call_id: record.call_id,
                    island_id: record.island_id,
                    node_a: record.node_a.0,
                    node_b: record.node_b.0,
                    tdoa_s: record.tdoa_s,
                    tdoa_sigma_s: record.tdoa_sigma_s,
                    baseline_m: record.baseline_m,
                    baseline_sigma_m: record.baseline_sigma_m,
                    cone_angle_rad: record.cone_angle_rad,
                    cone_sigma_rad: record.cone_sigma_rad,
                    nearer_node: record.nearer_node.map(|node| node.0),
                    label_id: top.map(|species| species.label_id),
                    score: top.map(|species| species.score),
                    bird_entity_id: record.bird_entity_id,
                    contributing_onset_frames: u32::from(record.contributing_onset_frames),
                    centre_reference_s: record.centre_reference_s,
                    centre_session_time_ns: clocks.session_ns_of_logged_reference_s(record.centre_reference_s, record.island_id, *logged_epoch),
                    call_onset_session_time_ns: record.call_onset_reference_time_ns.and_then(|onset_ns| {
                        clocks.session_ns_of_logged_reference_s(onset_ns as f64 / NANOSECONDS_PER_SECOND, record.island_id, *logged_epoch)
                    }),
                    first_detected_onset_offset_s: record.first_detected_onset_offset_s,
                    hyperbola_points: hyperbola_points(record, sound_speed_mps, &self.config.couple_bearing),
                    event_log_sequence: *sequence,
                }
            })
            .collect();
        let recent_detections = builder
            .detections
            .iter()
            .map(|entry| {
                let detection = &entry.detection;
                let species = species_list(&detection.species_scores);
                let first_sample = detection.window_first_device_sample_index as f64;
                FieldPictureDetection {
                    node_id: detection.node_id.0,
                    local_sequence: detection.local_sequence,
                    label_id: species.first().map(|top| top.label_id),
                    score: species.first().map(|top| top.score),
                    species,
                    window_first_device_sample_index: detection.window_first_device_sample_index,
                    window_sample_count: detection.window_sample_count,
                    session_time_ns: clocks.session_ns_of_node_sample(detection.node_id, first_sample),
                    reference_time_s: clocks.reference_s_of_node_sample(detection.node_id, first_sample),
                    stage1_contrast_db: detection.stage1_contrast_db,
                    event_log_sequence: entry.event_log_sequence,
                    call_id: entry.call_id,
                    anchor_onset_session_time_ns: detection
                        .anchor_onset_device_sample_index
                        .and_then(|anchor| clocks.session_ns_of_node_sample(detection.node_id, anchor as f64)),
                }
            })
            .collect();
        FieldSessionPicture {
            session_time_ns: self.alignment.session_ns_at(local_now_ns),
            own_node_id: self.node_id.0,
            host_node_id: self.host_node_id.map(|node| node.0),
            event_log_head_sequence: self.node.as_ref().map_or(0, |node| node.mirror.head_sequence()),
            nodes,
            entities,
            couple_bearings,
            recent_detections,
            calls: picture_calls(builder, &clocks),
        }
    }
}

#[cfg(test)]
#[path = "session_picture_tests.rs"]
mod tests;
