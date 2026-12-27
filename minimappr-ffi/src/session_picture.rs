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

use std::time::Duration;

use minimappr_core::mesh::config::DEVICE_SAMPLE_RATE_HZ;
use minimappr_core::mesh::couple_bearing::{couple_frame_hyperbola_point, CoupleBearingConfig};
use minimappr_core::protocol::detection_messages::CoupleBearingRecord;
use minimappr_core::protocol::wire_codes::BirdEntityState;

use crate::mesh_device::{DeviceState, FieldMeshDevice};
use crate::mesh_device_classification::FieldSpeciesScore;
use crate::session_label_names::FieldSessionLabelName;

pub(crate) use builder::SessionPictureBuilder;
use builder::{drop_oldest_above, species_list};
pub use calls::FieldPictureCall;
use calls::picture_calls;
use clocks::PictureClocks;
pub use entities::FieldPictureEntity;
use entities::horizontal_position_uncertainty_m;
pub use islands::FieldPictureIsland;
use islands::picture_islands;

#[path = "session_picture_builder.rs"]
mod builder;
#[path = "session_picture_calls.rs"]
mod calls;
#[path = "session_picture_clocks.rs"]
mod clocks;
#[path = "session_picture_entities.rs"]
mod entities;
#[path = "session_picture_islands.rs"]
mod islands;

/// Reference-clock ns as logged → seconds.
const NANOSECONDS_PER_SECOND: f64 = 1e9;

/// How much history a picture carries (it is polled ~1 Hz and dumped as JSON).
#[derive(Debug, Clone, PartialEq)]
pub struct SessionPictureLimits {
    pub recent_detection_capacity: usize,
    pub recent_couple_bearing_capacity: usize,
    pub recent_call_capacity: usize,
    /// Detections and calls of a species rare here with a low score have
    /// limits of their own, so many of them push no other out.
    pub recent_uncertain_detection_capacity: usize,
    pub recent_uncertain_call_capacity: usize,
    /// Log entries decoded in one hold of the device lock: about 1 ms on a
    /// Pixel 7a, well inside one 20 ms capture block.
    pub entries_read_per_slice: usize,
}

impl Default for SessionPictureLimits {
    fn default() -> Self {
        Self {
            recent_detection_capacity: 50,
            recent_couple_bearing_capacity: 32,
            recent_call_capacity: 50,
            recent_uncertain_detection_capacity: 10,
            recent_uncertain_call_capacity: 10,
            entries_read_per_slice: 256,
        }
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
    /// v6: classifier models the member can run (its join record).
    #[uniffi(default = [])]
    pub available_classifier_model_ids: Vec<u16>,
    /// v8: the node is in its island's latest clock model (its call times
    /// can be trusted); false before sync or once the host dropped its clock.
    #[uniffi(default = false)]
    pub clock_synced: bool,
    #[uniffi(default = false)]
    pub is_clock_reference: bool,
    /// v8: 1σ of its clock offset from the island reference (s), while synced.
    #[uniffi(default = None)]
    pub clock_offset_sigma_s: Option<f64>,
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
    /// v8: the bird entity of the window's call when it fed exactly one
    /// (`FieldPictureCall.bird_entity_id`).
    #[uniffi(default = None)]
    pub bird_entity_id: Option<u64>,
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
    /// v8: one per island with a layout or clock model, ascending id.
    #[uniffi(default = [])]
    pub islands: Vec<FieldPictureIsland>,
    /// Names the host logged for labels in calls, ascending label id: what
    /// a phone without that model's label file shows.
    #[uniffi(default = [])]
    pub label_names: Vec<FieldSessionLabelName>,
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

/// Long enough for a thread waiting for the device to get it: the lock is
/// not fair, and a thread that takes it again at once can keep others out.
const PAUSE_BETWEEN_FOLDED_SLICES: Duration = Duration::from_millis(1);

impl FieldMeshDevice {
    /// Folding a long log again takes more than capture's buffer holds, so
    /// the device is free for others after every slice.
    pub(crate) fn session_picture_in_slices(&self, local_now_ns: i64) -> FieldSessionPicture {
        loop {
            let picture = self.lock().session_picture_once_folded(local_now_ns);
            if let Some(picture) = picture {
                return picture;
            }
            std::thread::sleep(PAUSE_BETWEEN_FOLDED_SLICES);
        }
    }
}

impl DeviceState {
    /// None while more of the log is to be folded.
    fn session_picture_once_folded(&mut self, local_now_ns: i64) -> Option<FieldSessionPicture> {
        let mut builder = std::mem::take(&mut self.picture);
        let is_folded = self.node.as_ref().is_none_or(|node| builder.absorb_slice(node.mirror.entries()));
        let picture = is_folded.then(|| self.picture_from(&builder, local_now_ns));
        self.picture = builder;
        picture
    }

    fn picture_from(&self, builder: &SessionPictureBuilder, local_now_ns: i64) -> FieldSessionPicture {
        let clocks = PictureClocks { state: self, builder, now_session_ns: self.alignment.session_ns_at(local_now_ns) };
        let sound_speed_mps = self.config.island_sync.sound_speed_mps;
        let nodes = builder
            .members
            .values()
            .map(|member| {
                let placed = builder.layouts.values().find_map(|layout| {
                    layout.node_positions.iter().find(|position| position.node_id == member.node_id).map(|position| (layout.island_id, position))
                });
                let coordinate = |axis: usize| placed.map(|(_, position)| f64::from(position.east_north_up_m[axis]));
                let clock_health = builder.node_clock_health(member.node_id);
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
                    available_classifier_model_ids: member.available_classifier_model_ids.clone(),
                    clock_synced: clock_health.clock_synced,
                    is_clock_reference: clock_health.is_clock_reference,
                    clock_offset_sigma_s: clock_health.clock_offset_sigma_s,
                }
            })
            .collect();
        let entities = builder
            .entities
            .values()
            .filter_map(|entry| {
                let update = &entry.update;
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
                    last_heard_session_time_ns: clocks.session_ns_of_logged_reference_s(last_heard_reference_s, update.island_id, entry.logged_epoch),
                    event_log_sequence: update.event_log_sequence,
                    horizontal_position_uncertainty_m: horizontal_position_uncertainty_m(update),
                    relative_horizontal_sigma_m: update.relative_horizontal_sigma_m.map(f64::from),
                    position_call_id: entry.placement.map(|placement| placement.call_id),
                    position_session_time_ns: entry.placement.and_then(|placement| {
                        let heard_reference_s = placement.heard_reference_sample_index? as f64 / DEVICE_SAMPLE_RATE_HZ;
                        clocks.session_ns_of_logged_reference_s(heard_reference_s, update.island_id, placement.logged_epoch)
                    }),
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
                    bird_entity_id: entry
                        .call_id
                        .and_then(|call_id| builder.calls.iter().find(|call| call.call_id == call_id))
                        .and_then(|call| call.sole_bird_entity_id()),
                }
            })
            .collect();
        FieldSessionPicture {
            session_time_ns: clocks.now_session_ns,
            own_node_id: self.node_id.0,
            host_node_id: self.host_node_id.map(|node| node.0),
            event_log_head_sequence: self.node.as_ref().map_or(0, |node| node.mirror.head_sequence()),
            nodes,
            entities,
            couple_bearings,
            recent_detections,
            calls: picture_calls(builder, &clocks),
            islands: picture_islands(builder, &clocks, self.config.island_sync.confident_chirality_threshold),
            label_names: builder.label_names.values().map(FieldSessionLabelName::from).collect(),
        }
    }
}

#[cfg(test)]
#[path = "session_picture_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "session_picture_uncertain_call_tests.rs"]
mod uncertain_call_tests;

#[cfg(test)]
#[path = "session_picture_long_log_tests.rs"]
mod long_log_tests;
