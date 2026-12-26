//! Detection, clip and bird-entity message bodies.
//!
//! Sample indices are on the named node's own 48 kHz device clock: the host
//! converts with its clock model before addressing a node, so a node never
//! needs to know anyone else's clock.

use serde::{Deserialize, Serialize};

use super::field_message::AppendedWireFields;
use super::wire_codes::{BirdEntityState, FrequencyBandHz, NodeId, RescoreOutcomeCode, SpeciesScore};

/// Node -> host: one classification window's result. `(node_id,
/// local_sequence)` is the idempotency key for queued uploads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectionEvent {
    pub node_id: NodeId,
    pub local_sequence: u64,
    pub window_first_device_sample_index: u64,
    pub window_sample_count: u32,
    pub classifier_model_id: u16,
    pub species_scores: Vec<SpeciesScore>,
    pub stage1_contrast_db: f32,
    pub stage1_active_band: Option<FrequencyBandHz>,
    /// Appended in protocol minor 3: the window's call onset on the node's
    /// device clock (its strongest Stage-1 trigger; a hop window's strongest
    /// onset). The host matches phones and centres clips on it. None: no
    /// onset in the window. Mid-body inside kind 21's `Vec<DetectionEvent>`,
    /// so not even newer → older decodes there. `serde(default)` only
    /// helps self-describing formats (JSON); postcard ignores it, so every
    /// phone must run this minor (`field_message`).
    #[serde(default)]
    pub anchor_onset_device_sample_index: Option<u64>,
    /// Minor 3 (same compatibility as above): Stage-1 onsets inside the
    /// window, ascending and capped
    /// (`ClassificationWindowConfig::maximum_reported_onsets_per_window`), so
    /// the host can match a song whose loudest note differs per phone.
    #[serde(default)]
    pub onset_device_sample_indices: Option<Vec<u64>>,
    /// The reporting phone's range model calls the leading species unlikely
    /// where the session is. Not part of the struct's own body: kinds 7 and
    /// 21 carry it behind the body ([`AppendedWireFields`]), so phones with
    /// and without it understand each other within minor 4.
    #[serde(skip)]
    pub regionally_unlikely: bool,
}

impl AppendedWireFields for DetectionEvent {
    fn append_wire_fields(&self, frame_body: &mut Vec<u8>) -> Result<(), postcard::Error> {
        frame_body.extend(postcard::to_allocvec(&self.regionally_unlikely)?);
        Ok(())
    }

    fn read_appended_wire_fields(&mut self, trailing: &[u8]) -> Result<(), postcard::Error> {
        if !trailing.is_empty() {
            (self.regionally_unlikely, _) = postcard::take_from_bytes(trailing)?;
        }
        Ok(())
    }
}

/// Host -> session (rides the event log, minor 4): the display name and
/// group of one session label id, logged once, the first time the label
/// appears in a call. A phone without that model's label file shows these
/// instead of a number.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionLabelName {
    /// `session_label_id(model, row)`.
    pub label_id: u32,
    pub common_name: String,
    /// BirdNET's scientific name; the raw label for the other models.
    pub scientific_name: String,
    /// BirdNET V3 `taxon_group` (Aves, Mammalia, Anthropogenic, ...), or
    /// the model's own group for YAMNet and the drone head.
    pub group: String,
}

/// Host -> session (rides the event log, minor 3): which call one accepted
/// detection belongs to. The host logs one per accepted detection, right
/// after it, so every phone's picture can list calls rather than windows.
/// A call's later memberships may carry an earlier anchor or flip
/// `localizable` on; readers fold them (earliest anchor, any localizable).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CallMembership {
    pub call_id: u64,
    /// None when the detecting node had no island yet (no clock to place it).
    pub island_id: Option<u32>,
    /// The call's onset so far (earliest member anchor) on the island
    /// reference clock, in ns. None: no member carried an anchor.
    pub anchor_reference_time_ns: Option<i64>,
    pub member_node_id: NodeId,
    pub member_local_sequence: u64,
    pub top_label_id: Option<u32>,
    /// False while every member scored below the localize-to-track
    /// threshold: the call is listed but never localized.
    pub localizable: bool,
}

/// Host -> island node: is your audio around this index usable?
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadinessQuery {
    pub query_id: u32,
    pub target_node_id: NodeId,
    pub centre_device_sample_index: u64,
    pub half_window_samples: u32,
    pub band: FrequencyBandHz,
}

/// A node's verdict on one kind of contamination in its window.
/// `NotMeasured` is its own value: a node without that detector says so
/// rather than claiming the window is clear.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WindowContaminationCheck {
    NotMeasured,
    Clear,
    Detected,
}

/// Node -> host. In-band level only ranks; it never excludes a node. Only a
/// `Detected` contamination excludes; `NotMeasured` keeps the node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadinessAnswer {
    pub query_id: u32,
    pub node_id: NodeId,
    pub clock_in_sync: bool,
    pub audio_still_buffered: bool,
    pub speech: WindowContaminationCheck,
    pub handling_noise: WindowContaminationCheck,
    /// In-band level over the window's own noise floor (dB); `None` when
    /// the node could not measure it (window not buffered).
    pub in_band_level_over_floor_db: Option<f32>,
}

/// Array node -> host: per-call direction of arrival.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoaBearing {
    pub node_id: NodeId,
    pub centre_device_sample_index: u64,
    pub azimuth_deg: f32,
    pub elevation_deg: f32,
    pub azimuth_standard_deviation_deg: f32,
    pub band: FrequencyBandHz,
}

/// Host -> node: send this shared window as a clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipRequest {
    pub request_id: u32,
    pub target_node_id: NodeId,
    pub window_first_device_sample_index: u64,
    pub window_sample_count: u32,
    /// `clip_codec::DecimationFilterId` wire byte.
    pub decimation_filter_id: u8,
    /// Clips later than this are abandoned, not retried.
    pub abandon_after_milliseconds: u32,
}

/// One Stage-1 onset carried with a clip.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ClipOnset {
    pub device_sample_index: u64,
    pub positive_flux_db: f32,
}

/// One sensor frame on the audio timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensorFrameSample {
    pub device_sample_index: u64,
    /// Rotation vector as unit quaternion (w, x, y, z).
    pub orientation_quaternion: [f32; 4],
    pub linear_acceleration_m_per_s2: [f32; 3],
    pub pressure_hectopascal: Option<f32>,
}

/// Node -> host: MMCL clip container (24 kHz FLAC) + onsets + sensor slice.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipPayload {
    pub request_id: u32,
    pub node_id: NodeId,
    pub clip_container: Vec<u8>,
    pub onsets: Vec<ClipOnset>,
    pub sensor_frames: Vec<SensorFrameSample>,
}

/// One chunk of an encoded `ClipPayload`/`TapToHearPayload` frame, so large
/// clips interleave below control messages on one ordered stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipPayloadChunk {
    pub request_id: u32,
    pub node_id: NodeId,
    pub chunk_index: u16,
    pub chunk_count: u16,
    pub chunk_bytes: Vec<u8>,
}

/// A span of one node's device samples.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeviceSampleSpan {
    pub first_device_sample_index: u64,
    pub sample_count: u32,
}

/// Host -> the node that hears one source most clearly: score
/// one classifier window as heard, and again with `masked_spans` (the other
/// sources' onsets) noise-filled. An empty `masked_spans` asks for the
/// unmasked scores only. Leave-one-cluster-out (LOCO) attribution runs on the
/// host from the answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocoOcclusionRequest {
    pub request_id: u32,
    pub target_node_id: NodeId,
    pub classifier_model_id: u16,
    pub window_first_device_sample_index: u64,
    pub window_sample_count: u32,
    pub masked_spans: Vec<DeviceSampleSpan>,
}

/// Node -> host: the rescored window. Scores are ranked, below the report
/// gate too (LOCO compares a label's score before and after masking).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocoRescoredSpecies {
    pub request_id: u32,
    pub node_id: NodeId,
    pub outcome: RescoreOutcomeCode,
    pub unmasked_scores: Vec<SpeciesScore>,
    /// Empty when no spans were asked for.
    pub masked_scores: Vec<SpeciesScore>,
    /// Share of the window the masked spans covered.
    pub masked_fraction: f32,
}

/// Any phone -> classifying node (via host): play this bird's window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TapToHearRequest {
    pub request_id: u32,
    pub target_node_id: NodeId,
    pub bird_entity_id: u64,
    pub window_first_device_sample_index: u64,
}

/// Classifying node -> requester: 2-3 s MMCL clip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TapToHearPayload {
    pub request_id: u32,
    pub node_id: NodeId,
    pub clip_container: Vec<u8>,
}

/// Bearing-only entity location.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityBearing {
    pub from_node_id: NodeId,
    pub azimuth_deg: f32,
    pub azimuth_standard_deviation_deg: f32,
}

/// Host -> session: bird entity state (rides the event log).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BirdEntityUpdate {
    pub bird_entity_id: u64,
    pub event_log_sequence: u64,
    pub state: BirdEntityState,
    pub island_id: u32,
    pub position_east_north_up_m: Option<[f32; 3]>,
    pub bearing: Option<EntityBearing>,
    /// Closed polygon (ENU metres) of the likelihood contour, if any.
    pub likelihood_contour_east_north_m: Vec<[f32; 2]>,
    pub species_belief: Vec<SpeciesScore>,
    /// "Just sang" pulse for the map.
    pub just_sang: bool,
    pub last_heard_reference_sample_index: u64,
    /// 1σ semi-major axis (m) of the calibrated fix covariance in the
    /// island's relative frame: the contour's covariance without the map
    /// anchor term, so a common GNSS offset leaves it unchanged.
    pub relative_horizontal_sigma_m: Option<f32>,
    /// Call sources this update attributes to the entity (the call that
    /// sang, plus calls re-pointed here after a perched-hop revert); a
    /// later update naming the same source moves it.
    pub attributed_call_sources: Vec<EntityCallSource>,
    /// Sources a perched-hop revert took off their entity, now attributed
    /// to none (until a later update attributes them). Applied before
    /// `attributed_call_sources`.
    pub detached_call_sources: Vec<EntityCallSource>,
}

/// One localized source of a call: `cluster_index` 0 for an unlocalized call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EntityCallSource {
    pub call_id: u64,
    pub cluster_index: u16,
}

/// Host -> session (rides the event log): the preliminary bearing of a call
/// heard by exactly two chirp-synced mono phones (a "couple"). One TDOA
/// gives a cone about the line node A → node B; `cone_angle_rad` ∈ [0, π] is
/// measured from that line's direction (0 = end-fire beyond B, π/2 =
/// broadside, π = beyond A), mirror-ambiguous about it. Kind 34, minor 2;
/// onset fields appended in minor 3.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CoupleBearingRecord {
    pub call_id: u64,
    pub island_id: u32,
    pub node_a: NodeId,
    pub node_b: NodeId,
    /// Call time on the island reference clock (s): the call onset when the
    /// call has one (minor 3), else the shared window's centre.
    pub centre_reference_s: f64,
    /// arrival(A) − arrival(B), island reference clock (s): positive when
    /// the source is toward B. Far field: cos(cone_angle_rad) = c·τ / d.
    pub tdoa_s: f64,
    /// Pick spread ⊕ both clocks' σ at the call (s).
    pub tdoa_sigma_s: f64,
    /// Live chirp-ranged A–B distance (speaker-geometry corrected) and its σ.
    pub baseline_m: f64,
    pub baseline_sigma_m: f64,
    /// Far-field cone half-angle about A → B, the near-field hyperbola's asymptote.
    pub cone_angle_rad: f64,
    pub cone_sigma_rad: f64,
    /// The phone that heard the call first (on the source's end of the
    /// line); None when |τ| is within its σ of broadside.
    pub nearer_node: Option<NodeId>,
    /// Onset frames whose GCC-PHAT pick agreed with the reported TDOA.
    pub contributing_onset_frames: u16,
    pub species_belief: Vec<SpeciesScore>,
    /// The entity the call bound to (None: entity tracking produced none).
    pub bird_entity_id: Option<u64>,
    /// Appended in minor 3. The call onset (earliest member anchor) on the
    /// island reference clock, in ns; `centre_reference_s` then carries the
    /// same instant. None: an anchorless call, timed by its window centre.
    /// `serde(default)` only helps self-describing formats (JSON); postcard
    /// ignores it, so every phone must run this minor (`field_message`).
    #[serde(default)]
    pub call_onset_reference_time_ns: Option<i64>,
    /// Minor 3 diagnostic: the first onset the host detected in the clips,
    /// in seconds after the nominal clip start (call onset −
    /// `ClipFetchConfig::clip_pre_onset_s`). About that pre-onset span
    /// (0.25 s) when the call's leading edge was captured.
    #[serde(default)]
    pub first_detected_onset_offset_s: Option<f64>,
}

/// Node -> host after solo fallback: detections held while disconnected.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueuedDetectionUpload {
    pub node_id: NodeId,
    pub detections: Vec<DetectionEvent>,
}

/// One mark per detection, in order.
impl AppendedWireFields for QueuedDetectionUpload {
    fn append_wire_fields(&self, frame_body: &mut Vec<u8>) -> Result<(), postcard::Error> {
        let marks: Vec<bool> = self.detections.iter().map(|detection| detection.regionally_unlikely).collect();
        frame_body.extend(postcard::to_allocvec(&marks)?);
        Ok(())
    }

    fn read_appended_wire_fields(&mut self, trailing: &[u8]) -> Result<(), postcard::Error> {
        if !trailing.is_empty() {
            let (marks, _) = postcard::take_from_bytes::<Vec<bool>>(trailing)?;
            for (detection, mark) in self.detections.iter_mut().zip(marks) {
                detection.regionally_unlikely = mark;
            }
        }
        Ok(())
    }
}
