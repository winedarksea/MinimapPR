//! Mesh coordination message bodies: the replicated session
//! event log and its `since=N` cursor, host announcements and handover,
//! node status changes, chirp direction cues and the classification rota.
//!
//! Event-log entries carry *encoded `FieldMessage` frames*, so a mirror on
//! an older build keeps entries of kinds it does not understand (they decode
//! to `DecodedFrame::UnknownKind`) instead of failing the whole append.
//! That covers unknown kinds only: a known kind's body from another minor
//! may not decode, so a session needs one build on every phone.

use serde::{Deserialize, Serialize};

use super::session_messages::NodeDescriptor;
use super::wire_codes::{
    NodeId, NodeStatusChangeCode, SessionChangeReasonCode, SessionTransportCode,
};

/// One entry of the host's append-only session event log.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventLogEntry {
    /// Monotonic, gap-free, starting at 1.
    pub sequence: u64,
    /// Host term that appended the entry.
    pub host_term: u32,
    /// `FieldMessage::encode_frame` bytes of the logged record.
    pub field_message_frame: Vec<u8>,
}

/// Host -> session: newly appended entries (or a catch-up reply).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventLogAppend {
    pub host_node_id: NodeId,
    pub host_term: u32,
    /// Sequence of the last entry the host holds (may exceed this batch).
    pub host_head_sequence: u64,
    pub entries: Vec<EventLogEntry>,
}

/// Node -> host: send me every entry with `sequence > since_sequence`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EventLogCatchUpRequest {
    pub node_id: NodeId,
    pub since_sequence: u64,
}

/// Host -> session, periodic: liveness, term and log head. Also logged once
/// per term so every mirror records who hosted when.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostAnnouncement {
    pub host_node_id: NodeId,
    pub host_term: u32,
    pub event_log_head_sequence: u64,
    pub transport: SessionTransportCode,
    pub reason: SessionChangeReasonCode,
}

/// Host -> successor: planned handover (thermal, leaving). The successor
/// takes over from its mirror at `host_term`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostHandover {
    pub from_host_node_id: NodeId,
    pub to_node_id: NodeId,
    pub host_term: u32,
    pub reason: SessionChangeReasonCode,
    pub event_log_head_sequence: u64,
}

/// Logged at join: membership survives handover through the mirror.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionMemberRecord {
    pub node_id: NodeId,
    /// Handover succession order (lower = earlier).
    pub join_order: u32,
    pub node_descriptor: NodeDescriptor,
    /// d_ii of the ranging mic, metres (per-model table).
    pub self_path_length_m: f32,
    /// Appended in protocol minor 3: the joiner's `JoinRequest.display_name`,
    /// logged so mirrors and successor hosts can name the phone.
    /// `serde(default)` only helps self-describing formats (JSON); postcard
    /// ignores it, so every phone must run this minor (`field_message`).
    #[serde(default)]
    pub display_name: Option<String>,
    /// Appended in protocol minor 4: the member's
    /// `JoinRequest.available_classifier_model_ids`.
    #[serde(default)]
    pub available_classifier_model_ids: Vec<u16>,
}

/// Node -> host (and logged): audio route, gap, mute or thermal change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeStatusChange {
    pub node_id: NodeId,
    pub local_sequence: u64,
    pub change: NodeStatusChangeCode,
    pub device_sample_index: u64,
}

/// Array node or stereo phone -> host: world bearing of another node's
/// chirp. Locks the layout's chirality (picks the real one of its two
/// mirror images).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChirpDirectionReport {
    pub round_id: u32,
    pub reporting_node_id: NodeId,
    pub emitter_node_id: NodeId,
    /// Counter-clockwise from east, degrees.
    pub world_azimuth_deg: f32,
    pub azimuth_standard_deviation_deg: f32,
}

/// Phones within a few metres of each other that can all run one model
/// share that model's duty.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassificationClump {
    /// The audio model whose duty is shared (its embedding-only chain stages,
    /// e.g. the drone head on YAMNet, follow it). Every member can run it.
    pub classifier_model_id: u16,
    /// Duty order: slot k of the rota belongs to `member_node_ids[k % n]`.
    pub member_node_ids: Vec<NodeId>,
}

/// Host -> island: round-robin classification inside chirp-ranged clumps,
/// dealt only while a clump member is warm (empty `clumps` withdraws it).
/// A node runs a clump's model on a window when some slot within
/// `slot_boundary_margin_milliseconds` of the window start, on the island
/// reference clock, is its rank (`floor(reference_s / slot_s) % n`); a
/// model with no clump containing the node always runs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClassificationRota {
    pub island_id: u32,
    pub rota_epoch: u32,
    pub slot_duration_milliseconds: u32,
    pub slot_boundary_margin_milliseconds: u32,
    pub clumps: Vec<ClassificationClump>,
}

/// Host -> session (and logged): the session changed transport, so no
/// detection is lost silently.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransportNotice {
    pub host_node_id: NodeId,
    pub transport: SessionTransportCode,
    pub reason: SessionChangeReasonCode,
    /// Clip fetching is off on this transport (constrained or detection-only).
    pub clip_fetch_enabled: bool,
}
