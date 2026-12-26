//! Sans-IO node and host state machines of Field Mode, MinimapPR's ad-hoc
//! phone microphone network: session membership, chirp scheduling, clock sync
//! rounds, classification duty, clip exchange and the host's localization and
//! bird-entity pipeline.
//!
//! Available with the default-on `field-mode` feature.
//!
//! Every state machine takes `(now_ms, input)` plus injected capabilities
//! (audio window access on a node, a clip-set localizer on the host) and
//! returns actions: messages to send, chirps to emit, transport switches. No
//! async runtime, threads, wall clock or randomness live here, so an Android
//! app, a WASM web app, a Linux array host and the MinimapPR mesh simulator
//! all drive identical logic.
//!
//! `now_ms` is the device's coarse monotonic session clock (OS clock): it
//! drives timers and coarse scheduling only. Every TDOA-relevant time is a
//! sample index on a node's own 48 kHz audio clock, mapped through the clock
//! models of each acoustic island (a group of phones synced to one another) in
//! [`clock_mapping`].
//!
//! Host-to-node state (clock models, islands, classification rota, transport
//! notices, entity updates, detections) flows through the replicated event log
//! ([`event_log`]); a node's copy doubles as the detection acknowledgement and
//! as the state a successor host restores from ([`host_restoration`]).

pub mod arrival_time_localizer;
pub mod call_attribution;
pub mod call_pipeline;
pub mod call_pipeline_types;
pub mod call_solve;
mod call_rescore_localizers;
pub mod chirality_cue;
pub mod chirp_scheduler;
pub mod classification_rota;
pub mod clip_budget;
pub mod clip_readiness_measurement;
pub mod clock_mapping;
pub mod config;
pub mod couple_bearing;
pub mod couple_tdoa_picks;
pub mod detection_outbox;
pub mod device_motion;
pub mod event_log;
pub mod event_matcher;
pub mod fix_contour;
pub mod host_classification_rota;
mod host_couple_bearing;
pub mod host_entity_restoration;
pub mod host_entity_tracking;
mod host_entity_call_attribution;
#[cfg(test)]
mod host_entity_position_tests;
pub mod host_membership;
pub mod host_message_handling;
pub mod host_restoration;
pub mod host_state_machine;
mod host_sync_island_records;
pub mod host_sync_pipeline;
pub mod host_transport_policy;
pub mod island_anchor;
pub mod island_round_solver;
pub mod island_sync_engine;
pub mod layout_frames;
pub mod local_tangent_plane;
pub mod message_routing;
pub mod node_audio_window;
pub mod node_classification_duty;
pub mod node_host_link;
pub mod node_message_handling;
pub mod node_state_machine;
pub mod node_window_rescore;
mod node_thermal_latch;
#[cfg(test)]
mod node_thermal_latch_tests;
#[cfg(feature = "flac-codec")]
pub mod onset_clip_alignment;
#[cfg(feature = "flac-codec")]
pub mod onset_clip_set_localizer;
#[cfg(test)]
mod node_chirp_schedule_tests;
#[cfg(test)]
mod node_split_brain_tests;
pub mod readiness_selection;
pub mod regionally_uncertain_labels;
pub mod round_diagnostics;
pub mod session_clock_alignment;
pub mod session_settings_application;
#[cfg(test)]
mod session_settings_application_tests;
pub mod speaker_geometry;
pub mod srp_seed_refiner;

use crate::protocol::{FieldMessage, NodeId};

/// Coarse session clock in milliseconds (timers only, never TDOA).
pub type MeshMilliseconds = u64;

/// Who a message is for. The transport resolves `Node` through the relay
/// or the local hotspot; `AllNodes` is a host broadcast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageRecipient {
    Node(NodeId),
    AllNodes,
}

/// Clips travel below control messages (chunked by the transport).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrafficClass {
    Control,
    Bulk,
}

/// One message a state machine wants sent.
#[derive(Debug, Clone, PartialEq)]
pub struct OutboundMessage {
    pub recipient: MessageRecipient,
    pub message: FieldMessage,
    pub traffic_class: TrafficClass,
}

impl OutboundMessage {
    pub fn control(recipient: MessageRecipient, message: FieldMessage) -> Self {
        Self {
            recipient,
            message,
            traffic_class: TrafficClass::Control,
        }
    }

    pub fn bulk(recipient: MessageRecipient, message: FieldMessage) -> Self {
        Self {
            recipient,
            message,
            traffic_class: TrafficClass::Bulk,
        }
    }
}

/// Idempotency key of a detection: `(node_id, local_sequence)`.
pub type DetectionKey = (NodeId, u64);
