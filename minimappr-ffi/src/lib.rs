//! `minimappr-ffi`: the UniFFI surface the Field Mode KMP app (`field-app/`)
//! calls through Gobley-generated Kotlin bindings.
//!
//! Contract: a thin adapter, no logic of its own beyond type conversion and
//! the node's PCM rolling buffer. Capability groups:
//! - [`stage1_detector`]: the always-on Stage-1 trigger.
//! - [`clip_codec`]: 48 -> 24 kHz decimation + FLAC/MMCL clip encode/decode.
//! - [`protocol_frames`]: wire-frame inspection and canonical re-encoding.
//! - [`chirp_waveforms`] / [`chirp_detector`]: ranging chirp playback buffers and picks.
//! - [`mesh_device`]: one phone in a LAN session (node, optional host, session
//!   clock, chirp listener), stepped by the shell with local monotonic time.
//! - [`mesh_device_classification`]: classification windows, 32 kHz BirdNET
//!   input and classifier reports (v4; window call onsets v5).
//! - [`session_picture`]: nodes, entities, couple bearings, calls and
//!   detections from the mirrored event log (v4; calls v5).
//! - [`relay_link`] / [`relay_http_bodies`]: the cloud relay as a sealed
//!   tunnel for the same envelopes, SPAKE2 join codes and the relay's HTTP
//!   bodies (v6); [`mesh_device_setup`] picks the transport.
//! - [`mesh_device_session_settings`] / [`classifier_chain_ffi`] /
//!   [`mesh_tuning_limits`]: host-chosen session settings on the wire, the
//!   phone classifier chain and tuning validation (v6).
//! - [`mesh_device_motion`]: motion reports into the core's
//!   `device_motion` classifier and clip sensor-frame ring (v8).
//!
//! Field messages cross the boundary only as encoded frames (`Vec<u8>`), so
//! the message enum never has to be mirrored in UniFFI types.

pub mod chirp_detector;
pub mod chirp_waveforms;
pub mod clip_codec;
pub mod error;
pub mod capture_clock_anchor;
pub mod chirp_round_listener;
pub mod lan_envelope;
pub mod mesh_device;
pub mod classifier_chain_ffi;
pub mod mesh_device_classification;
pub mod mesh_device_rescore;
pub mod mesh_device_motion;
mod mesh_device_chirp_runtime;
pub mod mesh_device_session_region;
pub mod mesh_device_session_settings;
pub mod mesh_device_setup;
mod mesh_device_lan;
mod mesh_device_readiness;
mod mesh_device_routing;
mod mesh_device_solve_worker;
pub mod mesh_tuning;
pub mod mesh_tuning_limits;
pub mod sync_status;
pub mod node_rolling_audio_buffer;
pub mod pcm16_bytes;
pub mod protocol_frames;
pub mod reportable_sound_category_ffi;
pub mod relay_http_bodies;
pub mod relay_link;
mod relay_link_browser_peers;
mod relay_link_join_code;
pub mod relay_link_types;
pub mod session_label_names;
pub mod session_picture;
pub mod stage1_detector;

pub use error::FieldFfiError;

/// Version of this FFI surface; bump on any breaking signature change so the
/// shell can refuse a mismatched native library at startup.
/// 4: classification windows/reports, `session_picture`, `NotInSession` error.
/// 5: window call onset + onset list (`ClassificationWindowReady`,
///    `FieldClassificationWindow`), picture `calls`, detection call ids and
///    anchors, couple-bearing call onset and first-onset offset;
///    `FieldDeviceSetup.display_name`, `FieldPictureNode.display_name`,
///    `FieldDeviceNotice::ThermalRecovered`.
/// 6: `FieldRelayLink` + relay HTTP bodies, `FieldSessionTransport` on
///    `FieldDeviceSetup.transport`, `FieldFfiError::RelayLink`; session
///    settings (protocol minor 4): `session_classifier_members` constructor
///    argument, `session_settings()`, model-aware classification windows and
///    reports, tuning limits/validation, classifier chain functions, entity
///    position uncertainty (all additive within 6).
/// 7: `report_gnss_fix`, `FieldSyncStatus.member_gnss_fixes`.
/// 8: picture identity and contract: `bird_entity_id` on calls and
///    detections (+ `FieldPictureCall.bird_entity_ids`), entity
///    `relative_horizontal_sigma_m` (1σ, no anchor term), node clock
///    health, `FieldSessionPicture.islands` (layout age, chirality, clock
///    model age), `report_classifier_model_load_failed`. Later additions of
///    this review round stay within 8: reportable sound categories in place
///    of the session Stage-1 mode (`FieldDeviceSetup`, `FieldSessionSettings`,
///    `update_session_settings`), `FieldStage1Mode::LowBand`, drone-head
///    `min_winning_frame_count`, per-model-family best labels on picture calls;
///    `report_motion` + `FieldMotionSample` (motion state and clip sensor
///    frames); `ClassificationWindowReady.off_duty_classifier_model_ids`
///    (per-model classification rota); session region
///    (`publish_session_region`, `FieldSessionRegion`,
///    `FieldSessionSettings.session_region`); session label names
///    (`log_session_label_names`, `FieldSessionLabelName`,
///    `FieldSessionPicture.label_names`); remote rescore
///    (`FieldDeviceAction::RescoreSourceWindow`,
///    `rescore_window_pcm_le_f32_for_model`, `report_window_rescore`,
///    `report_window_rescore_failed`); relay usage caps
///    (`FieldRelayLink::on_connect_refused`,
///    `FieldRelayLinkEvent::RelaySessionCapReached`,
///    `FieldRelayLinkStatus.relay_session_cap_reached`,
///    `report_relay_session_cap_reached`,
///    `FieldDeviceNotice::SessionTransportSwitched`); `hello_session_id` on
///    LAN envelope routing; sound-category helpers
///    (`classifier_model_ids_for_sound_categories`,
///    `stage1_modes_for_sound_categories`, `reportable_sound_category_of_label`).
pub const FIELD_FFI_SURFACE_VERSION: u32 = 8;

/// Lets the shell verify the native library loaded and matches its bindings.
#[uniffi::export]
pub fn field_ffi_surface_version() -> u32 {
    FIELD_FFI_SURFACE_VERSION
}

uniffi::setup_scaffolding!();
