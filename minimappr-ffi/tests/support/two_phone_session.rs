//! The two-phone session most FFI tests start from: a host and a joiner
//! with unrelated monotonic epochs and ±60 ppm crystals, links up.

use minimappr_core::sync::chirp_waveform::ChirpBand;
use minimappr_ffi::mesh_device::{FieldDeviceSetup, FieldMeshDevice};
use minimappr_ffi::mesh_tuning::{default_field_mesh_tuning, FieldMeshTuning};
use minimappr_ffi::reportable_sound_category_ffi::FieldReportableSoundCategory;
use minimappr_ffi::sync_status::FieldDeviceRole;

use super::synthetic_acoustic_pair::{PairWorld, PhoneWorld};

pub const HOST_NODE_ID: u32 = 0x1111_0001;
pub const JOINER_NODE_ID: u32 = 0x2222_0002;
pub const SESSION_ID: [u8; 16] = [7; 16];
pub const DISTANCE_M: f64 = 3.0;
/// The FFI's default d_ii for an unknown model (`IslandSyncConfig`).
pub const SELF_PATH_M: f64 = 0.02;
pub const STEP_NS: i64 = 10_000_000;
pub const SECOND_NS: i64 = 1_000_000_000;

pub fn tuning() -> FieldMeshTuning {
    FieldMeshTuning { periodic_round_interval_ms: 3_000, ..default_field_mesh_tuning() }
}

pub fn setup(node_id: u32, role: FieldDeviceRole, session_id: [u8; 16], can_classify: bool) -> FieldDeviceSetup {
    FieldDeviceSetup {
        node_id,
        session_id: session_id.to_vec(),
        role,
        platform_name: "synthetic".into(),
        app_version: "test".into(),
        can_classify,
        can_emit_chirps: true,
        reportable_sound_categories: vec![FieldReportableSoundCategory::Birds],
        rolling_buffer_seconds: 20,
        display_name: Some(display_name_for(node_id)),
        transport: None,
        available_classifier_model_ids: vec![3],
    }
}

/// The user-set name each test phone joins with (picture `display_name`).
pub fn display_name_for(node_id: u32) -> String {
    format!("Phone {node_id}")
}

pub fn phone(node_id: u32, role: FieldDeviceRole, session_id: [u8; 16], offset_ns: i64, ppm: f64, capture_start_s: f64, can_classify: bool) -> PhoneWorld {
    PhoneWorld {
        device: FieldMeshDevice::new(setup(node_id, role, session_id, can_classify), tuning(), offset_ns, None).expect("device"),
        monotonic_offset_ns: offset_ns,
        capture_start_true_s: capture_start_s,
        audio_rate_ppm: ppm,
        next_sample_index: 0,
        skip_emission_ids: Vec::new(),
        skipped_emissions: 0,
        stage1_events: Vec::new(),
        fake_classification: None,
        fake_apart_classification: None,
        classified_window_sample_counts: Vec::new(),
        notices: Vec::new(),
    }
}

pub fn world(joiner_session_id: [u8; 16]) -> PairWorld {
    world_with_classifiers(joiner_session_id, false)
}

/// `can_classify` phones are on the classification rota (mic-only ones never are).
pub fn world_with_classifiers(joiner_session_id: [u8; 16], can_classify: bool) -> PairWorld {
    let tuning = tuning();
    let band = ChirpBand { low_hz: tuning.waveform.band_low_hz, high_hz: tuning.waveform.band_high_hz };
    let phones = vec![
        // Host booted ~3 h before the test's true zero, joiner ~41 min.
        phone(HOST_NODE_ID, FieldDeviceRole::Host, SESSION_ID, 10_800 * SECOND_NS, 60.0, 0.013, can_classify),
        phone(JOINER_NODE_ID, FieldDeviceRole::Joiner, joiner_session_id, 2_460 * SECOND_NS + 123_456_789, -60.0, 0.37, can_classify),
    ];
    let mut world = PairWorld::new(phones, DISTANCE_M, SELF_PATH_M, tuning.speed_of_sound_mps(), band, tuning.waveform.duration_s);
    for phone in 0..2 {
        let actions = world.phones[phone].device.set_transport_link_up(world.phones[phone].local_ns(0), true);
        world.handle_actions(phone, actions);
    }
    world
}

