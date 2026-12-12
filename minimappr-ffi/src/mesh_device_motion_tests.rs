//! Motion classifier verdicts, and `report_motion` end to end: the state
//! reaches the host's membership through heartbeats and the frames reach
//! clips.

use minimappr_core::clip_codec::DecimationFilterId;
use minimappr_core::mesh::node_state_machine::NodeAudioWindowSource;
use minimappr_core::protocol::NodeId;

use super::*;
use crate::mesh_device::FieldDeviceSetup;
use crate::mesh_tuning::default_field_mesh_tuning;
use crate::stage1_detector::FieldStage1Mode;
use crate::sync_status::FieldDeviceRole;

const HOST_NODE_ID: u32 = 7;
const SECOND_NS: i64 = 1_000_000_000;
const CAPTURE_SAMPLE_RATE_HZ: i64 = 48_000;
const FRAME_INTERVAL_NS: i64 = 250_000_000;
const STILL_ACCELERATION_M_PER_S2: f32 = 0.05;
const HANDLING_ACCELERATION_M_PER_S2: f32 = 2.0;
const WALKING_ACCELERATION_M_PER_S2: f32 = 1.5;
/// ~1.8 steps/s.
const STEP_INTERVAL_NS: i64 = 550_000_000;

fn frames_from(start_ns: i64, end_ns: i64, magnitude: f32) -> Vec<(i64, f32)> {
    (start_ns..end_ns).step_by(FRAME_INTERVAL_NS as usize).map(|at_ns| (at_ns, magnitude)).collect()
}

fn steps_from(start_ns: i64, end_ns: i64) -> Vec<i64> {
    (start_ns..end_ns).step_by(STEP_INTERVAL_NS as usize).collect()
}

#[test]
fn a_phone_on_a_table_is_still() {
    let mut classifier = MotionClassifier::new(MotionClassifierConfig::default());
    let verdict = classifier.observe(4 * SECOND_NS, &frames_from(0, 4 * SECOND_NS, STILL_ACCELERATION_M_PER_S2), &[]);
    assert_eq!(verdict, Some(MotionState::Still));
}

#[test]
fn steps_read_as_walking_and_stop_reading_so_after_the_window() {
    let mut classifier = MotionClassifier::new(MotionClassifierConfig::default());
    let walking = classifier.observe(
        4 * SECOND_NS,
        &frames_from(0, 4 * SECOND_NS, WALKING_ACCELERATION_M_PER_S2),
        &steps_from(0, 4 * SECOND_NS),
    );
    assert_eq!(walking, Some(MotionState::Walking));
    let stopped = classifier.observe(9 * SECOND_NS, &frames_from(4 * SECOND_NS, 9 * SECOND_NS, STILL_ACCELERATION_M_PER_S2), &[]);
    assert_eq!(stopped, Some(MotionState::Still), "old steps and shaking leave the window");
}

#[test]
fn shaking_without_steps_is_handling_and_gentle_holding_is_not() {
    let config = MotionClassifierConfig::default();
    let shaking = vec![HANDLING_ACCELERATION_M_PER_S2; 16];
    assert_eq!(classify_motion(&shaking, 0, &config), Some(MotionState::Handling));
    let holding = vec![config.handling_minimum_rms_linear_acceleration_m_per_s2 * 0.5; 16];
    assert_eq!(classify_motion(&holding, 0, &config), Some(MotionState::Still));
    assert_eq!(classify_motion(&shaking, config.walking_minimum_steps_in_window, &config), Some(MotionState::Walking));
}

#[test]
fn too_few_frames_give_no_verdict() {
    let config = MotionClassifierConfig::default();
    let few = vec![HANDLING_ACCELERATION_M_PER_S2; config.minimum_frames_for_verdict - 1];
    assert_eq!(classify_motion(&few, 10, &config), None);
}

#[test]
fn the_ring_keeps_its_length_and_slices_by_device_index() {
    let mut ring = SensorFrameRing::new(3);
    for device_sample_index in [0, 10, 20, 30] {
        ring.push(SensorFrameSample {
            device_sample_index,
            orientation_quaternion: UNKNOWN_ORIENTATION_IDENTITY_WXYZ,
            linear_acceleration_m_per_s2: [0.0; 3],
            pressure_hectopascal: None,
        });
    }
    let kept: Vec<u64> = ring.frames_in_device_range(0, u64::MAX).iter().map(|frame| frame.device_sample_index).collect();
    assert_eq!(kept, vec![10, 20, 30]);
    assert_eq!(ring.frames_in_device_range(15, 30).len(), 1);
}

fn host_device() -> FieldMeshDevice {
    let setup = FieldDeviceSetup {
        node_id: HOST_NODE_ID,
        session_id: vec![0x5A; 16],
        role: FieldDeviceRole::Host,
        platform_name: "synthetic".into(),
        app_version: "test".into(),
        can_classify: false,
        can_emit_chirps: true,
        stage1_mode: FieldStage1Mode::Birds,
        rolling_buffer_seconds: 20,
        display_name: None,
        transport: None,
        available_classifier_model_ids: vec![3],
    };
    FieldMeshDevice::new(setup, default_field_mesh_tuning(), SECOND_NS, None).expect("host device")
}

fn host_view_of_own_motion(device: &FieldMeshDevice) -> Option<MotionState> {
    let state = device.lock();
    state.host.as_ref()?.membership.members.get(&NodeId(HOST_NODE_ID)).map(|member| member.motion_state)
}

/// Walking samples and steps over `[start_ns, end_ns)`, one report per second.
fn report_walking(device: &FieldMeshDevice, start_ns: i64, end_ns: i64) {
    for second_start_ns in (start_ns..end_ns).step_by(SECOND_NS as usize) {
        let second_end_ns = second_start_ns + SECOND_NS;
        let samples = (second_start_ns..second_end_ns)
            .step_by(FRAME_INTERVAL_NS as usize)
            .map(|at_ns| FieldMotionSample {
                sample_local_ns: at_ns,
                linear_acceleration_m_per_s2: vec![WALKING_ACCELERATION_M_PER_S2, 0.0, 0.0],
                orientation_wxyz: None,
            })
            .collect();
        device.report_motion(second_end_ns, samples, steps_from(second_start_ns, second_end_ns)).expect("valid motion");
        device.tick(second_end_ns);
    }
}

#[test]
fn reported_walking_reaches_the_host_through_heartbeats() {
    let device = host_device();
    let mut now_ns = SECOND_NS;
    for _ in 0..12 {
        now_ns += SECOND_NS;
        device.tick(now_ns);
    }
    assert_eq!(host_view_of_own_motion(&device), Some(MotionState::Still), "a silent phone stays Still");
    report_walking(&device, now_ns, now_ns + 12 * SECOND_NS);
    assert_eq!(host_view_of_own_motion(&device), Some(MotionState::Walking));
}

#[test]
fn reported_frames_ride_on_the_clip_of_their_span() {
    let device = host_device();
    // Capture started at local 1 s: device sample = (local − 1 s) × 48 kHz.
    device.report_capture_timestamp(0, SECOND_NS);
    device.report_capture_timestamp(10 * CAPTURE_SAMPLE_RATE_HZ as u64, 11 * SECOND_NS);
    let block = vec![0u8; 2 * 4_800];
    for block_index in 0..100u64 {
        device.push_capture_block(block_index * 4_800, block.clone()).expect("block");
    }
    report_walking(&device, SECOND_NS, 9 * SECOND_NS);
    let clip_first_sample = (2 * CAPTURE_SAMPLE_RATE_HZ) as u64;
    let clip_sample_count = (2 * CAPTURE_SAMPLE_RATE_HZ) as u32;
    let clip = device
        .lock()
        .buffer
        .encode_clip(clip_first_sample, clip_sample_count, DecimationFilterId::BirdBandWithRumbleCut.wire_byte())
        .expect("clip");
    let expected_frames = (2 * SECOND_NS / FRAME_INTERVAL_NS) as usize;
    assert_eq!(clip.sensor_frames.len(), expected_frames, "4 frames/s over a 2 s clip");
    let clip_span = clip_first_sample..clip_first_sample + u64::from(clip_sample_count);
    assert!(clip.sensor_frames.iter().all(|frame| clip_span.contains(&frame.device_sample_index)));
    assert!(clip.sensor_frames.iter().all(|frame| frame.linear_acceleration_m_per_s2[0] == WALKING_ACCELERATION_M_PER_S2));
}

#[test]
fn malformed_samples_are_refused() {
    let device = host_device();
    let short = FieldMotionSample { sample_local_ns: 0, linear_acceleration_m_per_s2: vec![0.0; 2], orientation_wxyz: None };
    assert!(device.report_motion(SECOND_NS, vec![short], Vec::new()).is_err());
    let not_finite = FieldMotionSample { sample_local_ns: 0, linear_acceleration_m_per_s2: vec![f32::NAN, 0.0, 0.0], orientation_wxyz: None };
    assert!(device.report_motion(SECOND_NS, vec![not_finite], Vec::new()).is_err());
}
