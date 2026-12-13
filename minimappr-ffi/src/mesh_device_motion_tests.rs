//! `report_motion` end to end: the verdict reaches the host's membership
//! through heartbeats, stale reports withdraw it, bad samples are dropped
//! singly, and the frames reach clips (classifier rules: core
//! `device_motion` tests).

use minimappr_core::clip_codec::DecimationFilterId;
use minimappr_core::mesh::config::ClipFetchConfig;
use minimappr_core::mesh::node_state_machine::NodeAudioWindowSource;
use minimappr_core::protocol::NodeId;

use super::*;
use crate::mesh_device::FieldDeviceSetup;
use crate::mesh_tuning::default_field_mesh_tuning;
use crate::reportable_sound_category_ffi::FieldReportableSoundCategory;
use crate::sync_status::FieldDeviceRole;

const HOST_NODE_ID: u32 = 7;
const SECOND_NS: i64 = 1_000_000_000;
const CAPTURE_SAMPLE_RATE_HZ: i64 = 48_000;
const CAPTURE_BLOCK_SAMPLES: u64 = 4_800;
const FRAME_INTERVAL_NS: i64 = 250_000_000;
const WALKING_ACCELERATION_M_PER_S2: f32 = 1.5;
/// ~1.8 steps/s.
const STEP_INTERVAL_NS: i64 = 550_000_000;
/// Long enough for several heartbeats (5 s interval).
const SETTLE_SECONDS: i64 = 12;

fn steps_from(start_ns: i64, end_ns: i64) -> Vec<i64> {
    (start_ns..end_ns).step_by(STEP_INTERVAL_NS as usize).collect()
}

fn walking_samples(start_ns: i64, end_ns: i64) -> Vec<FieldMotionSample> {
    (start_ns..end_ns)
        .step_by(FRAME_INTERVAL_NS as usize)
        .map(|at_ns| FieldMotionSample {
            sample_local_ns: at_ns,
            linear_acceleration_m_per_s2: vec![WALKING_ACCELERATION_M_PER_S2, 0.0, 0.0],
            orientation_wxyz: None,
        })
        .collect()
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
        reportable_sound_categories: vec![FieldReportableSoundCategory::Birds],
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

/// One report per second over `[start_ns, end_ns)`; frames and/or steps.
fn report_seconds(device: &FieldMeshDevice, start_ns: i64, end_ns: i64, with_frames: bool, with_steps: bool) {
    for second_start_ns in (start_ns..end_ns).step_by(SECOND_NS as usize) {
        let second_end_ns = second_start_ns + SECOND_NS;
        let samples = if with_frames { walking_samples(second_start_ns, second_end_ns) } else { Vec::new() };
        let steps = if with_steps { steps_from(second_start_ns, second_end_ns) } else { Vec::new() };
        device.report_motion(second_end_ns, samples, steps).expect("valid motion");
        device.tick(second_end_ns);
    }
}

fn tick_seconds(device: &FieldMeshDevice, start_ns: i64, seconds: i64) -> i64 {
    let mut now_ns = start_ns;
    for _ in 0..seconds {
        now_ns += SECOND_NS;
        device.tick(now_ns);
    }
    now_ns
}

#[test]
fn reported_walking_reaches_the_host_through_heartbeats() {
    let device = host_device();
    let now_ns = tick_seconds(&device, SECOND_NS, SETTLE_SECONDS);
    assert_eq!(host_view_of_own_motion(&device), Some(MotionState::Still), "a silent phone stays Still");
    report_seconds(&device, now_ns, now_ns + SETTLE_SECONDS * SECOND_NS, true, true);
    assert_eq!(host_view_of_own_motion(&device), Some(MotionState::Walking));
}

#[test]
fn a_phone_with_only_a_step_detector_still_reports_walking() {
    let device = host_device();
    let now_ns = tick_seconds(&device, SECOND_NS, 1);
    report_seconds(&device, now_ns, now_ns + SETTLE_SECONDS * SECOND_NS, false, true);
    assert_eq!(host_view_of_own_motion(&device), Some(MotionState::Walking));
}

#[test]
fn a_verdict_whose_reports_stop_is_withdrawn_to_unknown() {
    let device = host_device();
    let start_ns = tick_seconds(&device, SECOND_NS, 1);
    let walked_until_ns = start_ns + SETTLE_SECONDS * SECOND_NS;
    report_seconds(&device, start_ns, walked_until_ns, true, true);
    assert_eq!(host_view_of_own_motion(&device), Some(MotionState::Walking));
    tick_seconds(&device, walked_until_ns, SETTLE_SECONDS);
    assert_eq!(host_view_of_own_motion(&device), Some(MotionState::Unknown), "no reports: not kept as Walking");
}

#[test]
fn non_finite_samples_are_dropped_singly_and_counted() {
    let device = host_device();
    let mut samples = walking_samples(0, SECOND_NS);
    samples[1].linear_acceleration_m_per_s2[0] = f32::NAN;
    samples[2].orientation_wxyz = Some(vec![f32::INFINITY, 0.0, 0.0, 0.0]);
    assert!(device.report_motion(SECOND_NS, samples, Vec::new()).is_ok(), "the batch is kept");
    assert_eq!(device.lock().motion.dropped_non_finite_samples, 2);
    let short = FieldMotionSample { sample_local_ns: 0, linear_acceleration_m_per_s2: vec![0.0; 2], orientation_wxyz: None };
    assert!(device.report_motion(SECOND_NS, vec![short], Vec::new()).is_err(), "a malformed sample is a shell bug");
}

/// Capture anchored at local 1 s: device sample = (local − 1 s) × 48 kHz.
fn anchored_capturing_device(capture_seconds: u64) -> FieldMeshDevice {
    let device = host_device();
    device.report_capture_timestamp(0, SECOND_NS);
    device.report_capture_timestamp(10 * CAPTURE_SAMPLE_RATE_HZ as u64, 11 * SECOND_NS);
    let block = vec![0u8; 2 * CAPTURE_BLOCK_SAMPLES as usize];
    for block_index in 0..capture_seconds * CAPTURE_SAMPLE_RATE_HZ as u64 / CAPTURE_BLOCK_SAMPLES {
        device.push_capture_block(block_index * CAPTURE_BLOCK_SAMPLES, block.clone()).expect("block");
    }
    device
}

fn clip_frames(device: &FieldMeshDevice, first_second: i64, seconds: i64) -> Vec<SensorFrameSample> {
    let first = (first_second * CAPTURE_SAMPLE_RATE_HZ) as u64;
    let count = (seconds * CAPTURE_SAMPLE_RATE_HZ) as u32;
    let clip = device.lock().buffer.encode_clip(first, count, DecimationFilterId::BirdBandWithRumbleCut.wire_byte()).expect("clip");
    let span = first..first + u64::from(count);
    assert!(clip.sensor_frames.iter().all(|frame| span.contains(&frame.device_sample_index)));
    clip.sensor_frames
}

#[test]
fn reported_frames_ride_on_the_clip_of_their_span() {
    let device = anchored_capturing_device(10);
    report_seconds(&device, SECOND_NS, 9 * SECOND_NS, true, true);
    let frames = clip_frames(&device, 2, 2);
    assert_eq!(frames.len(), (2 * SECOND_NS / FRAME_INTERVAL_NS) as usize, "4 frames/s over a 2 s clip");
    assert!(frames.iter().all(|frame| frame.linear_acceleration_m_per_s2[0] == WALKING_ACCELERATION_M_PER_S2));
}

#[test]
fn a_clip_cut_before_its_last_frames_arrive_still_reads_as_walked() {
    // Frames up to device second 7; the clip runs to second 8 (the next
    // batch has not arrived yet).
    let device = anchored_capturing_device(10);
    report_seconds(&device, SECOND_NS, 8 * SECOND_NS, true, true);
    let frames = clip_frames(&device, 6, 2);
    assert_eq!(frames.len(), (2 * SECOND_NS / FRAME_INTERVAL_NS) as usize, "the uncovered second is held, not lost");
    let mean_square = frames.iter().map(|frame| frame.linear_acceleration_m_per_s2[0].powi(2)).sum::<f32>() / frames.len() as f32;
    assert!(mean_square.sqrt() > ClipFetchConfig::default().walking_linear_acceleration_threshold_m_per_s2);
}
