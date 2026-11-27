//! FFI surface v4 end to end: classification windows (parity with the PWA's
//! scheduler), fake-classifier reports → DetectionEvents in the log, and a
//! two-phone couple bearing that reaches host and joiner session pictures.

mod support;

use std::collections::VecDeque;

use minimappr_core::field_classification::{ClassificationWindowConfig, ClassificationWindowScheduler};
use minimappr_core::stage1::{Stage1Configuration, Stage1DetectionMode, Stage1Detector};
use minimappr_ffi::mesh_device::FieldMeshDevice;
use minimappr_ffi::mesh_device_classification::FieldSpeciesScore;
use minimappr_ffi::session_picture::FieldSessionPicture;
use minimappr_ffi::stage1_detector::FieldStage1Event;
use minimappr_ffi::sync_status::FieldDeviceRole;
use support::synthetic_acoustic_pair::BirdCall;
use support::two_phone_session::{setup, tuning, world_with_classifiers, DISTANCE_M, HOST_NODE_ID, JOINER_NODE_ID, SECOND_NS, SESSION_ID, STEP_NS};

const ROBIN_LABEL_ID: u32 = 811;
const ROBIN_SCORE: f32 = 0.82;
const CAPTURE_RATE_HZ: u32 = 48_000;
const BLOCK_SAMPLES: usize = 960;
/// The PWA's rolling buffer (`field_configuration::ROLLING_BUFFER_SECONDS`).
const PWA_ROLLING_BUFFER_SECONDS: usize = 12;
const BIRDNET_WINDOW_SAMPLES_AT_32_KHZ: usize = 96_000;

/// A tone burst every few seconds over faint noise, as PCM16.
fn bursty_capture(seconds: usize) -> Vec<i16> {
    let mut noise_state: u32 = 0x1234_5678;
    (0..seconds * CAPTURE_RATE_HZ as usize)
        .map(|n| {
            noise_state ^= noise_state << 13;
            noise_state ^= noise_state >> 17;
            noise_state ^= noise_state << 5;
            let t = n as f64 / f64::from(CAPTURE_RATE_HZ);
            let in_burst = (t % 4.0) > 1.0 && (t % 4.0) < 1.6 || (t > 9.0 && t < 15.0);
            let tone = if in_burst { 0.2 * (std::f64::consts::TAU * 3_200.0 * t).sin() } else { 0.0 };
            let noise = (f64::from(noise_state) / f64::from(u32::MAX) - 0.5) * 0.004;
            ((tone + noise) * 32_767.0) as i16
        })
        .collect()
}

/// The PWA's `Stage1CapturePipeline` driver: float chunks, a 12 s deque, the
/// shared scheduler. Returns window first indices.
fn pwa_window_starts(capture: &[i16]) -> Vec<u64> {
    let mut configuration = Stage1Configuration::for_mode(Stage1DetectionMode::Birds);
    configuration.input_sample_rate_hz = CAPTURE_RATE_HZ;
    let mut detector = Stage1Detector::new(configuration);
    let mut scheduler = ClassificationWindowScheduler::new(CAPTURE_RATE_HZ, &ClassificationWindowConfig::default());
    let capacity = PWA_ROLLING_BUFFER_SECONDS * CAPTURE_RATE_HZ as usize;
    let mut buffer: VecDeque<f32> = VecDeque::new();
    let mut buffer_first = 0u64;
    let mut starts = Vec::new();
    for (chunk_index, chunk) in capture.chunks(BLOCK_SAMPLES).enumerate() {
        let first = (chunk_index * BLOCK_SAMPLES) as u64;
        let floats: Vec<f32> = chunk.iter().map(|&sample| f32::from(sample) / 32_768.0).collect();
        buffer.extend(floats.iter().copied());
        let overflow = buffer.len().saturating_sub(capacity);
        buffer.drain(..overflow);
        buffer_first += overflow as u64;
        let events = detector.process_block(first, &floats);
        scheduler.observe_stage1_events(&events);
        if let Some(window) = scheduler.take_due_window(buffer_first, buffer_first + buffer.len() as u64, detector.trigger_is_open()) {
            starts.push(window.first_device_sample_index);
        }
    }
    starts
}

#[test]
fn classification_windows_match_the_pwa_scheduler_and_resample_to_birdnet_input() {
    let capture = bursty_capture(24);
    let device = FieldMeshDevice::new(setup(HOST_NODE_ID, FieldDeviceRole::Host, SESSION_ID, true), tuning(), 0).expect("device");
    let mut ffi_windows = Vec::new();
    for (chunk_index, chunk) in capture.chunks(BLOCK_SAMPLES).enumerate() {
        let bytes: Vec<u8> = chunk.iter().flat_map(|sample| sample.to_le_bytes()).collect();
        for event in device.push_capture_block((chunk_index * BLOCK_SAMPLES) as u64, bytes).expect("block") {
            if let FieldStage1Event::ClassificationWindowReady { first_device_sample_index, sample_count, on_duty, .. } = event {
                assert!(on_duty, "no rota in a one-phone session: always on duty");
                ffi_windows.push((first_device_sample_index, sample_count));
            }
        }
    }
    let pwa_starts = pwa_window_starts(&capture);
    assert!(pwa_starts.len() >= 4, "bursts must schedule windows: {pwa_starts:?}");
    assert_eq!(ffi_windows.iter().map(|(first, _)| *first).collect::<Vec<_>>(), pwa_starts);
    assert!(ffi_windows.iter().all(|(_, count)| *count == 3 * CAPTURE_RATE_HZ));
    let (first, count) = *ffi_windows.last().expect("window");
    assert_eq!(device.classification_window_pcm(first, count).expect("buffered").len(), BIRDNET_WINDOW_SAMPLES_AT_32_KHZ);
    assert!(device.classification_window_pcm(u64::MAX - 10, count).is_err(), "unbuffered window is an error, not silence");
}

/// Far-field-equivalent cone angle of the exact TDOA (phone 0 = node A at
/// the origin, phone 1 = node B at (d, 0)): cos θ = c·τ / d, τ = t_A − t_B.
fn true_cone_angle_rad(source: [f64; 2]) -> f64 {
    let range_a = source[0].hypot(source[1]);
    let range_b = (source[0] - DISTANCE_M).hypot(source[1]);
    ((range_a - range_b) / DISTANCE_M).clamp(-1.0, 1.0).acos()
}

fn assert_couple_picture(picture: &FieldSessionPicture, source: [f64; 2], who: &str) {
    let bearing = picture.couple_bearings.last().unwrap_or_else(|| panic!("{who}: no couple bearing: {picture:#?}"));
    assert_eq!((bearing.node_a, bearing.node_b), (HOST_NODE_ID, JOINER_NODE_ID), "{who}");
    assert_eq!(bearing.nearer_node, Some(JOINER_NODE_ID), "{who}: the source is toward B");
    assert!(bearing.tdoa_s > 0.0, "{who}: τ = t_A − t_B > 0 toward B");
    let error = (bearing.cone_angle_rad - true_cone_angle_rad(source)).abs();
    assert!(error < (3.0 * bearing.cone_sigma_rad).max(0.05), "{who}: cone {} vs truth {} (σ {}): {bearing:#?}", bearing.cone_angle_rad, true_cone_angle_rad(source), bearing.cone_sigma_rad);
    assert!((bearing.baseline_m - DISTANCE_M).abs() < 0.05, "{who}: baseline {}", bearing.baseline_m);
    assert_eq!(bearing.label_id, Some(ROBIN_LABEL_ID), "{who}");
    assert!(bearing.bird_entity_id.is_some(), "{who}: bound to an entity");
    assert!(!bearing.hyperbola_points.is_empty(), "{who}");
    assert!(bearing.centre_session_time_ns.is_some(), "{who}: session time of the call");
    let detection = picture.recent_detections.last().unwrap_or_else(|| panic!("{who}: no detection"));
    assert_eq!(detection.label_id, Some(ROBIN_LABEL_ID));
    assert!(detection.session_time_ns.is_some(), "{who}: detection session time: {detection:#?}");
    assert!(picture.entities.iter().any(|entity| Some(entity.bird_entity_id) == bearing.bird_entity_id), "{who}: entity in picture");
    assert_eq!(picture.nodes.len(), 2, "{who}");
    assert!(picture.session_time_ns.is_some());
}

#[test]
fn couple_bearing_from_classified_calls_reaches_host_and_joiner_pictures() {
    let mut world = world_with_classifiers([0; 16], true);
    for phone in &mut world.phones {
        phone.fake_classification = Some(FieldSpeciesScore { label_id: ROBIN_LABEL_ID, score: ROBIN_SCORE });
    }
    // 8 m from the couple's midpoint, 45° off the A → B line toward B.
    let angle = std::f64::consts::FRAC_PI_4;
    let source = [DISTANCE_M / 2.0 + 8.0 * angle.cos(), 8.0 * angle.sin()];
    for start_s in [20.0, 27.0, 34.0] {
        world.bird_calls.push(BirdCall { true_start_s: start_s, position_m: source, amplitude: 0.05 });
    }
    world.run_until(45 * SECOND_NS, STEP_NS);
    assert!(world.phones.iter().any(|phone| !phone.classified_window_sample_counts.is_empty()), "nobody classified");
    assert!(world.phones.iter().flat_map(|phone| &phone.classified_window_sample_counts).all(|&count| count == BIRDNET_WINDOW_SAMPLES_AT_32_KHZ));
    let host_local = world.phones[0].local_ns(world.true_now_ns);
    let joiner_local = world.phones[1].local_ns(world.true_now_ns);
    let host_picture = world.phones[0].device.session_picture(host_local);
    let joiner_picture = world.phones[1].device.session_picture(joiner_local);
    assert_couple_picture(&host_picture, source, "host");
    assert_couple_picture(&joiner_picture, source, "joiner");
    assert_eq!(host_picture.couple_bearings, joiner_picture.couple_bearings.iter().map(|bearing| {
        // Session-time conversions run on each phone's own clocks.
        let mut own = bearing.clone();
        own.centre_session_time_ns = host_picture.couple_bearings.iter().find(|b| b.call_id == bearing.call_id).and_then(|b| b.centre_session_time_ns);
        own
    }).collect::<Vec<_>>(), "host and joiner mirror the same bearings");
    let session_time_disagreement_ns = (host_picture.recent_detections[0].session_time_ns.unwrap() - joiner_picture.recent_detections[0].session_time_ns.unwrap()).abs();
    assert!(session_time_disagreement_ns < 5_000_000, "detection session time differs by {session_time_disagreement_ns} ns between phones");
}

#[test]
fn a_joiner_before_clock_lock_refuses_classification_reports() {
    use minimappr_ffi::error::FieldFfiError;
    use minimappr_ffi::mesh_device_classification::FieldClassificationWindow;
    let joiner = FieldMeshDevice::new(setup(JOINER_NODE_ID, FieldDeviceRole::Joiner, [0; 16], true), tuning(), 0).expect("device");
    let window = FieldClassificationWindow { first_device_sample_index: 0, sample_count: 144_000, stage1_contrast_db: 12.0, active_band_low_hz: 2_000.0, active_band_high_hz: 5_000.0 };
    let result = joiner.report_classification(0, window, vec![FieldSpeciesScore { label_id: ROBIN_LABEL_ID, score: ROBIN_SCORE }]);
    assert!(matches!(result, Err(FieldFfiError::NotInSession { .. })), "{result:?}");
    let empty = joiner.report_classification(0, window, Vec::new());
    assert!(matches!(empty, Err(FieldFfiError::InvalidArgument { .. })));
    assert!(joiner.session_picture(0).couple_bearings.is_empty());
}
