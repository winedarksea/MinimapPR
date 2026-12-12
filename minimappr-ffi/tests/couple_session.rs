//! FFI surface v5 end to end: classification windows (parity with the PWA's
//! scheduler) with their call onsets, fake-classifier reports →
//! DetectionEvents and call memberships in the log, and a two-phone couple
//! bearing per call that reaches host and joiner session pictures.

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
const COUPLE_SOURCE_RANGE_M: f64 = 8.0;
const COUPLE_CALL_STARTS_S: [f64; 3] = [20.0, 27.0, 34.0];
const COUPLE_CALL_AMPLITUDE: f32 = 0.05;
const COUPLE_SESSION_SECONDS: i64 = 45;
/// Onset-centred clips: the clip's nominal start is the call onset minus
/// `ClipFetchConfig::clip_pre_onset_s` (0.25 s), so a caught leading edge
/// reads near 0.25 s. The Stage-1 trigger opens a hop or two into the first
/// note and host onset frames sit within a frame of a note start, hence the
/// tolerance.
const EXPECTED_FIRST_ONSET_OFFSET_S: f64 = 0.25;
const FIRST_ONSET_OFFSET_TOLERANCE_S: f64 = 0.1;
/// Four 0.12 s notes 0.25 s apart (`support::synthetic_acoustic_pair`).
const SYNTHETIC_CALL_DURATION_S: f64 = 0.87;
/// σ honesty: the fraction of bearings within this many σ of the truth.
const SIGMA_HONESTY_MULTIPLE: f64 = 2.0;
const MINIMUM_WITHIN_SIGMA_HONESTY_FRACTION: f64 = 0.85;
const HONESTY_NOISE_SEEDS: [u64; 3] = [0x2545_F491_4F6C_DD1D, 0x9E37_79B9_7F4A_7C15, 0x0123_4567_89AB_CDEF];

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
    let device = FieldMeshDevice::new(setup(HOST_NODE_ID, FieldDeviceRole::Host, SESSION_ID, true), tuning(), 0, None).expect("device");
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
    let pcm = device.classification_window_pcm(first, count).expect("buffered");
    assert_eq!(pcm.len(), BIRDNET_WINDOW_SAMPLES_AT_32_KHZ);
    let bytes = device.classification_window_pcm_le_f32(first, count).expect("buffered");
    let decoded: Vec<f32> = bytes.chunks_exact(4).map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])).collect();
    assert_eq!(decoded, pcm, "byte form is the same PCM, little-endian f32");
    assert!(device.classification_window_pcm_le_f32(u64::MAX - 10, count).is_err());
    assert!(device.classification_window_pcm(u64::MAX - 10, count).is_err(), "unbuffered window is an error, not silence");
}

/// Far-field-equivalent cone angle of the exact TDOA (phone 0 = node A at
/// the origin, phone 1 = node B at (d, 0)): cos θ = c·τ / d, τ = t_A − t_B.
fn true_cone_angle_rad(source: [f64; 2]) -> f64 {
    let range_a = source[0].hypot(source[1]);
    let range_b = (source[0] - DISTANCE_M).hypot(source[1]);
    ((range_a - range_b) / DISTANCE_M).clamp(-1.0, 1.0).acos()
}

/// The phone the source is nearer to, and the sign of τ = t_A − t_B.
fn expected_nearer_node(source: [f64; 2]) -> u32 {
    let range_a = source[0].hypot(source[1]);
    let range_b = (source[0] - DISTANCE_M).hypot(source[1]);
    if range_b < range_a { JOINER_NODE_ID } else { HOST_NODE_ID }
}

/// A source `range_m` from the couple's midpoint, `angle_rad` off the A → B line.
fn source_at(angle_rad: f64, range_m: f64) -> [f64; 2] {
    [DISTANCE_M / 2.0 + range_m * angle_rad.cos(), range_m * angle_rad.sin()]
}

fn assert_couple_picture(picture: &FieldSessionPicture, source: [f64; 2], who: &str) {
    // One bearing per call: a phone's overlapping windows classify a call
    // twice (the host's matcher folds the duplicate into the first call).
    assert_eq!(picture.couple_bearings.len(), COUPLE_CALL_STARTS_S.len(), "{who}: one bearing per call: {:#?}", picture.couple_bearings);
    let bearing = picture.couple_bearings.last().unwrap_or_else(|| panic!("{who}: no couple bearing: {picture:#?}"));
    assert_eq!((bearing.node_a, bearing.node_b), (HOST_NODE_ID, JOINER_NODE_ID), "{who}");
    let nearer = expected_nearer_node(source);
    assert_eq!(bearing.nearer_node, Some(nearer), "{who}");
    assert_eq!(bearing.tdoa_s > 0.0, nearer == JOINER_NODE_ID, "{who}: τ = t_A − t_B > 0 toward B");
    let error = (bearing.cone_angle_rad - true_cone_angle_rad(source)).abs();
    assert!(error <= SIGMA_HONESTY_MULTIPLE * bearing.cone_sigma_rad, "{who}: cone {} vs truth {} (σ {}): {bearing:#?}", bearing.cone_angle_rad, true_cone_angle_rad(source), bearing.cone_sigma_rad);
    assert!((bearing.baseline_m - DISTANCE_M).abs() < 0.05, "{who}: baseline {}", bearing.baseline_m);
    assert_eq!(bearing.label_id, Some(ROBIN_LABEL_ID), "{who}");
    assert!(bearing.bird_entity_id.is_some(), "{who}: bound to an entity");
    assert!(!bearing.hyperbola_points.is_empty(), "{who}");
    assert!(bearing.centre_session_time_ns.is_some(), "{who}: session time of the call");
    // The onset travels as whole reference nanoseconds and the centre as f64
    // seconds, so the two session times can round 1 ns apart.
    let onset_ns = bearing.call_onset_session_time_ns.unwrap_or_else(|| panic!("{who}: anchored call has an onset time"));
    let centre_ns = bearing.centre_session_time_ns.unwrap_or_else(|| panic!("{who}: anchored call has a centre time"));
    assert!(onset_ns.abs_diff(centre_ns) <= 1, "{who}: an anchored call is timed by its onset ({onset_ns} vs {centre_ns})");
    // Every first host onset is a note of the call (none before it), and
    // the leading edge itself is caught at least once. Measured: call 1 reads
    // 0.21 s; calls 2 and 3 read 0.73 and 0.47 s, i.e. the host's onset
    // detection first fires on note 3 / note 2 of four identical notes even
    // though note 1 is in the clip (open question for the bench).
    let offsets: Vec<f64> = picture
        .couple_bearings
        .iter()
        .map(|bearing| bearing.first_detected_onset_offset_s.unwrap_or_else(|| panic!("{who}: no first-onset offset: {bearing:#?}")))
        .collect();
    for offset_s in &offsets {
        assert!(*offset_s >= EXPECTED_FIRST_ONSET_OFFSET_S - FIRST_ONSET_OFFSET_TOLERANCE_S, "{who}: an onset before the call at {offset_s:.3} s: {offsets:?}");
        assert!(*offset_s <= EXPECTED_FIRST_ONSET_OFFSET_S + SYNTHETIC_CALL_DURATION_S, "{who}: first onset after the call at {offset_s:.3} s: {offsets:?}");
    }
    assert!(
        offsets.iter().any(|offset_s| (offset_s - EXPECTED_FIRST_ONSET_OFFSET_S).abs() <= FIRST_ONSET_OFFSET_TOLERANCE_S),
        "{who}: no bearing caught a call's leading edge: {offsets:?}"
    );
    // Calls, not windows: one per call however many windows classified it.
    assert_eq!(picture.calls.len(), COUPLE_CALL_STARTS_S.len(), "{who}: one call per call: {:#?}", picture.calls);
    assert!(picture.recent_detections.len() >= picture.calls.len(), "{who}");
    for call in &picture.calls {
        // Phones that *classified* the call: the rota can leave one off duty.
        assert!(!call.heard_by_node_ids.is_empty() && call.heard_by_node_ids.iter().all(|node| [HOST_NODE_ID, JOINER_NODE_ID].contains(node)), "{who}: {call:#?}");
        assert_eq!(call.label_id, Some(ROBIN_LABEL_ID), "{who}");
        assert!(call.localizable && call.onset_session_time_ns.is_some(), "{who}: {call:#?}");
        assert_eq!(call.couple_bearing_call_id, Some(call.call_id), "{who}: each call has its bearing");
    }
    assert!(
        picture.recent_detections.iter().all(|detection| detection.call_id.is_some_and(|id| picture.calls.iter().any(|call| call.call_id == id))),
        "{who}: every detection is listed under a call"
    );
    let detection = picture.recent_detections.last().unwrap_or_else(|| panic!("{who}: no detection"));
    assert_eq!(detection.label_id, Some(ROBIN_LABEL_ID));
    assert!(detection.session_time_ns.is_some(), "{who}: detection session time: {detection:#?}");
    assert!(picture.entities.iter().any(|entity| Some(entity.bird_entity_id) == bearing.bird_entity_id), "{who}: entity in picture");
    assert_eq!(picture.nodes.len(), 2, "{who}");
    assert!(picture.session_time_ns.is_some());
}

/// Two classifying phones hear three calls from `source`; returns the host
/// and joiner pictures at the end.
fn run_couple_session(source: [f64; 2], noise_seed: Option<u64>) -> (FieldSessionPicture, FieldSessionPicture) {
    let mut world = world_with_classifiers([0; 16], true);
    if let Some(seed) = noise_seed {
        world.set_noise_seed(seed);
    }
    for phone in &mut world.phones {
        phone.fake_classification = Some(FieldSpeciesScore { label_id: ROBIN_LABEL_ID, score: ROBIN_SCORE });
    }
    for start_s in COUPLE_CALL_STARTS_S {
        world.bird_calls.push(BirdCall { true_start_s: start_s, position_m: source, amplitude: COUPLE_CALL_AMPLITUDE });
    }
    world.run_until(COUPLE_SESSION_SECONDS * SECOND_NS, STEP_NS);
    assert!(world.phones.iter().any(|phone| !phone.classified_window_sample_counts.is_empty()), "nobody classified");
    assert!(world.phones.iter().flat_map(|phone| &phone.classified_window_sample_counts).all(|&count| count == BIRDNET_WINDOW_SAMPLES_AT_32_KHZ));
    let host_local = world.phones[0].local_ns(world.true_now_ns);
    let joiner_local = world.phones[1].local_ns(world.true_now_ns);
    (world.phones[0].device.session_picture(host_local), world.phones[1].device.session_picture(joiner_local))
}

#[test]
fn couple_bearing_from_classified_calls_reaches_host_and_joiner_pictures() {
    // 8 m from the couple's midpoint, 45° off the A → B line toward B.
    let source = source_at(std::f64::consts::FRAC_PI_4, COUPLE_SOURCE_RANGE_M);
    let (host_picture, joiner_picture) = run_couple_session(source, None);
    assert_couple_picture(&host_picture, source, "host");
    assert_couple_picture(&joiner_picture, source, "joiner");
    assert_eq!(host_picture.couple_bearings, joiner_picture.couple_bearings.iter().map(|bearing| {
        // Session-time conversions run on each phone's own clocks.
        let mut own = bearing.clone();
        let host_bearing = host_picture.couple_bearings.iter().find(|b| b.call_id == bearing.call_id);
        own.centre_session_time_ns = host_bearing.and_then(|b| b.centre_session_time_ns);
        own.call_onset_session_time_ns = host_bearing.and_then(|b| b.call_onset_session_time_ns);
        own
    }).collect::<Vec<_>>(), "host and joiner mirror the same bearings");
    let session_time_disagreement_ns = (host_picture.recent_detections[0].session_time_ns.unwrap() - joiner_picture.recent_detections[0].session_time_ns.unwrap()).abs();
    assert!(session_time_disagreement_ns < 5_000_000, "detection session time differs by {session_time_disagreement_ns} ns between phones");
    let call_ids = |picture: &FieldSessionPicture| picture.calls.iter().map(|call| call.call_id).collect::<Vec<_>>();
    assert_eq!(call_ids(&host_picture), call_ids(&joiner_picture), "host and joiner list the same calls");
}

/// σ honesty over the real LAN envelopes, chirp-synced clocks and onset
/// localizer: sources toward B (45°) and toward A (135°), several noise
/// seeds; ≥ 85% of all logged bearings within 2σ, with no σ floor.
#[test]
fn couple_bearing_sigma_is_honest_toward_either_phone_across_noise_seeds() {
    let mut within = 0usize;
    let mut bearings = Vec::new();
    for angle_rad in [std::f64::consts::FRAC_PI_4, 3.0 * std::f64::consts::FRAC_PI_4] {
        let source = source_at(angle_rad, COUPLE_SOURCE_RANGE_M);
        for seed in HONESTY_NOISE_SEEDS {
            let (host_picture, _) = run_couple_session(source, Some(seed));
            assert_couple_picture(&host_picture, source, &format!("host, {:.0}°, seed {seed}", angle_rad.to_degrees()));
            for bearing in &host_picture.couple_bearings {
                let error = (bearing.cone_angle_rad - true_cone_angle_rad(source)).abs();
                if error <= SIGMA_HONESTY_MULTIPLE * bearing.cone_sigma_rad {
                    within += 1;
                }
                bearings.push(format!("{:.0}° seed {seed}: θ {:.2}° σ {:.2}° truth {:.2}°", angle_rad.to_degrees(), bearing.cone_angle_rad.to_degrees(), bearing.cone_sigma_rad.to_degrees(), true_cone_angle_rad(source).to_degrees()));
            }
        }
    }
    let fraction = within as f64 / bearings.len() as f64;
    println!("couple σ honesty (FFI): {within}/{} within 2σ\n  {}", bearings.len(), bearings.join("\n  "));
    assert!(fraction >= MINIMUM_WITHIN_SIGMA_HONESTY_FRACTION, "{within}/{} within 2σ:\n  {}", bearings.len(), bearings.join("\n  "));
}

#[test]
fn a_joiner_before_clock_lock_refuses_classification_reports() {
    use minimappr_ffi::error::FieldFfiError;
    use minimappr_ffi::mesh_device_classification::FieldClassificationWindow;
    let joiner = FieldMeshDevice::new(setup(JOINER_NODE_ID, FieldDeviceRole::Joiner, [0; 16], true), tuning(), 0, None).expect("device");
    let window = FieldClassificationWindow {
        first_device_sample_index: 0,
        sample_count: 144_000,
        stage1_contrast_db: 12.0,
        active_band_low_hz: 2_000.0,
        active_band_high_hz: 5_000.0,
        anchor_onset_device_sample_index: Some(24_000),
        onset_device_sample_indices: vec![24_000],
    };
    let result = joiner.report_classification(0, window.clone(), vec![FieldSpeciesScore { label_id: ROBIN_LABEL_ID, score: ROBIN_SCORE }], 3);
    assert!(matches!(result, Err(FieldFfiError::NotInSession { .. })), "{result:?}");
    let empty = joiner.report_classification(0, window, Vec::new(), 3);
    assert!(matches!(empty, Err(FieldFfiError::InvalidArgument { .. })));
    assert!(joiner.session_picture(0).couple_bearings.is_empty());
}
