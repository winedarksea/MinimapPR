//! Sound categories on a real device: a 700 Hz tone after 3 s of noise
//! opens a classification window only when the session reports a low-band
//! category (Drone); a 3 kHz tone opens one either way. A later settings
//! epoch that adds Drone starts the low-band trigger on the host.

mod support;

use minimappr_ffi::mesh_device::FieldMeshDevice;
use minimappr_ffi::mesh_device_session_settings::FieldSessionClassifierMember;
use minimappr_ffi::reportable_sound_category_ffi::{classifier_model_ids_for_sound_categories, FieldReportableSoundCategory};
use minimappr_ffi::stage1_detector::{FieldStage1Event, FieldStage1Mode};
use minimappr_ffi::sync_status::FieldDeviceRole;
use support::two_phone_session::{setup, tuning, HOST_NODE_ID, SECOND_NS, SESSION_ID};

const CAPTURE_SAMPLE_RATE_HZ: f64 = 48_000.0;
const BLOCK_SAMPLES: usize = 960;
const NOISE_LEAD_SECONDS: f64 = 3.0;
const TONE_SECONDS: f64 = 1.0;
const TRAILING_SECONDS: f64 = 4.0;
const TONE_TAPER_SECONDS: f64 = 0.1;
/// Noise and tone each about -50 dBFS RMS (PCM16 units).
const NOISE_PEAK_PCM16: f64 = 180.0;
const TONE_PEAK_PCM16: f64 = 145.0;

/// Deterministic uniform noise (an LCG): the trigger only needs a floor.
fn noise_samples(count: usize) -> Vec<f64> {
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * NOISE_PEAK_PCM16
        })
        .collect()
}

fn tone_after_noise(tone_hz: f64) -> Vec<i16> {
    let total = ((NOISE_LEAD_SECONDS + TONE_SECONDS + TRAILING_SECONDS) * CAPTURE_SAMPLE_RATE_HZ) as usize;
    let mut signal = noise_samples(total);
    let start = (NOISE_LEAD_SECONDS * CAPTURE_SAMPLE_RATE_HZ) as usize;
    let length = (TONE_SECONDS * CAPTURE_SAMPLE_RATE_HZ) as usize;
    let taper = TONE_TAPER_SECONDS * CAPTURE_SAMPLE_RATE_HZ;
    for offset in 0..length {
        let edge = offset.min(length - 1 - offset) as f64;
        let gain = if edge >= taper { 1.0 } else { 0.5 - 0.5 * (std::f64::consts::PI * edge / taper).cos() };
        signal[start + offset] += gain * TONE_PEAK_PCM16 * (2.0 * std::f64::consts::PI * tone_hz * offset as f64 / CAPTURE_SAMPLE_RATE_HZ).sin();
    }
    signal.into_iter().map(|value| value.round() as i16).collect()
}

/// One member per model the categories need, at a 0.5 threshold.
fn members_for(categories: &[FieldReportableSoundCategory]) -> Vec<FieldSessionClassifierMember> {
    classifier_model_ids_for_sound_categories(categories.to_vec())
        .into_iter()
        .map(|classifier_model_id| FieldSessionClassifierMember {
            classifier_model_id,
            min_confidence: 0.5,
            min_frame_fraction: None,
            ambient_margin: None,
            min_mean_confidence: None,
            min_winning_frame_count: None,
        })
        .collect()
}

fn host(categories: Vec<FieldReportableSoundCategory>) -> FieldMeshDevice {
    let mut host_setup = setup(HOST_NODE_ID, FieldDeviceRole::Host, SESSION_ID, true);
    let members = members_for(&categories);
    host_setup.reportable_sound_categories = categories;
    FieldMeshDevice::new(host_setup, tuning(), SECOND_NS, Some(members)).expect("host")
}

fn windows_opened(device: &FieldMeshDevice, samples: &[i16]) -> usize {
    let mut windows = 0;
    for (block_index, block) in samples.chunks(BLOCK_SAMPLES).enumerate() {
        let bytes: Vec<u8> = block.iter().flat_map(|sample| sample.to_le_bytes()).collect();
        let events = device.push_capture_block((block_index * BLOCK_SAMPLES) as u64, bytes).expect("capture block");
        windows += events.iter().filter(|event| matches!(event, FieldStage1Event::ClassificationWindowReady { .. })).count();
    }
    windows
}

#[test]
fn a_700_hz_tone_opens_a_window_only_when_a_low_band_category_is_selected() {
    let birds_only = host(vec![FieldReportableSoundCategory::Birds]);
    assert_eq!(windows_opened(&birds_only, &tone_after_noise(700.0)), 0, "the Birds trigger stays closed at 700 Hz");
    let birds_and_drone = host(vec![FieldReportableSoundCategory::Birds, FieldReportableSoundCategory::Drone]);
    assert!(windows_opened(&birds_and_drone, &tone_after_noise(700.0)) >= 1, "the low-band trigger opens a window");
}

#[test]
fn a_3_khz_tone_opens_a_window_with_or_without_the_low_band() {
    for categories in [vec![FieldReportableSoundCategory::Birds], vec![FieldReportableSoundCategory::Birds, FieldReportableSoundCategory::Drone]] {
        let device = host(categories.clone());
        assert!(windows_opened(&device, &tone_after_noise(3_000.0)) >= 1, "{categories:?}");
    }
}

#[test]
fn a_settings_epoch_adding_drone_starts_the_low_band_trigger() {
    let device = host(vec![FieldReportableSoundCategory::Birds]);
    assert_eq!(device.session_settings().expect("host settings").stage1_modes, vec![FieldStage1Mode::Birds]);
    let birds_and_drone = vec![FieldReportableSoundCategory::Birds, FieldReportableSoundCategory::Drone];
    let published = device.update_session_settings(tuning(), birds_and_drone.clone(), members_for(&birds_and_drone)).expect("host publishes");
    assert_eq!(published.stage1_modes, vec![FieldStage1Mode::Birds, FieldStage1Mode::LowBand]);
    assert!(windows_opened(&device, &tone_after_noise(700.0)) >= 1);
    assert!(device.update_session_settings(tuning(), Vec::new(), Vec::new()).is_err(), "a session reports at least one category");
}

#[test]
fn a_category_without_its_models_is_refused() {
    let mut drone_setup = setup(HOST_NODE_ID, FieldDeviceRole::Host, SESSION_ID, true);
    drone_setup.reportable_sound_categories = vec![FieldReportableSoundCategory::Birds, FieldReportableSoundCategory::Drone];
    let birdnet_only = members_for(&[FieldReportableSoundCategory::Birds]);
    assert!(FieldMeshDevice::new(drone_setup, tuning(), SECOND_NS, Some(birdnet_only.clone())).is_err(), "nothing could name a drone");
    let device = host(vec![FieldReportableSoundCategory::Birds]);
    let refused = device.update_session_settings(tuning(), vec![FieldReportableSoundCategory::Drone], birdnet_only);
    assert!(refused.is_err());
}

#[test]
fn a_device_needs_at_least_one_category() {
    let mut empty = setup(HOST_NODE_ID, FieldDeviceRole::Host, SESSION_ID, true);
    empty.reportable_sound_categories = Vec::new();
    assert!(FieldMeshDevice::new(empty, tuning(), SECOND_NS, None).is_err());
}
