//! Kind 36 `SessionSettings` through two real devices: the host's chirp
//! (band, duration, temperature, schedule) and classifier members reach a
//! joiner configured differently, which ranges only with the host's chirp,
//! notices the adoption and the model it lacks, and follows a later epoch.

mod support;

use minimappr_core::sync::chirp_waveform::ChirpBand;
use minimappr_ffi::chirp_waveforms::FieldChirpWaveformSpec;
use minimappr_ffi::mesh_device::{FieldDeviceNotice, FieldMeshDevice};
use minimappr_ffi::mesh_device_classification::{FieldClassificationWindow, FieldSpeciesScore};
use minimappr_ffi::mesh_device_session_region::FieldSessionRegion;
use minimappr_ffi::mesh_device_session_settings::FieldSessionClassifierMember;
use minimappr_ffi::mesh_tuning::FieldMeshTuning;
use minimappr_ffi::reportable_sound_category_ffi::FieldReportableSoundCategory;
use minimappr_ffi::stage1_detector::FieldStage1Mode;
use minimappr_ffi::sync_status::FieldDeviceRole;
use support::synthetic_acoustic_pair::{PairWorld, PhoneWorld};
use support::two_phone_session::{setup, tuning, DISTANCE_M, HOST_NODE_ID, JOINER_NODE_ID, SECOND_NS, SELF_PATH_M, SESSION_ID, STEP_NS};

const BIRDNET: u16 = 3;
const YAMNET: u16 = 4;
const DRONE_HEAD: u16 = 5;

fn host_tuning() -> FieldMeshTuning {
    let joiner = tuning();
    FieldMeshTuning {
        air_temperature_c: 5.0,
        waveform: FieldChirpWaveformSpec { band_low_hz: 11_000.0, band_high_hz: 17_000.0, duration_s: 0.04, ..joiner.waveform },
        ..joiner
    }
}

fn member(classifier_model_id: u16, min_confidence: f32) -> FieldSessionClassifierMember {
    FieldSessionClassifierMember { classifier_model_id, min_confidence, min_frame_fraction: None, ambient_margin: None, min_mean_confidence: None, min_winning_frame_count: None }
}

fn phone_world(device: FieldMeshDevice, offset_ns: i64, ppm: f64, capture_start_s: f64) -> PhoneWorld {
    PhoneWorld {
        device,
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

/// Host on `host_tuning()` with BirdNET + YAMNet; joiner on the default
/// tuning with BirdNET only. The world plays the host's chirp physics.
fn mismatched_world() -> PairWorld {
    let host_offset_ns = 10_800 * SECOND_NS;
    let joiner_offset_ns = 2_460 * SECOND_NS + 123_456_789;
    let host_setup = { let mut host = setup(HOST_NODE_ID, FieldDeviceRole::Host, SESSION_ID, true); host.available_classifier_model_ids = vec![BIRDNET, YAMNET]; host };
    let host = FieldMeshDevice::new(host_setup, host_tuning(), host_offset_ns, Some(vec![member(BIRDNET, 0.3), member(YAMNET, 0.4)])).expect("host");
    let joiner = FieldMeshDevice::new(setup(JOINER_NODE_ID, FieldDeviceRole::Joiner, [0; 16], true), tuning(), joiner_offset_ns, None).expect("joiner");
    let physics = host_tuning();
    let band = ChirpBand { low_hz: physics.waveform.band_low_hz, high_hz: physics.waveform.band_high_hz };
    let phones = vec![phone_world(host, host_offset_ns, 60.0, 0.013), phone_world(joiner, joiner_offset_ns, -60.0, 0.37)];
    let mut world = PairWorld::new(phones, DISTANCE_M, SELF_PATH_M, physics.speed_of_sound_mps(), band, physics.waveform.duration_s);
    for phone in 0..2 {
        let actions = world.phones[phone].device.set_transport_link_up(world.phones[phone].local_ns(0), true);
        world.handle_actions(phone, actions);
    }
    world
}

#[test]
fn host_chirp_settings_reach_the_joiner_before_it_ranges() {
    let mut world = mismatched_world();
    let host_settings = world.phones[0].device.session_settings().expect("a host runs its own settings from the start");
    assert_eq!(host_settings.settings_epoch, 1);
    assert!(host_settings.locally_missing_classifier_model_ids.is_empty());
    assert!(world.phones[1].device.session_settings().is_none(), "nothing adopted before joining");

    world.run_until(30 * SECOND_NS, STEP_NS);
    let joiner_settings = world.phones[1].device.session_settings().expect("joiner adopted the host's settings");
    assert_eq!(joiner_settings.waveform, host_settings.waveform);
    assert_eq!(joiner_settings.air_temperature_c, 5.0);
    assert_eq!(joiner_settings.classifier_members, host_settings.classifier_members);
    assert_eq!(joiner_settings.locally_missing_classifier_model_ids, vec![YAMNET]);
    let notices = &world.phones[1].notices;
    assert!(notices.contains(&FieldDeviceNotice::SessionSettingsApplied), "{notices:?}");
    assert!(notices.contains(&FieldDeviceNotice::SessionModelMissing), "{notices:?}");

    let host = world.phones[0].device.sync_status();
    let joiner = world.phones[1].device.sync_status();
    assert!(joiner.joined, "{joiner:?}");
    let range_m = host.peers.iter().find(|peer| peer.node_id == JOINER_NODE_ID).and_then(|peer| peer.range_m).expect("range");
    assert!((range_m - DISTANCE_M).abs() < 0.01, "range {range_m} m with the host's chirp and 5 °C sound speed");
    let last_round = joiner.last_local_round.expect("joiner heard a round");
    assert!(last_round.slots.iter().all(|slot| slot.detected), "joiner searched for its own chirp: {last_round:?}");

    let picture = world.phones[0].device.session_picture(world.phones[0].local_ns(world.true_now_ns));
    let joiner_node = picture.nodes.iter().find(|node| node.node_id == JOINER_NODE_ID).expect("joiner in picture");
    assert_eq!(joiner_node.available_classifier_model_ids, vec![BIRDNET]);
}

#[test]
fn a_later_epoch_from_the_host_reaches_the_joiner() {
    let mut world = mismatched_world();
    world.run_until(20 * SECOND_NS, STEP_NS);
    let changed = FieldMeshTuning { periodic_round_interval_ms: 6_000, ..host_tuning() };
    let published = world.phones[0].device.update_session_settings(changed, vec![FieldReportableSoundCategory::Birds, FieldReportableSoundCategory::Drone], vec![member(BIRDNET, 0.5), member(YAMNET, 0.4), member(DRONE_HEAD, 0.5)]).expect("host publishes");
    assert_eq!(published.settings_epoch, 2);
    world.run_until(30 * SECOND_NS, STEP_NS);
    let joiner_settings = world.phones[1].device.session_settings().expect("adopted");
    assert_eq!((joiner_settings.settings_epoch, joiner_settings.periodic_round_interval_ms), (2, 6_000));
    assert_eq!(joiner_settings.reportable_sound_categories, vec![FieldReportableSoundCategory::Birds, FieldReportableSoundCategory::Drone]);
    assert_eq!(joiner_settings.stage1_modes, vec![FieldStage1Mode::Birds, FieldStage1Mode::LowBand]);
    assert_eq!(joiner_settings.locally_missing_classifier_model_ids, vec![YAMNET, DRONE_HEAD]);
    let error = world.phones[1].device.update_session_settings(host_tuning(), vec![FieldReportableSoundCategory::Birds], Vec::new());
    assert!(error.is_err(), "a joiner cannot publish");
}

/// The host's coarse region reaches the joiner (which has no fix of its
/// own) as a later epoch, without a settings notice or a chirp rebuild.
#[test]
fn the_host_region_reaches_a_joiner_silently() {
    let mut world = mismatched_world();
    world.run_until(20 * SECOND_NS, STEP_NS);
    let notices_before = world.phones[1].notices.len();
    let host_fix = FieldSessionRegion { latitude_degrees: 44.987, longitude_degrees: -93.258, birdnet_week: 45 };
    let region = world.phones[0].device.publish_session_region(Some(host_fix)).expect("host publishes").expect("region");
    world.run_until(30 * SECOND_NS, STEP_NS);
    let joiner_settings = world.phones[1].device.session_settings().expect("adopted");
    assert_eq!(joiner_settings.settings_epoch, 2);
    assert_eq!(joiner_settings.session_region, Some(region));
    let new_notices = &world.phones[1].notices[notices_before..];
    assert!(!new_notices.contains(&FieldDeviceNotice::SessionSettingsApplied), "{new_notices:?}");
    assert!(world.phones[1].device.publish_session_region(Some(host_fix)).is_err(), "a joiner cannot publish");
}

#[test]
fn hosts_alone_choose_members_and_they_must_be_known_models() {
    let joiner_setup = setup(JOINER_NODE_ID, FieldDeviceRole::Joiner, [0; 16], true);
    assert!(FieldMeshDevice::new(joiner_setup, tuning(), 0, Some(vec![member(BIRDNET, 0.3)])).is_err());
    let host_setup = setup(HOST_NODE_ID, FieldDeviceRole::Host, SESSION_ID, true);
    assert!(FieldMeshDevice::new(host_setup.clone(), tuning(), 0, Some(vec![member(9, 0.3)])).is_err());
    assert!(FieldMeshDevice::new(host_setup, tuning(), 0, Some(vec![member(BIRDNET, 1.5)])).is_err());
}

#[test]
fn model_windows_and_reports_follow_the_model_id() {
    let host = FieldMeshDevice::new(setup(HOST_NODE_ID, FieldDeviceRole::Host, SESSION_ID, true), tuning(), 0, None).expect("host");
    let quiet_tone: Vec<u8> = (0..48_000 * 4).flat_map(|index: i32| (((index as f32 * 0.07).sin() * 300.0) as i16).to_le_bytes()).collect();
    host.push_capture_block(0, quiet_tone).expect("capture");
    let three_seconds = 3 * 48_000;
    let birdnet = host.classification_window_pcm_le_f32_for_model(0, three_seconds, BIRDNET).unwrap();
    assert_eq!(birdnet, host.classification_window_pcm_le_f32(0, three_seconds).unwrap());
    let yamnet = host.classification_window_pcm_le_f32_for_model(0, three_seconds, YAMNET).unwrap();
    assert_eq!(yamnet.len(), 3 * 16_000 * 4);
    let samples: Vec<f32> = yamnet.chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())).collect();
    let rms = (samples.iter().map(|sample| f64::from(*sample).powi(2)).sum::<f64>() / samples.len() as f64).sqrt();
    // A quiet tone (~-46 dBFS) is boosted to the -20 dBFS target, under the 32x cap.
    assert!((20.0 * rms.log10() + 20.0).abs() < 0.5, "conditioned rms {rms}");
    assert!(host.classification_window_pcm_le_f32_for_model(0, three_seconds, DRONE_HEAD).is_err());

    let window = FieldClassificationWindow {
        first_device_sample_index: 0,
        sample_count: three_seconds,
        stage1_contrast_db: 9.0,
        active_band_low_hz: 1_000.0,
        active_band_high_hz: 4_000.0,
        anchor_onset_device_sample_index: None,
        onset_device_sample_indices: Vec::new(),
    };
    let birdnet_label = FieldSpeciesScore { label_id: 811, score: 0.9 };
    let yamnet_label = FieldSpeciesScore { label_id: (1 << 24) | 300, score: 0.9 };
    assert!(host.report_classification(0, window.clone(), vec![yamnet_label], BIRDNET).is_err(), "label from another model");
    assert!(host.report_classification(0, window.clone(), vec![yamnet_label], YAMNET).is_ok());
    assert!(host.report_classification(0, window, vec![birdnet_label], BIRDNET).is_ok());
}
