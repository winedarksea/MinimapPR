//! Tests for `dsp_impulse_detector_family`: the shared fixture
//! `tests/fixtures/impulse_detector_family_cases.json` (Python reference:
//! `ImpulseDetectorFamily`, generator `tests/impulse_detector_family_cases.py`)
//! and the opening over real frames.

use super::*;
use crate::{
    derived_cache::{DerivedCache, DerivedCacheConfig},
    dsp_worker::solve_layout_test_fixture::{tetra_nodes_layout, FIXTURE_SAMPLE_RATE_HZ},
    manifests::ManifestStore,
};
use minimappr_core::stage1::short_block_excess_decision::ShortBlockExcessDecision;
use serde_json::Value;

const IMPULSE_DETECTOR_FAMILY_CASES_JSON: &str =
    include_str!("../../tests/fixtures/impulse_detector_family_cases.json");
const FRAME_SAMPLES: usize = 320;
const QUIET_NOISE_RMS: f32 = 1.0e-4;
const CHIP_AMPLITUDE_OVER_FLOOR: f32 = 4.0;
const SOUND_SPEED_MPS: f32 = 343.0;

async fn worker_with(config: DspWorkerConfig) -> (DspWorker, tempfile::TempDir) {
    let storage = tempfile::tempdir().unwrap();
    let manifest_store = ManifestStore::new(storage.path());
    manifest_store.ensure_initialized().await.unwrap();
    let derived_cache = DerivedCache::new(
        storage.path(),
        DerivedCacheConfig {
            budget_bytes: 16_777_216,
            admission_reserve_bytes: 0,
        },
    );
    derived_cache.ensure_initialized().await.unwrap();
    let state: SharedDspState = Arc::new(RwLock::new(Default::default()));
    (DspWorker::new(manifest_store, derived_cache, config, state), storage)
}

fn impulse_config(enabled: bool) -> DspWorkerConfig {
    let mut config = DspWorkerConfig::default();
    let policy = config
        .detector_families
        .policies
        .policies
        .get_mut(&DetectorFamily::Impulse)
        .unwrap();
    policy.enabled = enabled;
    config
}

fn evidence_for<'frame>(windows: &'frame [Vec<f32>], layout: &'frame SolveSensorLayout) -> LocalizationTriggerEvidence<'frame> {
    LocalizationTriggerEvidence {
        windows,
        frame: TriggerFrame::default(),
        layout,
        sound_speed_mps: SOUND_SPEED_MPS,
    }
}

fn decision(fired: bool) -> ShortBlockExcessDecision {
    ShortBlockExcessDecision {
        fired,
        block_level_db: 0.0,
        floor_db: 0.0,
        required_excess_db: 0.0,
        warmed_up: true,
    }
}

fn seconds_to_ns(seconds: f64) -> i128 {
    (seconds * 1.0e9).round() as i128
}

#[tokio::test]
async fn family_sequences_match_the_python_reference() {
    let document: Value = serde_json::from_str(IMPULSE_DETECTOR_FAMILY_CASES_JSON).unwrap();
    let cases: Vec<&Value> = document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["kind"] == "family_sequence")
        .collect();
    assert!(!cases.is_empty());
    for case in cases {
        let parameters = &case["parameters"];
        let mut config = impulse_config(true);
        // The global clip settings never apply: the family sets both.
        {
            let policy = config
                .detector_families
                .policies
                .policies
                .get_mut(&DetectorFamily::Impulse)
                .unwrap();
            policy.solve_span_policy = serde_json::from_value(parameters["solve_span_policy"].clone()).unwrap();
            policy.solve_window_seconds = parameters["solve_window_seconds"].as_f64();
            policy.cooldown_seconds = parameters["cooldown_seconds"].as_f64();
            policy.classifier_clip_seconds = parameters["classifier_clip_seconds"].as_f64();
            policy.classifier_clip_pre_onset_seconds = parameters["classifier_clip_pre_onset_seconds"].as_f64();
        }
        let (mut worker, _storage) = worker_with(config.clone()).await;
        let policy = config.detector_families.policies.policy(DetectorFamily::Impulse).clone();
        let windows: Vec<Vec<f32>> = Vec::new();
        for (step_index, step) in case["steps"].as_array().unwrap().iter().enumerate() {
            let node_id = step["node_id"].as_str().unwrap();
            // One buffer per node: the Python family's per-node cooldown.
            let layout = tetra_nodes_layout(&[(node_id, [0.0, 0.0, 0.0])]);
            let gate_key = dispatch_gate_key(&format!("buffer-{node_id}"), FIXTURE_SAMPLE_RATE_HZ);
            let frame_seconds = step["frame_seconds"].as_f64().unwrap();
            let frame_start_ns = i128::from(step["frame_start_ns"].as_i64().unwrap());
            let frame_end_ns = frame_start_ns + seconds_to_ns(frame_seconds);
            let onset_offset_seconds = step["onset_offset_seconds"].as_f64();
            worker.localization_trigger.set_impulse_frame_evidence(
                node_id,
                ImpulseFrameEvidence {
                    frame_triggered: step["frame_triggered"].as_bool().unwrap(),
                    short_block: decision(step["short_block_fired"].as_bool().unwrap()),
                    onset_offset_seconds,
                    frame_seconds,
                },
            );
            let opening = worker.impulse_family_trigger_opening(
                &gate_key,
                frame_end_ns as u128,
                evidence_for(&windows, &layout),
            );
            let expected = &step["expected_opening"];
            assert_eq!(opening.is_some(), !expected.is_null(), "step {step_index}");
            if opening.is_none() {
                continue;
            }
            worker.commit_localization_trigger(
                &detector_family_gate_key(&gate_key, DetectorFamily::Impulse),
                frame_end_ns as u128,
                node_id,
            );
            let placement = family_event_solve_window_placement(
                opening,
                NodeFrameTrigger {
                    relatively_loud: false,
                    onset_offset_seconds: None,
                    impulse_onset_offset_seconds: onset_offset_seconds,
                    frame_seconds,
                    array_crossing_seconds: 0.0,
                    relative_trigger_warming_up: false,
                },
                frame_end_ns,
                0,
                &config,
                true,
            );
            assert_eq!(placement.window_seconds, policy.solve_window_seconds.unwrap());
            assert_eq!(
                placement.center_time_ns,
                i128::from(expected["solve_center_time_ns"].as_i64().unwrap()),
                "step {step_index}"
            );
            let onset_to_center = onset_to_solve_center_seconds(policy.solve_span_policy, placement.window_seconds).unwrap();
            let onset_ns = placement.center_time_ns - seconds_to_ns(onset_to_center);
            assert_eq!(onset_ns, i128::from(expected["onset_time_ns"].as_i64().unwrap()));
            let clip = event_classifier_clip_bounds(&policy, 3.0, 0.5, onset_ns);
            assert_eq!(clip.clip_start_ns, i128::from(expected["classifier_clip_start_ns"].as_i64().unwrap()));
            assert_eq!(clip.clip_end_ns, i128::from(expected["classifier_clip_end_ns"].as_i64().unwrap()));
        }
    }
}

fn white_noise(mut seed: u32, len: usize, rms: f32) -> Vec<f32> {
    let uniform_to_unit_rms = 3f32.sqrt();
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 as f32) / (i32::MAX as f32) * uniform_to_unit_rms * rms
        })
        .collect()
}

fn quiet_frame(seed: u32) -> Vec<Vec<f32>> {
    (0..4)
        .map(|channel| white_noise(seed.wrapping_add(channel * 7919), FRAME_SAMPLES, QUIET_NOISE_RMS))
        .collect()
}

/// A 5 ms chip 12 dB over the floor at `onset_sample` on every channel: its
/// block clears the block bar while the 20 ms frame mean (+7 dB) stays under 8 dB.
fn chip_frame(seed: u32, onset_sample: usize) -> Vec<Vec<f32>> {
    let chip_samples = 80;
    let mut frame = quiet_frame(seed);
    for channel in &mut frame {
        let chip = white_noise(seed ^ 0xC41F, chip_samples, QUIET_NOISE_RMS * CHIP_AMPLITUDE_OVER_FLOOR);
        for (index, sample) in chip.iter().enumerate() {
            channel[onset_sample + index] += sample;
        }
    }
    frame
}

const NODE: &str = "node-a";

async fn settled_worker(config: DspWorkerConfig) -> (DspWorker, tempfile::TempDir) {
    let (mut worker, storage) = worker_with(config).await;
    for frame in 0..250 {
        worker
            .localization_trigger
            .observe_node_frame(NODE, &quiet_frame(frame), FIXTURE_SAMPLE_RATE_HZ, 0.0);
    }
    (worker, storage)
}

#[tokio::test]
async fn a_chip_the_frame_dilutes_opens_an_impulse_at_its_onset() {
    let (mut worker, _storage) = settled_worker(impulse_config(true)).await;
    let layout = tetra_nodes_layout(&[(NODE, [0.0, 0.0, 0.0])]);
    let gate_key = dispatch_gate_key("buffer", FIXTURE_SAMPLE_RATE_HZ);
    let frame = chip_frame(9_001, 160);
    let node_frame = worker
        .localization_trigger
        .observe_node_frame(NODE, &frame, FIXTURE_SAMPLE_RATE_HZ, 0.0);
    // The 20 ms frame mean dilutes the chip below the frame bar.
    assert!(!node_frame.relatively_loud);
    // The block onset places impulse windows only; broadband keeps none.
    assert_eq!(node_frame.impulse_onset_offset_seconds, Some(160.0 / f64::from(FIXTURE_SAMPLE_RATE_HZ)));
    assert_eq!(node_frame.onset_offset_seconds, None);
    let opening = worker.impulse_family_trigger_opening(&gate_key, 1_000_000_000, evidence_for(&frame, &layout));
    assert_eq!(opening, Some(LocalizationTriggerSource::Impulse));
    assert_eq!(opening.unwrap().attempt_kind(), SolveAttemptKind::EventTriggerImpulse);
    // The sub-decision is taken once per frame.
    assert_eq!(
        worker.impulse_family_trigger_opening(&gate_key, 1_000_000_000, evidence_for(&frame, &layout)),
        None
    );
}

#[tokio::test]
async fn the_family_cooldown_holds_a_second_chip_and_releases_after_it() {
    let (mut worker, _storage) = settled_worker(impulse_config(true)).await;
    let layout = tetra_nodes_layout(&[(NODE, [0.0, 0.0, 0.0])]);
    let gate_key = dispatch_gate_key("buffer", FIXTURE_SAMPLE_RATE_HZ);
    let family_key = detector_family_gate_key(&gate_key, DetectorFamily::Impulse);
    let first_ns: u128 = 5_000_000_000;
    worker.commit_localization_trigger(&family_key, first_ns, NODE);
    let opening_at = |worker: &mut DspWorker, audio_end_ns: u128, seed: u32| {
        let frame = chip_frame(seed, 80);
        worker.localization_trigger.observe_node_frame(NODE, &frame, FIXTURE_SAMPLE_RATE_HZ, 0.0);
        worker.impulse_family_trigger_opening(&gate_key, audio_end_ns, evidence_for(&frame, &layout))
    };
    // 0.1 s later: inside the 0.2 s built-in cooldown.
    assert_eq!(opening_at(&mut worker, first_ns + 100_000_000, 11), None);
    // 0.3 s later: a volley's next shot opens (the broadband 0.8 s would not).
    assert_eq!(opening_at(&mut worker, first_ns + 300_000_000, 12), Some(LocalizationTriggerSource::Impulse));
    // The broadband gate's own cooldown is untouched.
    assert_eq!(worker.localization_trigger.last_dispatched_trigger(&gate_key), None);
}

#[tokio::test]
async fn a_loud_frame_belongs_to_the_broadband_trigger_and_a_disabled_family_keeps_nothing() {
    let (mut worker, _storage) = settled_worker(impulse_config(true)).await;
    let layout = tetra_nodes_layout(&[(NODE, [0.0, 0.0, 0.0])]);
    let gate_key = dispatch_gate_key("buffer", FIXTURE_SAMPLE_RATE_HZ);
    let loud: Vec<Vec<f32>> = (0..4).map(|channel| white_noise(77 + channel, FRAME_SAMPLES, QUIET_NOISE_RMS * 10.0)).collect();
    worker.localization_trigger.observe_node_frame(NODE, &loud, FIXTURE_SAMPLE_RATE_HZ, 0.0);
    assert_eq!(worker.impulse_family_trigger_opening(&gate_key, 1, evidence_for(&loud, &layout)), None);

    let (mut disabled, _storage) = settled_worker(impulse_config(false)).await;
    let frame = chip_frame(9_001, 160);
    let node_frame = disabled.localization_trigger.observe_node_frame(NODE, &frame, FIXTURE_SAMPLE_RATE_HZ, 0.0);
    assert_eq!(node_frame.onset_offset_seconds, None);
    assert_eq!(node_frame.impulse_onset_offset_seconds, None);
    assert_eq!(disabled.localization_trigger.take_impulse_frame_evidence(NODE), None);
}

#[test]
fn onset_centred_places_the_tight_window_on_the_onset_and_broadband_is_unchanged() {
    let config = impulse_config(true);
    let node_frame = NodeFrameTrigger {
        relatively_loud: false,
        onset_offset_seconds: Some(0.005),
        impulse_onset_offset_seconds: Some(0.005),
        frame_seconds: 0.02,
        array_crossing_seconds: 0.0,
        relative_trigger_warming_up: false,
    };
    let frame_end_ns: i128 = 10_000_000_000;
    let impulse = family_event_solve_window_placement(
        Some(LocalizationTriggerSource::Impulse),
        node_frame,
        frame_end_ns,
        0,
        &config,
        true,
    );
    assert_eq!(impulse.window_seconds, 0.04);
    assert_eq!(impulse.center_time_ns, frame_end_ns - 15_000_000);
    let broadband = family_event_solve_window_placement(
        Some(LocalizationTriggerSource::NoiseFloorRelative),
        node_frame,
        frame_end_ns,
        0,
        &config,
        true,
    );
    assert_eq!(broadband.window_seconds, config.window_seconds);
    assert_eq!(
        broadband.center_time_ns,
        event_window_center_time_ns(
            Some(LocalizationTriggerSource::NoiseFloorRelative),
            node_frame,
            frame_end_ns,
            0,
            config.window_seconds,
            true,
        )
    );
    // No coverage wait: the buffered centre at the family's length.
    let unwaited = family_event_solve_window_placement(
        Some(LocalizationTriggerSource::Impulse),
        node_frame,
        frame_end_ns,
        42,
        &config,
        false,
    );
    assert_eq!(unwaited, EventSolveWindowPlacement { center_time_ns: 42, window_seconds: 0.04 });
}

#[test]
fn trigger_open_to_close_has_no_impulse_placement() {
    assert_eq!(onset_to_solve_center_seconds(SolveSpanPolicy::TriggerOpenToClose, 0.04), None);
    assert_eq!(onset_to_solve_center_seconds(SolveSpanPolicy::FixedWindow, 0.04), Some(0.02));
    assert_eq!(onset_to_solve_center_seconds(SolveSpanPolicy::OnsetCentred, 0.04), Some(0.0));
}

#[test]
fn an_impulse_block_onset_does_not_move_an_absolute_or_cadence_window() {
    let config = impulse_config(true);
    // The block fired, the frame bar did not: only the impulse onset is known.
    let node_frame = NodeFrameTrigger {
        relatively_loud: false,
        onset_offset_seconds: None,
        impulse_onset_offset_seconds: Some(0.005),
        frame_seconds: 0.02,
        array_crossing_seconds: 0.0,
        relative_trigger_warming_up: false,
    };
    let frame_end_ns: i128 = 10_000_000_000;
    let buffered_center_ns: i128 = 77;
    let absolute = family_event_solve_window_placement(
        Some(LocalizationTriggerSource::AbsoluteRms),
        node_frame,
        frame_end_ns,
        buffered_center_ns,
        &config,
        true,
    );
    assert_eq!(absolute.center_time_ns, buffered_center_ns);
    // A cadence window ends at its frame (the policy window), never at an onset.
    let cadence = family_event_solve_window_placement(
        Some(LocalizationTriggerSource::ContinuousSourceCadence),
        node_frame,
        frame_end_ns,
        buffered_center_ns,
        &config,
        true,
    );
    assert_eq!(
        cadence.center_time_ns,
        continuous_source_cadence_solve_center_time_ns(frame_end_ns, cadence.window_seconds)
    );
    let impulse = family_event_solve_window_placement(
        Some(LocalizationTriggerSource::Impulse),
        node_frame,
        frame_end_ns,
        buffered_center_ns,
        &config,
        true,
    );
    assert_eq!(impulse.center_time_ns, frame_end_ns - 15_000_000);
}
