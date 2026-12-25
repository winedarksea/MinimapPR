//! Tests for `dsp_continuous_source_cadence`: worker-level over dispatched
//! payloads (ingest + `prepare_dispatch`, no compute), as in the event-clip tests.

use super::super::dsp_worker_test_node_fixtures::{
    fixture_frame_manifest, CoherentPointSource, FixtureClusterGeometry, FixtureNode,
    FIXTURE_FRAME_DURATION_NS,
};
use super::*;
use crate::{
    derived_cache::{DerivedCache, DerivedCacheConfig},
    detector_family_config::ClassifierEventClipConfig,
    manifests::ManifestStore,
};
use minimappr_core::detector_families::{resolve_detector_family_policies, DetectorFamilyEnables};
use minimappr_core::localization_sensor_entry::SolveAttemptKind;

/// 3.2 s of 32 ms frames: broadband triggers every 0.8 s (frames 0, 25, 50, 75).
const FRAMES_PER_RUN: usize = 100;
const CADENCE_SECONDS: f64 = 0.5;

fn cadence_config(cadence_enabled: bool, event_clips_enabled: bool) -> DspWorkerConfig {
    let mut config = DspWorkerConfig {
        // One survey render at the first frame, none after.
        classifier_render_min_interval_seconds: 1.0e6,
        // Every frame passes the absolute gate: the source never stops.
        localization_rms_gate: 0.0,
        localization_coverage_wait_all_streaming_nodes_enabled: false,
        ..DspWorkerConfig::default()
    };
    config.detector_families.policies = resolve_detector_family_policies(
        &Default::default(),
        DetectorFamilyEnables {
            continuous_source: cadence_enabled,
            ..Default::default()
        },
    )
    .unwrap();
    config.detector_families.classifier_event_clip = ClassifierEventClipConfig {
        enabled: event_clips_enabled,
        clip_seconds: 0.3,
        pre_onset_seconds: 0.02,
        min_interval_seconds: 0.1,
    };
    config
}

/// A worker fed the same planar + point cluster run the event-clip tests use,
/// through the production dispatch gates (the family runs only when enabled,
/// exactly as `resolve_buffered_manifest_timing_gates` calls it).
async fn dispatched_payloads(config: DspWorkerConfig) -> (Vec<ComputePayload>, DspWorker) {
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
    let mut worker = DspWorker::new(manifest_store, derived_cache, config, state);
    let planar = FixtureNode::planar("planar-a", [0.0, 0.0, 1.5], 30.0);
    let point = FixtureNode::point("point-b", [3.0, 1.0, 1.8]);
    let source = CoherentPointSource::new([1.0, 6.0, 2.5], FRAMES_PER_RUN);
    let mut dispatched = Vec::new();
    for frame_index in 0..FRAMES_PER_RUN {
        for node in [&planar, &point] {
            let manifest = fixture_frame_manifest(
                storage.path(),
                node,
                frame_index,
                &source,
                &FixtureClusterGeometry::AutomaticGps,
            )
            .await;
            if let Some(payload) = worker.ingest_one(manifest, 1).await {
                dispatched.extend(worker.prepare_dispatch(payload).await);
            }
        }
    }
    (dispatched, worker)
}

fn solves_of_kind(dispatched: &[ComputePayload], kind: SolveAttemptKind) -> Vec<&ComputePayload> {
    dispatched
        .iter()
        .filter(|payload| payload.run_srp && payload.attempt_kind == kind)
        .collect()
}

fn solve_times_seconds(solves: &[&ComputePayload]) -> Vec<f64> {
    solves
        .iter()
        .map(|payload| payload.localization_window_center_time_ns as f64 / 1.0e9)
        .collect()
}

#[tokio::test]
async fn an_open_trigger_solves_on_the_exact_cadence_after_its_first_event_fix() {
    let (dispatched, worker) = dispatched_payloads(cadence_config(true, false)).await;
    let broadband = solves_of_kind(&dispatched, SolveAttemptKind::EventTriggerAbsoluteRms);
    let cadence = solves_of_kind(&dispatched, SolveAttemptKind::ContinuousSourceCadence);
    // Each cadence solve also commits the broadband cooldown (0.8 s > the
    // 0.5 s cadence), so the open period has one event fix, then cadence.
    assert_eq!(broadband.len(), 1, "one event fix per open period");
    let run_seconds = FRAMES_PER_RUN as f64 * FIXTURE_FRAME_DURATION_NS as f64 / 1.0e9;
    let expected_cadence_solves = (run_seconds / CADENCE_SECONDS).floor() as usize - 1;
    assert!(
        cadence.len() >= expected_cadence_solves,
        "{} cadence solves in {run_seconds} s",
        cadence.len()
    );
    for solve in &cadence {
        assert_eq!(solve.detector_family, DetectorFamily::ContinuousSource);
        assert!(!solve.run_classifier_render, "a cadence solve never asks for a render");
    }
    // Every fix (broadband or cadence) is at most one cadence (plus a frame)
    // after the previous one, and the two never land on one frame.
    let mut all_fixes = solve_times_seconds(&broadband);
    all_fixes.extend(solve_times_seconds(&cadence));
    all_fixes.sort_by(f64::total_cmp);
    let frame_seconds = FIXTURE_FRAME_DURATION_NS as f64 / 1.0e9;
    for pair in all_fixes.windows(2) {
        let gap = pair[1] - pair[0];
        assert!(gap > 0.0, "two fixes on one frame: {all_fixes:?}");
        assert!(gap <= CADENCE_SECONDS + frame_seconds + 1e-9, "gap {gap} in {all_fixes:?}");
    }
    assert_eq!(worker.continuous_source_cadence.tracked_gate_count(), 1);
}

#[tokio::test]
async fn disabled_family_dispatches_exactly_as_before() {
    let (disabled, worker) = dispatched_payloads(cadence_config(false, false)).await;
    assert!(solves_of_kind(&disabled, SolveAttemptKind::ContinuousSourceCadence).is_empty());
    assert_eq!(worker.continuous_source_cadence.tracked_gate_count(), 0);
    let disabled_broadband = solves_of_kind(&disabled, SolveAttemptKind::EventTriggerAbsoluteRms);
    assert!(disabled_broadband.len() >= 4, "broadband every 0.8 s: {}", disabled_broadband.len());
    let (enabled, _) = dispatched_payloads(cadence_config(true, false)).await;
    let enabled_broadband = solves_of_kind(&enabled, SolveAttemptKind::EventTriggerAbsoluteRms);
    // The period's first event fix is the broadband trigger it always was.
    assert_eq!(
        enabled_broadband[0].localization_window_center_time_ns,
        disabled_broadband[0].localization_window_center_time_ns
    );
    let renders = |payloads: &[ComputePayload]| {
        payloads
            .iter()
            .filter(|payload| payload.run_classifier_render)
            .count()
    };
    assert_eq!(renders(&enabled), renders(&disabled), "no extra classifier renders");
}

#[tokio::test]
async fn cadence_solves_get_no_event_classifier_clip() {
    let (dispatched, _) = dispatched_payloads(cadence_config(true, true)).await;
    let cadence = solves_of_kind(&dispatched, SolveAttemptKind::ContinuousSourceCadence);
    assert!(!cadence.is_empty());
    for clip in dispatched
        .iter()
        .filter(|payload| payload.classifier_clip_kind == ClassifierClipKind::Event)
    {
        assert_ne!(clip.attempt_kind, SolveAttemptKind::ContinuousSourceCadence);
        assert!(cadence.iter().all(|solve| solve.solve_id != clip.solve_id));
    }
}

#[test]
fn open_evidence_is_the_broadband_level_condition_without_the_cooldown() {
    let layout = crate::dsp_worker::solve_layout_test_fixture::tetra_nodes_layout(&[(
        "node-a",
        [0.0, 0.0, 0.0],
    )]);
    let quiet = vec![vec![0.001_f32; 64]; 4];
    let loud = vec![vec![0.05_f32; 64]; 4];
    let open = |gate: f32, windows: &[Vec<f32>], relatively_loud: bool| {
        continuous_source_trigger_open_evidence(
            gate,
            &LocalizationTriggerEvidence {
                windows,
                frame: TriggerFrame {
                    node_frame: NodeFrameTrigger { relatively_loud, ..NodeFrameTrigger::default() },
                    ..TriggerFrame::default()
                },
                layout: &layout,
                sound_speed_mps: 343.0,
            },
        )
    };
    assert!(!open(0.015, &quiet, false));
    assert!(open(0.015, &loud, false));
    assert!(open(0.015, &quiet, true));
    assert!(open(0.0, &quiet, false), "a gate <= 0 passes every frame");
}

#[test]
fn forget_gate_drops_the_family_scheduler_of_a_rate_gate() {
    use minimappr_core::detector_families::builtin_detector_family_policy;
    let mut state = ContinuousSourceCadenceState::default();
    let rate_gate_key = dispatch_gate_key("cluster::site::audio", 48_000);
    let config = ContinuousSourceCadenceConfig::from_policy(&builtin_detector_family_policy(
        DetectorFamily::ContinuousSource,
    ))
    .unwrap();
    state.schedulers_by_family_gate_key.insert(
        detector_family_gate_key(&rate_gate_key, DetectorFamily::ContinuousSource),
        ContinuousSourceCadenceScheduler::new(config),
    );
    state.forget_gate("some-other-gate");
    assert_eq!(state.tracked_gate_count(), 1);
    state.forget_gate(&rate_gate_key);
    assert_eq!(state.tracked_gate_count(), 0);
}
