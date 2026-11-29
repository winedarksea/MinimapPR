//! Tests for `dsp_continuous_classifier_clip`: the shared Python fixture, and
//! worker-level dispatch (ingest + `prepare_dispatch`, no compute) over the
//! planar + point cluster run the event-clip and cadence tests use.

use super::super::super::dsp_worker_test_node_fixtures::{
    fixture_frame_manifest, CoherentPointSource, FixtureClusterGeometry, FixtureNode,
    FIXTURE_FRAME_DURATION_NS,
};
use super::*;
use crate::{
    classifier_helper_protocol::CLASSIFIER_HELPER_PROTOCOL_VERSION_V2,
    derived_cache::{DerivedCache, DerivedCacheConfig},
    detector_family_config::ClassifierContinuousClipConfig,
    manifests::ManifestStore,
};
use minimappr_core::detector_families::{
    parse_detector_family_policy_overrides, resolve_detector_family_policies,
    DetectorFamilyEnables,
};
use serde_json::Value;

const CONTINUOUS_CLASSIFIER_CLIP_CASES_JSON: &str =
    include_str!("../../tests/fixtures/continuous_classifier_clip_cases.json");

/// 3.2 s of 32 ms frames; the cadence (0.5 s) runs after the first event fix.
const FRAMES_PER_RUN: usize = 100;
/// Short enough that the buffered run covers a clip from the first cadence solve.
const TEST_CLIP_SECONDS: f64 = 0.4;
const TEST_MIN_INTERVAL_SECONDS: f64 = 1.0;
const FIXTURE_FRAME_SECONDS: f64 = FIXTURE_FRAME_DURATION_NS as f64 / NANOSECONDS_PER_SECOND_F64;

#[test]
fn clip_bounds_and_rate_limit_match_the_shared_python_fixture() {
    let document: Value = serde_json::from_str(CONTINUOUS_CLASSIFIER_CLIP_CASES_JSON).unwrap();
    let bounds_cases = document["bounds_cases"].as_array().unwrap();
    assert!(!bounds_cases.is_empty());
    for case in bounds_cases {
        let name = case["name"].as_str().unwrap();
        let bounds = continuous_classifier_clip_bounds(
            i128::from(case["solve_center_time_ns"].as_i64().unwrap()),
            case["placement_window_seconds"].as_f64().unwrap(),
            case["clip_seconds"].as_f64().unwrap(),
        );
        let expected = ContinuousClassifierClipBounds {
            clip_start_ns: i128::from(case["expected_clip_start_ns"].as_i64().unwrap()),
            clip_end_ns: i128::from(case["expected_clip_end_ns"].as_i64().unwrap()),
        };
        assert_eq!(bounds, expected, "{name}");
    }
    let centre_cases = document["cadence_solve_centre_cases"].as_array().unwrap();
    assert!(!centre_cases.is_empty());
    for case in centre_cases {
        let name = case["name"].as_str().unwrap();
        assert_eq!(
            continuous_source_cadence_solve_center_time_ns(
                i128::from(case["frame_end_time_ns"].as_i64().unwrap()),
                case["solve_window_seconds"].as_f64().unwrap(),
            ),
            i128::from(case["expected_solve_center_time_ns"].as_i64().unwrap()),
            "{name}"
        );
    }
    let rate_limit_cases = document["rate_limit_cases"].as_array().unwrap();
    assert!(!rate_limit_cases.is_empty());
    for case in rate_limit_cases {
        let name = case["name"].as_str().unwrap();
        let min_interval_ns = seconds_to_ns(case["min_interval_seconds"].as_f64().unwrap());
        let mut last_clip_end_ns = None;
        let admitted: Vec<bool> = case["clip_end_ns_sequence"]
            .as_array()
            .unwrap()
            .iter()
            .map(|end| {
                let clip_end_ns = i128::from(end.as_i64().unwrap());
                let admitted =
                    continuous_classifier_clip_admitted(last_clip_end_ns, clip_end_ns, min_interval_ns);
                if admitted {
                    last_clip_end_ns = Some(clip_end_ns);
                }
                admitted
            })
            .collect();
        let expected: Vec<bool> = case["expected_admitted"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_bool().unwrap())
            .collect();
        assert_eq!(admitted, expected, "{name}");
    }
}

fn continuous_clip_config(cadence_enabled: bool, continuous_clips_enabled: bool) -> DspWorkerConfig {
    let mut config = DspWorkerConfig {
        // One survey render at the first frame, none after.
        classifier_render_min_interval_seconds: 1.0e6,
        // Every frame passes the absolute gate: the source never stops.
        localization_rms_gate: 0.0,
        localization_coverage_wait_all_streaming_nodes_enabled: false,
        ..DspWorkerConfig::default()
    };
    let overrides = parse_detector_family_policy_overrides(&format!(
        r#"{{"continuous_source": {{"classifier_clip_seconds": {TEST_CLIP_SECONDS}}}}}"#
    ))
    .unwrap();
    config.detector_families.policies = resolve_detector_family_policies(
        &overrides,
        DetectorFamilyEnables {
            continuous_source: cadence_enabled,
            ..Default::default()
        },
    )
    .unwrap();
    config.detector_families.classifier_continuous_clip = ClassifierContinuousClipConfig {
        enabled: continuous_clips_enabled,
        min_interval_seconds: TEST_MIN_INTERVAL_SECONDS,
    };
    config
}

async fn dispatched_payloads(config: DspWorkerConfig) -> Vec<ComputePayload> {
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
    dispatched
}

fn cadence_solves(dispatched: &[ComputePayload]) -> Vec<&ComputePayload> {
    dispatched
        .iter()
        .filter(|payload| is_continuous_source_cadence_solve(payload))
        .collect()
}

fn continuous_clips(dispatched: &[ComputePayload]) -> Vec<&ComputePayload> {
    dispatched
        .iter()
        .filter(|payload| payload.classifier_clip_kind == ClassifierClipKind::Continuous)
        .collect()
}

#[tokio::test]
async fn rate_limited_cadence_solves_get_a_trailing_clip_bound_to_their_solve() {
    let dispatched = dispatched_payloads(continuous_clip_config(true, true)).await;
    let cadence = cadence_solves(&dispatched);
    let clips = continuous_clips(&dispatched);
    assert!(cadence.len() >= 4, "{} cadence solves", cadence.len());
    assert!(!clips.is_empty(), "the first cadence solve is clipped");
    assert!(clips.len() < cadence.len(), "the rate limit skips cadence solves");
    let mut previous_clip_end_ns: Option<i128> = None;
    for clip in &clips {
        let solve = cadence
            .iter()
            .find(|solve| solve.solve_id == clip.solve_id)
            .expect("a clip repeats its cadence solve's solve_id");
        assert!(clip.run_classifier_render && clip.run_srp);
        assert!(clip.skip_localization_result, "the cadence solve already published");
        assert!(clip.repeats_published_event_solve());
        assert_eq!(clip.attempt_kind, SolveAttemptKind::ContinuousSourceCadence);
        assert_eq!(clip.detector_family, DetectorFamily::ContinuousSource);
        assert!(
            Arc::ptr_eq(
                clip.shared_event_solve.as_ref().unwrap(),
                solve.shared_event_solve.as_ref().unwrap()
            ),
            "the clip reuses its cadence solve's SRP evaluation"
        );
        let render_start_ns = clip.classifier_render_start_ns.unwrap() as i128;
        let render_end_ns = clip.classifier_render_end_ns.unwrap() as i128;
        let clip_duration_seconds =
            (render_end_ns - render_start_ns) as f64 / NANOSECONDS_PER_SECOND_F64;
        assert!(
            (clip_duration_seconds - TEST_CLIP_SECONDS).abs() <= FIXTURE_FRAME_SECONDS,
            "clip lasts {clip_duration_seconds} s"
        );
        let policy_window_seconds = solve
            .config
            .detector_families
            .policies
            .policy(DetectorFamily::ContinuousSource)
            .effective_solve_window_seconds(solve.config.window_seconds);
        // The cadence solve reads the policy window, not the global one.
        assert_eq!(solve.localization_window_seconds, policy_window_seconds);
        let expected = continuous_classifier_clip_bounds(
            solve.localization_window_center_time_ns,
            policy_window_seconds,
            TEST_CLIP_SECONDS,
        );
        assert!(
            (render_end_ns - expected.clip_end_ns).abs() <= FIXTURE_FRAME_DURATION_NS as i128,
            "the clip ends where the cadence solve's window ends"
        );
        if let Some(previous_ns) = previous_clip_end_ns {
            assert!(
                expected.clip_end_ns - previous_ns >= seconds_to_ns(TEST_MIN_INTERVAL_SECONDS),
                "clips are at least the minimum interval apart"
            );
        }
        previous_clip_end_ns = Some(expected.clip_end_ns);
    }
}

#[tokio::test]
async fn a_continuous_clip_render_asks_for_the_continuous_policy_pooling() {
    let dispatched = dispatched_payloads(continuous_clip_config(true, true)).await;
    let clip = continuous_clips(&dispatched)[0];
    let clip_fields = clip.classifier_render_clip();
    let clip_start_ns = clip.classifier_render_start_ns.map(|ns| ns as i64);
    assert_eq!(clip_fields.clip_kind, Some(ClassifierClipKind::Continuous));
    assert_eq!(clip_fields.detector_family, Some(DetectorFamily::ContinuousSource));
    assert_eq!(clip_fields.clip_start_ns, clip_start_ns);
    let options = clip_fields.helper_options.expect("a v2 request");
    assert_eq!(options.protocol_version, CLASSIFIER_HELPER_PROTOCOL_VERSION_V2);
    // The continuous-source policy's built-in pooling.
    assert_eq!(options.score_pooling, ClassifierScorePooling::PerSegment);
    assert!(options.include_segment_rows);
    assert_eq!(options.clip_kind, Some(ClassifierClipKind::Continuous));
}

#[tokio::test]
async fn clips_off_or_cadence_off_dispatch_no_continuous_clip_or_shared_evaluation() {
    let clips_off = dispatched_payloads(continuous_clip_config(true, false)).await;
    assert!(continuous_clips(&clips_off).is_empty());
    assert!(
        cadence_solves(&clips_off)
            .iter()
            .all(|solve| solve.shared_event_solve.is_none()),
        "cadence solves stay unshared without clips"
    );
    let cadence_off = dispatched_payloads(continuous_clip_config(false, true)).await;
    assert!(continuous_clips(&cadence_off).is_empty());
    assert!(cadence_solves(&cadence_off).is_empty());
}
