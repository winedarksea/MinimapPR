//! Tests for `dsp_event_classifier_clip`: worker-level over dispatched
//! payloads (ingest + `prepare_dispatch`, no compute), plus the render
//! manifest fields and helper options a clip produces.

use super::super::dsp_worker_test_node_fixtures::{
    fixture_frame_manifest, CoherentPointSource, FixtureClusterGeometry, FixtureNode,
    FIXTURE_FRAME_DURATION_NS,
};
use super::*;
use crate::{
    classifier_helper_protocol::CLASSIFIER_HELPER_PROTOCOL_VERSION_V2,
    derived_cache::{DerivedCache, DerivedCacheConfig},
    detector_family_config::ClassifierEventClipConfig,
    dsp_render_output::{build_render_result, compute_render_bytes, RenderComputeRequest},
    manifests::ManifestStore,
};
use minimappr_core::localization_sensor_entry::SolveAttemptKind;

/// Spans the 0.8 s trigger cooldown twice: event triggers at frames 0, 25, 50.
const FRAMES_PER_RUN: usize = 70;
/// Short enough that every event's clip is complete inside the run.
const TEST_CLIP_SECONDS: f64 = 0.3;
const TEST_PRE_ONSET_SECONDS: f64 = 0.02;
/// One clip per trigger: the 0.8 s cooldown already spaces them further.
const TEST_MIN_INTERVAL_SECONDS: f64 = 0.1;
const FIXTURE_FRAME_SECONDS: f64 = FIXTURE_FRAME_DURATION_NS as f64 / NANOSECONDS_PER_SECOND_F64;

fn event_clip_config(enabled: bool) -> DspWorkerConfig {
    let mut config = DspWorkerConfig {
        // One survey render at the first frame, none after.
        classifier_render_min_interval_seconds: 1.0e6,
        localization_rms_gate: 0.0,
        localization_coverage_wait_all_streaming_nodes_enabled: false,
        ..DspWorkerConfig::default()
    };
    config.detector_families.classifier_event_clip = ClassifierEventClipConfig {
        enabled,
        clip_seconds: TEST_CLIP_SECONDS,
        pre_onset_seconds: TEST_PRE_ONSET_SECONDS,
        min_interval_seconds: TEST_MIN_INTERVAL_SECONDS,
    };
    config
}

/// Delivers a two-node cluster run and returns every payload dispatched to
/// compute, in order (the production `prepare_dispatch`, compute skipped).
async fn dispatched_payloads(config: DspWorkerConfig) -> (Vec<ComputePayload>, DspWorker) {
    dispatched_payloads_with_diagnostics(config, None).await
}

async fn dispatched_payloads_with_diagnostics(
    config: DspWorkerConfig,
    diagnostics: Option<Arc<crate::diagnostics::IngestDiagnostics>>,
) -> (Vec<ComputePayload>, DspWorker) {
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
    if let Some(diagnostics) = diagnostics {
        worker = worker.with_diagnostics(diagnostics);
    }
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

fn is_trigger_solve(payload: &ComputePayload) -> bool {
    payload.run_srp
        && payload.attempt_kind == SolveAttemptKind::EventTriggerAbsoluteRms
        && payload.classifier_clip_kind == ClassifierClipKind::Survey
}

fn event_clips(dispatched: &[ComputePayload]) -> Vec<&ComputePayload> {
    dispatched
        .iter()
        .filter(|payload| payload.classifier_clip_kind == ClassifierClipKind::Event)
        .collect()
}

#[tokio::test]
async fn each_event_solve_gets_one_short_clip_bound_to_its_solve() {
    let (dispatched, worker) = dispatched_payloads(event_clip_config(true)).await;
    let trigger_solves: Vec<&ComputePayload> = dispatched
        .iter()
        .filter(|payload| is_trigger_solve(payload))
        .collect();
    assert!(trigger_solves.len() >= 3, "triggers at frames 0, 25 and 50");
    let clips = event_clips(&dispatched);
    assert_eq!(
        clips.len(),
        trigger_solves.len(),
        "one clip per event solve"
    );
    assert_eq!(worker.event_classifier_clips.pending_clip_count(), 0);
    for clip in clips {
        let trigger = trigger_solves
            .iter()
            .find(|trigger| trigger.solve_id == clip.solve_id)
            .expect("a clip repeats its event's solve_id");
        assert!(clip.run_classifier_render && clip.run_srp);
        assert!(
            clip.skip_localization_result,
            "the event solve already published"
        );
        assert_eq!(
            clip.localization_window_center_time_ns,
            trigger.localization_window_center_time_ns
        );
        assert!(
            Arc::ptr_eq(
                clip.shared_event_solve.as_ref().unwrap(),
                trigger.shared_event_solve.as_ref().unwrap()
            ),
            "the clip reuses its event's SRP evaluation"
        );
        let render_start_ns = clip.classifier_render_start_ns.unwrap() as i128;
        let render_end_ns = clip.classifier_render_end_ns.unwrap() as i128;
        let clip_duration_seconds =
            (render_end_ns - render_start_ns) as f64 / NANOSECONDS_PER_SECOND_F64;
        assert!(
            (clip_duration_seconds - TEST_CLIP_SECONDS).abs() <= FIXTURE_FRAME_SECONDS,
            "clip lasts {clip_duration_seconds} s"
        );
        let expected_clip_start_ns =
            event_onset_time_ns(trigger) - seconds_to_ns(TEST_PRE_ONSET_SECONDS);
        assert!(
            (render_start_ns - expected_clip_start_ns).abs() <= FIXTURE_FRAME_DURATION_NS as i128,
            "clip starts pre_onset before the onset"
        );
    }
}

#[tokio::test]
async fn clips_disabled_dispatch_exactly_as_before() {
    let (enabled, _) = dispatched_payloads(event_clip_config(true)).await;
    let (disabled, _) = dispatched_payloads(event_clip_config(false)).await;
    assert!(event_clips(&disabled).is_empty());
    let without_clips: Vec<&ComputePayload> = enabled
        .iter()
        .filter(|payload| payload.classifier_clip_kind == ClassifierClipKind::Survey)
        .collect();
    assert_eq!(without_clips.len(), disabled.len());
    for (with_flag, without_flag) in without_clips.iter().zip(&disabled) {
        assert_eq!(with_flag.run_srp, without_flag.run_srp);
        assert_eq!(
            with_flag.run_classifier_render,
            without_flag.run_classifier_render
        );
        assert_eq!(with_flag.attempt_kind, without_flag.attempt_kind);
        assert_eq!(
            with_flag.localization_window_center_time_ns,
            without_flag.localization_window_center_time_ns
        );
    }
}

#[tokio::test]
async fn the_rate_limit_skips_events_closer_than_the_minimum_interval() {
    let mut config = event_clip_config(true);
    // Wider than the 25-frame (0.8 s) trigger spacing: every other event.
    config
        .detector_families
        .classifier_event_clip
        .min_interval_seconds = 1.0;
    let (dispatched, _) = dispatched_payloads(config).await;
    let trigger_count = dispatched
        .iter()
        .filter(|payload| is_trigger_solve(payload))
        .count();
    let clip_count = event_clips(&dispatched).len();
    assert!(
        clip_count >= 1 && clip_count < trigger_count,
        "{clip_count} of {trigger_count}"
    );
}

#[tokio::test]
async fn every_event_solve_is_clipped_counted_as_rate_limited_or_still_pending() {
    let mut config = event_clip_config(true);
    config
        .detector_families
        .classifier_event_clip
        .min_interval_seconds = 1.0;
    let diagnostics = Arc::new(crate::diagnostics::IngestDiagnostics::default());
    let (dispatched, mut worker) =
        dispatched_payloads_with_diagnostics(config, Some(diagnostics.clone())).await;
    let trigger_count = dispatched
        .iter()
        .filter(|payload| is_trigger_solve(payload))
        .count() as u64;
    let clip_count = event_clips(&dispatched).len() as u64;
    let drops = diagnostics.detection_funnel().snapshot().classifier_clip_drops_by_reason;
    let rate_limited = drops.get("rate_limited").copied().unwrap_or(0);
    assert!(rate_limited >= 1, "{drops:?}");
    let pending_count = worker.event_classifier_clips.pending_clip_count();
    assert_eq!(
        clip_count + rate_limited + pending_count as u64,
        trigger_count,
        "{drops:?}"
    );
    // A repeat of the last (emitted or pending) event solve is the same
    // event: neither a new clip nor a counted drop.
    let last_trigger = dispatched
        .iter()
        .filter(|payload| is_trigger_solve(payload))
        .last()
        .unwrap();
    assert!(worker.event_classifier_clip_for(last_trigger).is_none());
    assert_eq!(worker.event_classifier_clips.pending_clip_count(), pending_count);
    assert_eq!(
        diagnostics.detection_funnel().snapshot().classifier_clip_drops_by_reason,
        drops
    );
}

#[test]
fn the_rate_limit_anchors_on_emitted_clips_only() {
    let mut gate = GateEventClips::default();
    assert!(!gate.emission_rate_limited(0, 10));
    assert!(!gate.onset_already_covered(0));
    gate.last_emitted_onset_ns = Some(100);
    assert!(gate.emission_rate_limited(105, 10));
    assert!(gate.emission_rate_limited(100, 0), "an onset must advance");
    assert!(!gate.emission_rate_limited(110, 10));
    assert!(gate.onset_already_covered(100));
    assert!(!gate.onset_already_covered(101));
    gate.last_emitted_event_window_center_time_ns = Some(120);
    assert!(gate.is_clipped_or_pending_event(120));
    assert!(!gate.is_clipped_or_pending_event(90), "a different, earlier event");
}

#[tokio::test]
async fn a_family_policy_clip_length_overrides_the_global_one() {
    let mut config = event_clip_config(true);
    // The broadband family inherits the global clip length unless overridden.
    let overrides = minimappr_core::detector_families::parse_detector_family_policy_overrides(
        r#"{"broadband": {"classifier_clip_seconds": 0.2, "classifier_clip_pre_onset_seconds": 0.0}}"#,
    )
    .unwrap();
    config.detector_families.policies =
        minimappr_core::detector_families::resolve_detector_family_policies(
            &overrides,
            Default::default(),
        )
        .unwrap();
    let (dispatched, _) = dispatched_payloads(config).await;
    let clips = event_clips(&dispatched);
    assert!(!clips.is_empty());
    for clip in clips {
        let duration_seconds = (clip.classifier_render_end_ns.unwrap()
            - clip.classifier_render_start_ns.unwrap()) as f64
            / NANOSECONDS_PER_SECOND_F64;
        assert!(
            (duration_seconds - 0.2).abs() <= FIXTURE_FRAME_SECONDS,
            "{duration_seconds}"
        );
    }
}

#[tokio::test]
async fn an_event_clip_render_carries_its_clip_fields_and_asks_for_family_pooling() {
    let mut config = event_clip_config(true);
    config.detector_families.classifier_score_pooling = ClassifierScorePooling::PerSegment;
    let (dispatched, _) = dispatched_payloads(config).await;
    let survey = dispatched
        .iter()
        .find(|payload| {
            payload.run_classifier_render
                && payload.classifier_clip_kind == ClassifierClipKind::Survey
        })
        .expect("the first frame's survey render");
    assert_eq!(
        survey.classifier_render_clip(),
        ClassifierRenderClipFields::default()
    );
    let clip = event_clips(&dispatched)[0];
    let clip_fields = clip.classifier_render_clip();
    let clip_start_ns = clip.classifier_render_start_ns.map(|ns| ns as i64);
    assert_eq!(clip_fields.clip_kind, Some(ClassifierClipKind::Event));
    assert_eq!(clip_fields.detector_family, Some(DetectorFamily::Broadband));
    assert_eq!(clip_fields.clip_start_ns, clip_start_ns);
    let options = clip_fields.helper_options.clone().expect("a v2 request");
    assert_eq!(
        options.protocol_version,
        CLASSIFIER_HELPER_PROTOCOL_VERSION_V2
    );
    assert_eq!(options.score_pooling, ClassifierScorePooling::PerSegment);
    assert!(options.include_segment_rows);
    assert_eq!(options.clip_kind, Some(ClassifierClipKind::Event));
    assert_eq!(options.clip_start_ns, clip_start_ns);

    // The render manifest and the classification request carry them.
    let (bytes, meta) = compute_render_bytes(RenderComputeRequest {
        config: &clip.config,
        sound_speed_mps: clip.effective_sound_speed_mps,
        channels: &clip.classification_windows,
        mic_positions_m: clip.sensor_layout.positions_m.as_slice(),
        sample_rate_hz: clip.sr,
        localization: None,
        fallback_reason: None,
        render_start_ns: clip.classifier_render_start_ns,
        render_end_ns: clip.classifier_render_end_ns,
    });
    let result = build_render_result(
        &clip.manifest,
        &clip.stream_key,
        bytes,
        meta.with_classifier_clip(clip_fields),
        None,
        Vec::new(),
        clip.now_ns,
        clip.sr,
    );
    let render = result
        .pending_manifest
        .as_ref()
        .and_then(|manifest| manifest.classifier_render.as_ref())
        .unwrap();
    assert_eq!(render.clip_kind, Some(ClassifierClipKind::Event));
    assert_eq!(render.detector_family, Some(DetectorFamily::Broadband));
    assert_eq!(render.clip_start_ns, clip_start_ns);
    assert_eq!(result.classifier_helper_options, Some(options));
}

#[tokio::test]
async fn an_impulse_clip_asks_for_max_over_frames_without_rows() {
    let (dispatched, _) = dispatched_payloads(event_clip_config(true)).await;
    // Re-badge a clip as impulse: the family's built-in pooling applies.
    let mut config = event_clip_config(true);
    config.detector_families.policies =
        minimappr_core::detector_families::resolve_detector_family_policies(
            &Default::default(),
            minimappr_core::detector_families::DetectorFamilyEnables {
                impulse: true,
                ..Default::default()
            },
        )
        .unwrap();
    let mut clip_payload = dispatched
        .into_iter()
        .find(|payload| payload.classifier_clip_kind == ClassifierClipKind::Event)
        .unwrap();
    clip_payload.config = config;
    clip_payload.detector_family = DetectorFamily::Impulse;
    let options = clip_payload
        .classifier_render_clip()
        .helper_options
        .unwrap();
    assert_eq!(options.score_pooling, ClassifierScorePooling::MaxOverFrames);
    assert!(!options.include_segment_rows);
    assert_eq!(options.detector_family, Some(DetectorFamily::Impulse));
}

#[tokio::test]
async fn a_clip_cut_after_later_events_still_binds_to_its_own_solve() {
    // A 1 s clip outlasts the 0.8 s trigger spacing: the frame-0 clip is cut
    // after the frame-25 event solved, and binds through the ledger.
    let mut config = event_clip_config(true);
    config.detector_families.classifier_event_clip.clip_seconds = 1.0;
    config
        .detector_families
        .classifier_event_clip
        .pre_onset_seconds = 0.0;
    let (dispatched, worker) = dispatched_payloads(config).await;
    let mut triggers_dispatched_before_each_clip = Vec::new();
    let mut triggers_seen = Vec::new();
    for payload in &dispatched {
        if is_trigger_solve(payload) {
            triggers_seen.push(payload);
        } else if payload.classifier_clip_kind == ClassifierClipKind::Event {
            let own_trigger = triggers_seen
                .iter()
                .find(|trigger| trigger.solve_id == payload.solve_id)
                .expect("the clip's own event solve went out first");
            assert_eq!(
                own_trigger.localization_window_center_time_ns,
                payload.localization_window_center_time_ns
            );
            triggers_dispatched_before_each_clip.push(triggers_seen.len());
        }
    }
    assert!(
        triggers_dispatched_before_each_clip
            .first()
            .is_some_and(|count| *count >= 2),
        "the first clip waited past a later event: {triggers_dispatched_before_each_clip:?}"
    );
    assert!(
        worker.event_classifier_clips.pending_clip_count() >= 1,
        "the last clip's tail is still due"
    );
}

/// With onset attribution on, every render asks the helper for timed rows:
/// the survey render (v2, global pooling, rows timed from its first sample)
/// and event clips whatever their family's pooling.
#[tokio::test]
async fn attribution_asks_for_segment_rows_on_survey_and_event_clips() {
    let mut config = event_clip_config(true);
    config.detector_families.classifier_include_segment_rows = true;
    let (dispatched, _) = dispatched_payloads(config).await;
    let survey = dispatched
        .iter()
        .find(|payload| {
            payload.run_classifier_render
                && payload.classifier_clip_kind == ClassifierClipKind::Survey
        })
        .expect("the first frame's survey render");
    let survey_fields = survey.classifier_render_clip();
    let survey_start_ns = survey.classifier_render_start_ns.map(|ns| ns as i64);
    assert_eq!(survey_fields.clip_kind, Some(ClassifierClipKind::Survey));
    assert_eq!(survey_fields.clip_start_ns, survey_start_ns);
    let survey_options = survey_fields.helper_options.expect("a v2 request");
    assert!(survey_options.include_segment_rows);
    assert_eq!(survey_options.score_pooling, ClassifierScorePooling::Mean);
    let clip_options = event_clips(&dispatched)[0]
        .classifier_render_clip()
        .helper_options
        .expect("a v2 request");
    assert!(clip_options.include_segment_rows);
}

/// Compute stamps the clip fields on the render it publishes: an event clip's
/// render meta reads `clip_kind = event` after `run_math`.
#[tokio::test]
async fn computed_event_clip_renders_are_stamped_event() {
    let (dispatched, _) = dispatched_payloads(event_clip_config(true)).await;
    let clip = dispatched
        .into_iter()
        .find(|payload| payload.classifier_clip_kind == ClassifierClipKind::Event)
        .expect("an event clip");
    let crate::actors::dsp_compute::ComputeMathResult::Srp(result) =
        crate::actors::dsp_compute::run_math(clip)
    else {
        panic!("an event clip is not an onset window");
    };
    let meta = result.render_meta.expect("event clips render");
    assert_eq!(
        meta.classifier_clip.clip_kind,
        Some(ClassifierClipKind::Event)
    );
    assert!(meta.classifier_clip.helper_options.is_some());
}

#[tokio::test]
async fn event_clips_do_not_count_as_localization_attempts() {
    let (_, without_clips) = dispatched_payloads(event_clip_config(false)).await;
    let (dispatched, with_clips) = dispatched_payloads(event_clip_config(true)).await;
    assert!(!event_clips(&dispatched).is_empty());
    let attempts_without = without_clips.state.read().await.total_localization_attempts;
    let attempts_with = with_clips.state.read().await.total_localization_attempts;
    assert_eq!(
        attempts_with, attempts_without,
        "a clip repeats its event's published solve"
    );
}
