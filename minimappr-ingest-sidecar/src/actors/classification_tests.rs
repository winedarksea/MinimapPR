//! Classification order (`classification_priority_queue`) and the v2 helper
//! request an event clip sends.

use std::sync::Arc;

use minimappr_core::detector_families::{
    ClassifierClipKind, ClassifierScorePooling, DetectorFamily,
};
use tokio::sync::RwLock;

use super::*;
use crate::{
    classifier_helper_protocol::ClassifierHelperRequestOptions,
    dsp_render_output::{
        build_render_result, compute_render_bytes, ClassifierRenderClipFields, RenderComputeRequest,
    },
    dsp_worker::DspWorkerConfig,
};

const TEST_SAMPLE_RATE_HZ: u32 = 16_000;
const TEST_RENDER_SAMPLES: usize = 160;
const TEST_CHANNEL_CAPACITY: usize = 8;

fn source_manifest(manifest_id: &str) -> DspManifest {
    DspManifest {
        manifest_id: manifest_id.to_string(),
        manifest_type: "raw_journal_append".to_string(),
        created_ns: 1,
        source_handles: vec![],
        derived_handle: None,
        localization: None,
        classifier_render: None,
        birdnet: None,
        coverage_stats: None,
        promotion_ready: false,
        env_samples: None,
        node_context: None,
        cluster_id: None,
        cluster_sensor_positions: None,
        raw_payload: None,
        raw_render_bytes: None,
        raw_audio_frame: None,
        raw_audio_bytes: None,
    }
}

fn event_clip_fields(clip_start_ns: i64) -> ClassifierRenderClipFields {
    let detector_family = DetectorFamily::Impulse;
    ClassifierRenderClipFields {
        clip_kind: Some(ClassifierClipKind::Event),
        detector_family: Some(detector_family),
        clip_start_ns: Some(clip_start_ns),
        helper_options: ClassifierHelperRequestOptions::when_needed(
            ClassifierScorePooling::MaxOverFrames,
            false,
            Some(ClassifierClipKind::Event),
            Some(detector_family),
            Some(clip_start_ns),
        ),
    }
}

/// A request built the way compute builds it; `source_id` names it.
fn classification_request(
    source_id: &str,
    clip: ClassifierRenderClipFields,
) -> ClassificationRequest {
    let config = DspWorkerConfig::default();
    let channels = vec![vec![0.1_f32; TEST_RENDER_SAMPLES]];
    let (bytes, meta) = compute_render_bytes(RenderComputeRequest {
        config: &config,
        sound_speed_mps: config.sound_speed_mps,
        channels: &channels,
        mic_positions_m: &[[0.0, 0.0, 0.0]],
        sample_rate_hz: TEST_SAMPLE_RATE_HZ,
        localization: None,
        fallback_reason: None,
        render_start_ns: None,
        render_end_ns: None,
    });
    let result = build_render_result(
        &source_manifest(source_id),
        "node-a__audio_main",
        bytes,
        meta.with_classifier_clip(clip),
        None,
        Vec::new(),
        1,
        TEST_SAMPLE_RATE_HZ,
    );
    ClassificationRequest {
        pcm_bytes: result.pcm_bytes.clone().unwrap(),
        sample_rate_hz: result.sample_rate_hz,
        pending_manifest: result.pending_manifest.clone().unwrap(),
        raw_render_bytes: None,
        helper_options: result.classifier_helper_options,
    }
}

fn survey(source_id: &str) -> ClassificationRequest {
    classification_request(source_id, ClassifierRenderClipFields::default())
}

fn event(source_id: &str) -> ClassificationRequest {
    classification_request(source_id, event_clip_fields(1_000))
}

/// The clip kinds of every queued request, in classification order.
fn popped_kinds(queue: &mut ClassificationPriorityQueue) -> Vec<ClassifierClipKind> {
    std::iter::from_fn(|| queue.pop_next())
        .map(|request| classification_request_clip_kind(&request))
        .collect()
}

#[test]
fn surveys_stay_fifo_until_an_event_clip_appears() {
    let mut queue = ClassificationPriorityQueue::default();
    queue.push(survey("s1"));
    queue.push(survey("s2"));
    assert!(!queue.prioritising_event_clips());
    assert!(
        queue.shed_backlog_beyond(0).len() == 2,
        "shedding is per kind"
    );
    queue.push(survey("s3"));
    queue.push(event("e1"));
    assert!(queue.prioritising_event_clips());
    assert_eq!(
        popped_kinds(&mut queue),
        vec![ClassifierClipKind::Event, ClassifierClipKind::Survey]
    );
    assert!(queue.is_empty());
}

#[test]
fn the_oldest_request_of_a_full_kind_is_shed() {
    let mut queue = ClassificationPriorityQueue::default();
    for _ in 0..3 {
        queue.push(survey("s"));
    }
    queue.push(event("e"));
    let shed = queue.shed_backlog_beyond(2);
    assert_eq!(shed.len(), 1);
    assert_eq!(
        classification_request_clip_kind(&shed[0]),
        ClassifierClipKind::Survey
    );
    assert_eq!(
        popped_kinds(&mut queue),
        vec![
            ClassifierClipKind::Event,
            ClassifierClipKind::Survey,
            ClassifierClipKind::Survey
        ]
    );
}

/// A helper that labels each request with what it was asked: `v1`, or the
/// v2 clip kind and pooling.
const ECHO_HELPER_SCRIPT: &str = r#"
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    if request.get("protocol_version") == 2:
        label = request["clip_kind"] + ":" + request["score_pooling"]
    else:
        label = "v1"
    print(json.dumps({"request_id": request["request_id"], "label": label,
                      "label_confidence": 0.5, "scores": {}}), flush=True)
"#;

fn python3_available() -> bool {
    std::process::Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|output| output.status.success())
}

#[tokio::test]
async fn event_clips_are_classified_first_with_their_v2_request() {
    if !python3_available() {
        eprintln!("python3 not on PATH; skipping the echo-helper worker test");
        return;
    }
    let command_json = serde_json::to_string(&["python3", "-c", ECHO_HELPER_SCRIPT]).unwrap();
    let annotator = ManifestClassificationAnnotator::from_command_json(Some(&command_json))
        .unwrap()
        .unwrap();
    let state = Arc::new(RwLock::new(crate::dsp_worker::DspWorkerState::default()));
    let publisher = DspEventPublisher::new(state.clone(), 64, 64, 50);
    let mut published = publisher.subscribe();
    let (tx, rx) = flume::bounded(TEST_CHANNEL_CAPACITY);
    // The first event clip switches the worker to priority order; the
    // surveys queued behind it then wait for the later event clip.
    for request in [event("e1"), survey("s1"), survey("s2"), event("e2")] {
        tx.send(request).unwrap();
    }
    drop(tx);
    ClassificationWorker {
        annotator,
        rx,
        dsp_event_publisher: Some(publisher),
        state: state.clone(),
    }
    .run_loop()
    .await;
    let labels: Vec<(ClassifierClipKind, String)> =
        std::iter::from_fn(|| published.try_recv().ok())
            .map(|event| {
                let manifest = event.manifest;
                let clip_kind = manifest
                    .classifier_render
                    .as_ref()
                    .and_then(|render| render.clip_kind)
                    .unwrap_or_default();
                let label = manifest
                    .birdnet
                    .and_then(|birdnet| birdnet.label)
                    .unwrap_or_default();
                (clip_kind, label)
            })
            .collect();
    assert_eq!(
        labels,
        vec![
            (
                ClassifierClipKind::Event,
                "event:max_over_frames".to_string()
            ),
            (
                ClassifierClipKind::Event,
                "event:max_over_frames".to_string()
            ),
            (ClassifierClipKind::Survey, "v1".to_string()),
            (ClassifierClipKind::Survey, "v1".to_string()),
        ]
    );
}

/// A v2 helper that answers every request with two timed segment rows.
const SEGMENT_ROWS_HELPER_SCRIPT: &str = r#"
import json, sys
for line in sys.stdin:
    request = json.loads(line)
    rows = [{"start_seconds": 0.0, "end_seconds": 3.0, "label": "Robin", "confidence": 0.8, "scores": {}},
            {"start_seconds": 3.0, "end_seconds": 6.0, "label": "Wren", "confidence": 0.6, "scores": {}}]
    print(json.dumps({"request_id": request["request_id"], "label": "Robin",
                      "label_confidence": 0.8, "scores": {}, "protocol_version": 2,
                      "score_pooling_applied": request["score_pooling"],
                      "segment_rows": rows}), flush=True)
"#;

/// Helper rows reach the published manifest as `birdnet.segment_rows`
/// (plan 1E/1F: Python binds time-bound labels from them).
#[tokio::test]
async fn helper_segment_rows_are_published_on_the_render_manifest() {
    if !python3_available() {
        eprintln!("python3 not on PATH; skipping the segment-rows helper test");
        return;
    }
    let command_json =
        serde_json::to_string(&["python3", "-c", SEGMENT_ROWS_HELPER_SCRIPT]).unwrap();
    let annotator = ManifestClassificationAnnotator::from_command_json(Some(&command_json))
        .unwrap()
        .unwrap();
    let state = Arc::new(RwLock::new(crate::dsp_worker::DspWorkerState::default()));
    let publisher = DspEventPublisher::new(state.clone(), 64, 64, 50);
    let mut published = publisher.subscribe();
    let (tx, rx) = flume::bounded(TEST_CHANNEL_CAPACITY);
    let survey_with_rows = ClassifierRenderClipFields {
        clip_kind: Some(ClassifierClipKind::Survey),
        detector_family: None,
        clip_start_ns: Some(5_000),
        helper_options: ClassifierHelperRequestOptions::when_needed(
            ClassifierScorePooling::Mean,
            true,
            Some(ClassifierClipKind::Survey),
            None,
            Some(5_000),
        ),
    };
    tx.send(classification_request("s-rows", survey_with_rows))
        .unwrap();
    drop(tx);
    ClassificationWorker {
        annotator,
        rx,
        dsp_event_publisher: Some(publisher),
        state: state.clone(),
    }
    .run_loop()
    .await;
    let manifest = published.try_recv().unwrap().manifest;
    let birdnet = manifest.birdnet.unwrap();
    let rows = birdnet.segment_rows.expect("rows published");
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[1].label.as_deref(), Some("Wren"));
    assert_eq!(rows[1].start_seconds, 3.0);
    let wire = serde_json::to_value(&rows).unwrap();
    assert_eq!(wire[0]["end_seconds"], 3.0);
}
