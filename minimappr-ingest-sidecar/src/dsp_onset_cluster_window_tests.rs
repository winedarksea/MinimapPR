//! Tests for `dsp_onset_cluster_window` (plan 1A): span policy, the Python
//! serial lane (span-wait mirror: `onset_cluster_span_coverage_tests.rs`), and the worker path end to end on a
//! two-tetra cluster buffer.

use std::collections::BTreeMap;
use std::sync::atomic::AtomicU64;

use super::onset_cluster_buffer_lane::OnsetClusterBufferLane;
use super::onset_cluster_span_coverage::{ONSET_SPAN_STOP_ALL_COVERED, ONSET_SPAN_STOP_STALLED};
use super::*;
use crate::derived_cache::{DerivedCache, DerivedCacheConfig};
use crate::dsp_worker::dsp_worker_tests::{
    raw_manifest_for_payload_with_metadata, store_forward_payload_with_channel_count,
};
use crate::manifests::ManifestStore;
use minimappr_core::onset_clustering::consumed_onset_memory::ConsumedOnsetMemory;
use minimappr_core::onset_clustering::OnsetClusteringResult;
use tokio::sync::RwLock;

const NS: i128 = 1_000_000_000;

// ------------------------------------------------------------ span policy

#[test]
fn span_mirrors_python_window_policy() {
    // Two sensors 34.3 m apart at 343 m/s: 0.1 s max delay.
    let positions = [[0.0, 0.0, 0.0], [34.3, 0.0, 0.0]];
    let span = OnsetAnalysisSpan::for_trigger(10 * NS, 0.3, 1.2, &positions, 343.0);
    assert_eq!(span.span_start_ns, 10 * NS - 300_000_000);
    // int((1.2 + 0.1) * 1e9) truncates the float product, as Python does.
    let expected_post_ns = ((1.2_f64 + 34.3 / 343.0) * 1e9).trunc() as i128;
    assert_eq!(span.span_end_ns, 10 * NS + expected_post_ns);
    assert_eq!(
        span.center_time_ns(),
        (span.span_start_ns + span.span_end_ns).div_euclid(2)
    );
    assert!(
        (span.window_seconds() - (span.span_end_ns - span.span_start_ns) as f64 / 1e9).abs()
            < 1e-12
    );
}

#[test]
fn single_sensor_span_has_no_delay_margin() {
    let span = OnsetAnalysisSpan::for_trigger(0, 0.0, 1.0, &[[1.0, 2.0, 3.0]], 343.0);
    assert_eq!((span.span_start_ns, span.span_end_ns), (0, NS));
}

// ------------------------------------------------------------- serial lane

fn result_consuming(node_id: &str, samples: Vec<usize>) -> OnsetClusteringResult {
    OnsetClusteringResult {
        clusters: Vec::new(),
        onset_count: samples.len(),
        frame_count: samples.len(),
        consumed_onset_samples_by_node: BTreeMap::from([(node_id.to_string(), samples)]),
    }
}

#[test]
fn lane_is_busy_until_the_ticket_drops_and_records_once() {
    let lane = OnsetClusterBufferLane::default();
    assert!(!lane.is_busy());
    let opened = lane.open(10 * NS, 16_000, 10 * NS, 6.0);
    assert!(opened.consumed_onset_samples_by_node.is_empty());
    assert!(lane.is_busy());
    let result = result_consuming("node-a", vec![1_600]);
    opened.ticket.record_clustering_result(&result);
    opened.ticket.record_clustering_result(&result);
    drop(opened.ticket);
    assert!(!lane.is_busy());
    assert_eq!(
        lane.consumed_onset_times_ns(),
        BTreeMap::from([("node-a".to_string(), vec![10 * NS + 100_000_000])])
    );
    // The next window sees it relative to its own start (0.05 s later).
    let next = lane.open(10 * NS + 50_000_000, 16_000, 11 * NS, 6.0);
    assert_eq!(
        next.consumed_onset_samples_by_node,
        BTreeMap::from([("node-a".to_string(), vec![800])])
    );
}

#[test]
fn dropping_an_unrecorded_ticket_frees_the_lane() {
    let lane = OnsetClusterBufferLane::default();
    drop(lane.open(0, 16_000, 0, 6.0).ticket);
    assert!(!lane.is_busy());
    assert!(lane.consumed_onset_times_ns().is_empty());
}

// ------------------------------------------------------------ worker path

const CLUSTER_ID: &str = "onset-window";
const CLUSTER_BUFFER_KEY: &str = "cluster::onset-window::audio_main";
const NODE_A: &str = "node-a";
const NODE_B: &str = "node-b";
const TETRA_CHANNEL_COUNT: usize = 4;
const FRAME_SAMPLES: u64 = 512;
const FRAME_DURATION_NS: u64 = 32_000_000;
const STREAM_START_NS: u64 = 1_000_000_000;
const NODE_SEPARATION_M: f32 = 5.0;
const NODE_HEIGHT_M: f32 = 1.5;
/// Covers the second trigger's window (0.8 s cooldown + 1.2 s post + delay).
const FRAMES_TO_COVER_SECOND_TRIGGER_WINDOW: usize = 70;

struct OnsetWindowHarness {
    tmp: tempfile::TempDir,
    worker: DspWorker,
    clock_now_ns: Arc<AtomicU64>,
}

fn onset_config(enabled: bool) -> DspWorkerConfig {
    let mut config = DspWorkerConfig {
        classifier_render_min_interval_seconds: 1.0e6,
        localization_rms_gate: 0.0,
        ..DspWorkerConfig::default()
    };
    config.onset_clustering.enabled = enabled;
    config
}

fn cluster_positions() -> Vec<(String, [f32; 3])> {
    [(NODE_A, 0.0_f32), (NODE_B, NODE_SEPARATION_M)]
        .iter()
        .flat_map(|(node_id, east_m)| {
            SIRITH_MIC_POSITIONS_M
                .iter()
                .enumerate()
                .map(move |(channel, offset)| {
                    (
                        format!("{node_id}:ch{channel}"),
                        [east_m + offset[0], offset[1], NODE_HEIGHT_M + offset[2]],
                    )
                })
        })
        .collect()
}

impl OnsetWindowHarness {
    async fn new(config: DspWorkerConfig) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let manifest_store = ManifestStore::new(tmp.path());
        manifest_store.ensure_initialized().await.unwrap();
        let derived_cache = DerivedCache::new(
            tmp.path(),
            DerivedCacheConfig {
                budget_bytes: 16_777_216,
                admission_reserve_bytes: 0,
            },
        );
        derived_cache.ensure_initialized().await.unwrap();
        let state: SharedDspState = Arc::new(RwLock::new(Default::default()));
        let clock_now_ns = Arc::new(AtomicU64::new(0));
        let mut worker = DspWorker::new(manifest_store, derived_cache, config, state);
        worker
            .onset_cluster_windows
            .set_clock(CoverageWaitClock::Manual(clock_now_ns.clone()));
        Self {
            tmp,
            worker,
            clock_now_ns,
        }
    }

    async fn frame(&self, node_id: &str, frame_index: usize) -> DspManifest {
        let frame = frame_index as u64;
        raw_manifest_for_payload_with_metadata(
            self.tmp.path(),
            &format!("manifest-{node_id}-{frame_index}"),
            &format!("seg-{node_id}-{frame_index}"),
            &format!("{node_id}__audio_main__0001"),
            store_forward_payload_with_channel_count(
                STREAM_START_NS + frame * FRAME_DURATION_NS,
                frame * FRAME_SAMPLES,
                frame + 1,
                TETRA_CHANNEL_COUNT,
            ),
            Some(CLUSTER_ID.to_string()),
            Some(cluster_positions()),
        )
        .await
    }

    /// One poll batch; returns the onset-window payloads it dispatched.
    async fn batch(&mut self, manifests: Vec<DspManifest>) -> Vec<ComputePayload> {
        self.clock_now_ns
            .fetch_add(FRAME_DURATION_NS, Ordering::AcqRel);
        let mut dispatched = Vec::new();
        let count = manifests.len();
        self.worker
            .ingest_batch_and_dispatch(manifests, count, &mut |payload| dispatched.push(payload))
            .await;
        dispatched
            .into_iter()
            .filter(|payload| payload.onset_cluster_window.is_some())
            .collect()
    }

    async fn deliver_frames(
        &mut self,
        frames: std::ops::Range<usize>,
        nodes: &[&str],
    ) -> Vec<ComputePayload> {
        let mut released = Vec::new();
        for frame_index in frames {
            let mut manifests = Vec::new();
            for node in nodes {
                manifests.push(self.frame(node, frame_index).await);
            }
            released.extend(self.batch(manifests).await);
        }
        released
    }
}

fn window(payload: &ComputePayload) -> &OnsetClusterAnalysisWindow {
    payload.onset_cluster_window.as_ref().unwrap()
}

#[tokio::test]
async fn covered_window_is_cut_from_every_member_channel() {
    let mut harness = OnsetWindowHarness::new(onset_config(true)).await;
    let released = harness
        .deliver_frames(0..FRAMES_TO_COVER_SECOND_TRIGGER_WINDOW, &[NODE_A, NODE_B])
        .await;
    // The first trigger's pre-roll precedes the stream (dropped); the second
    // trigger's window is covered by both nodes.
    assert_eq!(released.len(), 1);
    let payload = &released[0];
    let window = window(payload);
    assert_eq!(payload.attempt_kind, SolveAttemptKind::OnsetCluster);
    assert_eq!(payload.stream_key, CLUSTER_BUFFER_KEY);
    assert!(!payload.run_srp && !payload.run_classifier_render && payload.skip_localization_result);
    assert_eq!(window.coverage_stop_reason, ONSET_SPAN_STOP_ALL_COVERED);
    assert!(window.uncovered_sensor_ids.is_empty());
    let input = &window.clustering_input;
    assert_eq!(input.sensor_signals.len(), 2 * TETRA_CHANNEL_COUNT);
    assert_eq!(input.sample_rate_hz, 16_000);
    assert!(input.consumed_onset_samples_by_node.is_empty());
    let expected_samples = (window.span.window_seconds() * 16_000.0).round() as usize;
    assert!(input
        .sensor_signals
        .values()
        .all(|signal| signal.len() == expected_samples));
    assert_eq!(input.sensor_node_ids["node-b:ch2"], NODE_B);
    assert_eq!(
        window.buffer_channel_by_sensor_id.len(),
        2 * TETRA_CHANNEL_COUNT
    );
    assert_eq!(payload.active_channels.len(), 2 * TETRA_CHANNEL_COUNT);
    // Pre-roll and post-roll from the launch config around the trigger.
    let launch = &payload.config.onset_clustering;
    assert_eq!(
        window.span.trigger_event_time_ns - window.span.span_start_ns,
        (launch.analysis_pre_trigger_seconds * 1e9) as i128
    );
    assert!(
        window.span.span_end_ns - window.span.trigger_event_time_ns
            > (launch.analysis_post_trigger_seconds * 1e9) as i128
    );
    assert_eq!(
        window.sample_time_ns(16_000),
        window.span.span_start_ns + NS
    );
}

#[tokio::test]
async fn one_window_per_buffer_is_in_flight_and_memory_flows_to_the_next() {
    let mut harness = OnsetWindowHarness::new(onset_config(true)).await;
    let mut released = harness
        .deliver_frames(0..FRAMES_TO_COVER_SECOND_TRIGGER_WINDOW, &[NODE_A, NODE_B])
        .await;
    let first = released.pop().unwrap();
    assert!(harness
        .worker
        .onset_cluster_windows
        .lane_is_busy(CLUSTER_BUFFER_KEY));
    // Later windows become covered but wait for the lane.
    let while_busy = harness
        .deliver_frames(
            FRAMES_TO_COVER_SECOND_TRIGGER_WINDOW..120,
            &[NODE_A, NODE_B],
        )
        .await;
    assert!(while_busy.is_empty());
    assert!(
        harness
            .worker
            .onset_cluster_windows
            .pending_count(CLUSTER_BUFFER_KEY)
            >= 2
    );
    // Compute records what it consumed (0.3 s into the window) and drops it.
    let first_window = window(&first).clone();
    let first_span = first_window.span;
    first_window.record_clustering_result(&result_consuming(NODE_A, vec![4_800]));
    drop(first_window);
    drop(first);
    assert!(!harness
        .worker
        .onset_cluster_windows
        .lane_is_busy(CLUSTER_BUFFER_KEY));
    let next = harness.batch(Vec::new()).await;
    assert_eq!(next.len(), 1, "exactly one window leaves per lane release");
    let second = window(&next[0]);
    let mut expected = ConsumedOnsetMemory::new();
    expected.remember(
        &BTreeMap::from([(NODE_A.to_string(), vec![4_800_usize])]),
        first_span.span_start_ns,
        16_000,
        first_span.trigger_event_time_ns,
        6.0,
    );
    assert_eq!(
        second.clustering_input.consumed_onset_samples_by_node,
        expected.consumed_samples_relative_to(second.span.span_start_ns, 16_000)
    );
}

#[tokio::test]
async fn stalled_member_is_left_out_after_the_stall_budget() {
    let mut harness = OnsetWindowHarness::new(onset_config(true)).await;
    // Node b stops streaming before the second trigger's window is covered.
    let mut released = harness.deliver_frames(0..40, &[NODE_A, NODE_B]).await;
    released.extend(
        harness
            .deliver_frames(40..FRAMES_TO_COVER_SECOND_TRIGGER_WINDOW, &[NODE_A])
            .await,
    );
    assert!(
        released.is_empty(),
        "node b is still within its stall budget"
    );
    harness.clock_now_ns.fetch_add(
        (harness
            .worker
            .config
            .onset_clustering
            .buffer_wait_max_seconds
            * 1e9) as u64,
        Ordering::AcqRel,
    );
    let released = harness.batch(Vec::new()).await;
    assert_eq!(released.len(), 1);
    let window = window(&released[0]);
    assert_eq!(window.coverage_stop_reason, ONSET_SPAN_STOP_STALLED);
    assert_eq!(window.uncovered_sensor_ids.len(), TETRA_CHANNEL_COUNT);
    assert!(window
        .uncovered_sensor_ids
        .iter()
        .all(|sensor| sensor.starts_with(NODE_B)));
    assert!(window
        .clustering_input
        .sensor_signals
        .keys()
        .all(|sensor| sensor.starts_with(NODE_A)));
}

#[tokio::test]
async fn disabled_clustering_queues_and_releases_nothing() {
    let mut harness = OnsetWindowHarness::new(onset_config(false)).await;
    let released = harness
        .deliver_frames(0..FRAMES_TO_COVER_SECOND_TRIGGER_WINDOW, &[NODE_A, NODE_B])
        .await;
    assert!(released.is_empty());
    assert_eq!(
        harness
            .worker
            .onset_cluster_windows
            .pending_count(CLUSTER_BUFFER_KEY),
        0
    );
}

#[tokio::test]
async fn forgetting_the_buffer_drops_its_windows() {
    let mut harness = OnsetWindowHarness::new(onset_config(true)).await;
    harness.deliver_frames(0..40, &[NODE_A, NODE_B]).await;
    assert!(
        harness
            .worker
            .onset_cluster_windows
            .pending_count(CLUSTER_BUFFER_KEY)
            > 0
    );
    harness
        .worker
        .onset_cluster_windows
        .forget_buffer(CLUSTER_BUFFER_KEY);
    assert_eq!(
        harness
            .worker
            .onset_cluster_windows
            .pending_count(CLUSTER_BUFFER_KEY),
        0
    );
}

/// Cluster manifests persist by the payload's own disk-backed flag, not the
/// window template's memory-path marker (`raw_payload = Some(empty)`).
#[tokio::test]
async fn cluster_manifests_persist_by_the_payload_flag_not_the_template_marker() {
    let mut harness = OnsetWindowHarness::new(onset_config(true)).await;
    let mut released = harness
        .deliver_frames(0..FRAMES_TO_COVER_SECOND_TRIGGER_WINDOW, &[NODE_A, NODE_B])
        .await;
    let mut payload = released.remove(0);
    assert!(
        !payload.persist_results_to_disk,
        "channel-delivered frames are memory-path"
    );
    assert!(payload.manifest.raw_payload.is_some(), "template marker");
    let cluster_manifest = |manifest_id: &str| DspManifest {
        manifest_id: manifest_id.to_string(),
        manifest_type: "localization_result".to_string(),
        raw_payload: None,
        ..payload.manifest.clone()
    };
    let output = |manifest_id: &str| crate::actors::dsp_compute_onset_clusters::OnsetClusterComputeOutput {
        manifests: vec![cluster_manifest(manifest_id)],
        window_cluster_count: 1,
        onset_count: 1,
    };
    let store = payload.manifest_store.clone();
    crate::actors::dsp_compute_onset_clusters::publish_onset_cluster_manifests(
        &payload,
        output("cluster-memory"),
    )
    .await;
    assert!(store.query_pending("localization_result").await.unwrap().is_empty());

    payload.persist_results_to_disk = true;
    crate::actors::dsp_compute_onset_clusters::publish_onset_cluster_manifests(
        &payload,
        output("cluster-disk"),
    )
    .await;
    let persisted = store.query_pending("localization_result").await.unwrap();
    assert_eq!(persisted.len(), 1);
    assert_eq!(persisted[0].manifest_id, "cluster-disk");
}
