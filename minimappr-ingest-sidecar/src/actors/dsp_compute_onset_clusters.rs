//! Onset-cluster localization in the compute actor (plan package 1B).
//!
//! A `ComputePayload` carrying `onset_cluster_window` (cut by
//! `dsp_onset_cluster_window.rs`, plan 1A) runs
//! `minimappr_core::onset_clustering::localize_onset_clusters` with
//! `config.onset_clustering.clustering` on the window instead of the 80 ms
//! SRP solve, and publishes one `localization_result` per reported cluster
//! (`onset_cluster_manifest_fanout.rs`). Same inputs as the Python stage
//! (`onset_srp_localization_stage.py`): every covered layout sensor, its
//! node, the GCC-PHAT interpolation factor and the far-field default range.
//!
//! The window (plan 1A) arrives already cut, with the buffer's consumed
//! onsets; compute records this window's consumed onsets back through the
//! window's lane ticket so the buffer's next window skips them.
//!
//! An onset payload renders nothing and never consumes its source manifest:
//! the triggering payload owns both. The survey render that covers the
//! window is attributed to clusters by time downstream (plan 1F) from each
//! cluster's `onset_time_ns` and the shared analysis span.

use std::collections::BTreeMap;
use std::sync::Mutex;

use minimappr_core::detector_families::DetectorFamily;
use minimappr_core::localization_sensor_entry::ExcludedSensorPair;
use minimappr_core::onset_clustering::{
    localize_onset_clusters_with_cache, OnsetClusteringConfig, OnsetClusteringGeometryCache,
};
use tracing::{debug, warn};

use crate::{
    dsp_worker::{
        ComputePayload, NodeClockAssessments,
        OnsetClusterAnalysisWindow, SolveSensorLayout,
    },
    manifests::DspManifest,
    onset_cluster_manifest_fanout::{
        fan_out_onset_cluster_manifests, OnsetClusterAnalysisSpan, OnsetClusterFanoutInputs,
        OnsetClusterReportPolicy,
    },
};

const NANOSECONDS_PER_SECOND_F64: f64 = 1.0e9;
/// RMS floor before taking dBFS, so a silent channel reads -180 dB, not -inf.
const MINIMUM_RMS_FOR_DBFS: f64 = 1.0e-9;
const DECIBELS_PER_AMPLITUDE_DECADE: f64 = 20.0;

/// Geometry caches parked between windows. Windows run on the compute pool's
/// threads, so a window checks a cache out, uses it alone and checks it back
/// in; concurrent windows beyond this many build a temporary cache. Bounds
/// memory to this many caches (each bounded by its own geometry and pair-table
/// caps) whatever the pool size; a node layout rarely changes, so two cover
/// the steady state plus one overlapping window.
const PARKED_ONSET_GEOMETRY_CACHE_COUNT: usize = 2;

static PARKED_ONSET_GEOMETRY_CACHES: Mutex<Vec<OnsetClusteringGeometryCache>> =
    Mutex::new(Vec::new());

/// Run `use_cache` with a parked geometry cache (or a fresh one), then park it.
fn with_onset_geometry_cache<T>(use_cache: impl FnOnce(&mut OnsetClusteringGeometryCache) -> T) -> T {
    // A poisoned lock only means another window panicked mid-push/pop; the
    // Vec itself is still valid.
    let parked = PARKED_ONSET_GEOMETRY_CACHES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .pop();
    let mut cache = parked.unwrap_or_default();
    let output = use_cache(&mut cache);
    let mut parked_caches = PARKED_ONSET_GEOMETRY_CACHES
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if parked_caches.len() < PARKED_ONSET_GEOMETRY_CACHE_COUNT {
        parked_caches.push(cache);
    }
    output
}

/// Clusters localized from one window, ready to publish.
pub(crate) struct OnsetClusterComputeOutput {
    pub(crate) manifests: Vec<DspManifest>,
    pub(crate) window_cluster_count: usize,
    pub(crate) onset_count: usize,
}

impl OnsetClusterComputeOutput {
    fn empty() -> Self {
        Self {
            manifests: Vec::new(),
            window_cluster_count: 0,
            onset_count: 0,
        }
    }
}

/// Everything clustering reads besides the window (the window's
/// `clustering_input` already carries sound speed, interpolation factor and
/// far-field range).
pub(crate) struct OnsetClusterSolveContext<'a> {
    pub(crate) layout: &'a SolveSensorLayout,
    pub(crate) sound_speed_mps: f64,
    pub(crate) clustering: &'a OnsetClusteringConfig,
}

/// What every cluster manifest of the window shares besides the layout.
pub(crate) struct OnsetClusterPublishContext<'a> {
    pub(crate) source_manifest: &'a DspManifest,
    pub(crate) now_ns: u128,
    pub(crate) excluded_pairs: &'a [ExcludedSensorPair],
    pub(crate) node_clock_assessments: &'a NodeClockAssessments,
    pub(crate) detector_family: DetectorFamily,
    pub(crate) report_policy: OnsetClusterReportPolicy,
}

/// Layout channels the window covers, ascending (`active_sensor_indices`).
fn covered_layout_channels(window: &OnsetClusterAnalysisWindow) -> Vec<usize> {
    let mut channels: Vec<usize> = window
        .buffer_channel_by_sensor_id
        .values()
        .copied()
        .collect();
    channels.sort_unstable();
    channels
}

/// Loudest sensor RMS of each node over the window, in dBFS.
fn received_level_dbfs_by_node(window: &OnsetClusterAnalysisWindow) -> BTreeMap<String, f32> {
    let input = &window.clustering_input;
    let mut levels: BTreeMap<String, f32> = BTreeMap::new();
    for (sensor_id, signal) in &input.sensor_signals {
        let Some(node_id) = input.sensor_node_ids.get(sensor_id) else {
            continue;
        };
        if signal.is_empty() {
            continue;
        }
        let rms =
            (signal.iter().map(|sample| sample * sample).sum::<f64>() / signal.len() as f64).sqrt();
        let level_dbfs =
            (DECIBELS_PER_AMPLITUDE_DECADE * rms.max(MINIMUM_RMS_FOR_DBFS).log10()) as f32;
        let entry = levels.entry(node_id.clone()).or_insert(level_dbfs);
        *entry = entry.max(level_dbfs);
    }
    levels
}

/// The analysed span: from the window start for as many samples as were cut.
fn analysis_span(
    window: &OnsetClusterAnalysisWindow,
    sample_count: usize,
) -> OnsetClusterAnalysisSpan {
    let sample_rate_hz = window.clustering_input.sample_rate_hz;
    let duration_ns = (sample_count as f64 * NANOSECONDS_PER_SECOND_F64
        / f64::from(sample_rate_hz))
    .round() as i128;
    OnsetClusterAnalysisSpan {
        analysis_window_id: window.analysis_window_id.clone(),
        start_ns: window.span.span_start_ns,
        end_ns: window.span.span_start_ns + duration_ns,
        sample_rate_hz,
    }
}

/// Cluster the window, record its consumed onsets in the buffer's lane and
/// build one manifest per reported cluster.
pub(crate) fn localize_onset_cluster_window(
    context: &OnsetClusterSolveContext<'_>,
    publish: &OnsetClusterPublishContext<'_>,
    window: &OnsetClusterAnalysisWindow,
) -> OnsetClusterComputeOutput {
    let input = &window.clustering_input;
    let sample_count = input
        .sensor_signals
        .values()
        .map(Vec::len)
        .min()
        .unwrap_or(0);
    if sample_count == 0 {
        debug!("onset cluster window has no covered sensor; nothing to localize");
        return OnsetClusterComputeOutput::empty();
    }
    let result = with_onset_geometry_cache(|cache| {
        localize_onset_clusters_with_cache(input, context.clustering, cache)
    });
    window.record_clustering_result(&result);
    let span = analysis_span(window, sample_count);
    let received_levels = received_level_dbfs_by_node(window);
    let used_channels = covered_layout_channels(window);
    let manifests = fan_out_onset_cluster_manifests(
        &result,
        &OnsetClusterFanoutInputs {
            source_manifest: publish.source_manifest,
            now_ns: publish.now_ns,
            layout: context.layout,
            active_sensor_indices: &used_channels,
            excluded_pairs: publish.excluded_pairs,
            node_clock_assessments: publish.node_clock_assessments,
            detector_family: publish.detector_family,
            sound_speed_mps: context.sound_speed_mps as f32,
            received_level_dbfs_by_node: &received_levels,
            span: &span,
        },
        publish.report_policy,
    );
    OnsetClusterComputeOutput {
        manifests,
        window_cluster_count: result.clusters.len(),
        onset_count: result.onset_count,
    }
}

/// `Some` exactly when the payload is an onset analysis window.
pub(crate) fn compute_onset_cluster_window(
    payload: &ComputePayload,
) -> Option<OnsetClusterComputeOutput> {
    let window = payload.onset_cluster_window.as_ref()?;
    let context = OnsetClusterSolveContext {
        layout: &payload.sensor_layout,
        sound_speed_mps: f64::from(payload.effective_sound_speed_mps),
        clustering: &payload.config.onset_clustering.clustering,
    };
    let publish = OnsetClusterPublishContext {
        source_manifest: &payload.manifest,
        now_ns: payload.now_ns,
        excluded_pairs: payload.pair_admission.excluded_pairs(),
        node_clock_assessments: &payload.node_clock_assessments,
        detector_family: payload.detector_family,
        report_policy: OnsetClusterReportPolicy {
            promote_band_distinct_tentative: payload
                .config
                .onset_clustering
                .promote_band_distinct_tentative,
        },
    };
    Some(localize_onset_cluster_window(&context, &publish, window))
}

/// Publish every cluster manifest like a regular `localization_result`
/// (SSE publisher, else the recent-results ring; disk only for disk-backed
/// ingest).
pub(crate) async fn publish_onset_cluster_manifests(
    payload: &ComputePayload,
    output: OnsetClusterComputeOutput,
) {
    debug!(
        stream_key = %payload.stream_key,
        onset_count = output.onset_count,
        window_cluster_count = output.window_cluster_count,
        reported_cluster_count = output.manifests.len(),
        "onset cluster window localized"
    );
    // Not `source_manifest_was_persisted`: the window template carries the
    // memory-path marker even on disk-backed ingest.
    if payload.persist_results_to_disk {
        for manifest in &output.manifests {
            if let Err(error) = payload.manifest_store.publish(manifest.clone()).await {
                warn!(
                    manifest_id = %payload.manifest.manifest_id,
                    error = %error,
                    "DSP worker failed to publish onset cluster localization manifest"
                );
            }
        }
    }
    {
        let mut state = payload.state.write().await;
        state.last_processed_ns = Some(payload.now_ns);
        state.total_localization_results += output.manifests.len() as u64;
    }
    for manifest in output.manifests {
        match payload.dsp_event_publisher.as_ref() {
            Some(publisher) => {
                let _ = publisher.publish(manifest).await;
            }
            None => {
                let mut state = payload.state.write().await;
                super::dsp_compute::push_recent_result(&mut state, manifest);
            }
        }
    }
}

#[cfg(test)]
#[path = "dsp_compute_onset_clusters_tests.rs"]
mod dsp_compute_onset_clusters_tests;
