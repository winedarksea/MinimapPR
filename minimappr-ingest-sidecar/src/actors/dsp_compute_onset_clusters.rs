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
//! An onset payload renders nothing and never consumes its source manifest:
//! the triggering payload owns both. The survey render that covers the
//! window is attributed to clusters by time downstream (plan 1F) from each
//! cluster's `onset_time_ns` and the shared analysis span.

use std::collections::BTreeMap;
use std::sync::Arc;

use minimappr_core::detector_families::DetectorFamily;
use minimappr_core::localization_sensor_entry::ExcludedSensorPair;
use minimappr_core::onset_clustering::{
    localize_onset_clusters, OnsetClusteringConfig, OnsetClusteringInput, OnsetClusteringResult,
};
use tracing::{debug, warn};

use crate::{
    dsp_worker::{
        source_manifest_was_persisted, ComputePayload, NodeClockAssessments,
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
const MINIMUM_RMS_FOR_DBFS: f32 = 1.0e-9;
const DECIBELS_PER_AMPLITUDE_DECADE: f32 = 20.0;

/// What compute needs from one analysis window (plan 1A cuts it).
#[derive(Clone, Default)]
pub(crate) struct OnsetClusterWindowSamples {
    /// Packet-derived time of sample 0 on the buffer's shared timeline.
    pub(crate) window_start_ns: i128,
    pub(crate) sample_rate_hz: u32,
    /// One window per `sensor_layout` channel (same index); empty = that
    /// sensor does not cover the span and is left out.
    pub(crate) channel_signals: Vec<Vec<f32>>,
    /// Onsets an earlier overlapping window already localized, per node, as
    /// sample indices into this window (`consumed_onset_memory`).
    pub(crate) consumed_onset_samples_by_node: BTreeMap<String, Vec<usize>>,
    /// Receives this window's consumed onsets after clustering, so the
    /// per-buffer memory can skip them in the next overlapping window
    /// (compute runs off the worker, so the result cannot be returned).
    pub(crate) consumed_onset_sink: Option<ConsumedOnsetSink>,
}

impl std::fmt::Debug for OnsetClusterWindowSamples {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OnsetClusterWindowSamples")
            .field("window_start_ns", &self.window_start_ns)
            .field("sample_rate_hz", &self.sample_rate_hz)
            .field("channel_count", &self.channel_signals.len())
            .field(
                "consumed_onset_samples_by_node",
                &self.consumed_onset_samples_by_node,
            )
            .field("has_consumed_onset_sink", &self.consumed_onset_sink.is_some())
            .finish()
    }
}

/// One window's consumed onsets (the Python `_remember` input).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ConsumedOnsetReport {
    pub(crate) window_start_ns: i128,
    pub(crate) sample_rate_hz: u32,
    pub(crate) consumed_onset_samples_by_node: BTreeMap<String, Vec<usize>>,
}

pub(crate) type ConsumedOnsetSink = Arc<dyn Fn(ConsumedOnsetReport) + Send + Sync>;

/// The 1A -> 1B seam. Until 1A gives `OnsetClusterAnalysisWindow` its
/// fields, no window carries samples. Integration: 1A embeds
/// `OnsetClusterWindowSamples` as `samples` and this returns
/// `Some(&window.samples)`.
fn analysis_window_samples(
    window: &OnsetClusterAnalysisWindow,
) -> Option<&OnsetClusterWindowSamples> {
    let _ = window;
    None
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

/// Everything clustering reads besides the samples.
pub(crate) struct OnsetClusterSolveContext<'a> {
    pub(crate) layout: &'a SolveSensorLayout,
    pub(crate) sound_speed_mps: f64,
    pub(crate) interpolation_factor: usize,
    pub(crate) far_field_default_range_m: f64,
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

/// The clustering input: covered, solve-eligible layout sensors, cut to the
/// shortest covered window (Python truncates to `min(window.size)`).
/// Returns the input and the layout channels it holds.
pub(crate) fn onset_clustering_input(
    context: &OnsetClusterSolveContext<'_>,
    samples: &OnsetClusterWindowSamples,
) -> (OnsetClusteringInput, Vec<usize>) {
    let layout = context.layout;
    let used_channels: Vec<usize> = (0..layout.sensors.len())
        .filter(|&channel| {
            samples
                .channel_signals
                .get(channel)
                .is_some_and(|signal| !signal.is_empty())
                && !layout
                    .excluded_sensors
                    .iter()
                    .any(|excluded| excluded.sensor_index == channel)
        })
        .collect();
    let length = used_channels
        .iter()
        .map(|&channel| samples.channel_signals[channel].len())
        .min()
        .unwrap_or(0);
    let mut input = OnsetClusteringInput {
        sensor_signals: BTreeMap::new(),
        sensor_positions_m: BTreeMap::new(),
        sensor_node_ids: BTreeMap::new(),
        sample_rate_hz: samples.sample_rate_hz,
        sound_speed_mps: context.sound_speed_mps,
        interpolation_factor: context.interpolation_factor,
        far_field_default_range_m: context.far_field_default_range_m,
        consumed_onset_samples_by_node: samples.consumed_onset_samples_by_node.clone(),
        // Attribution evidence needs Python's audible threshold, which the
        // sidecar does not receive yet.
        attribution_audible_snr_db: None,
    };
    for &channel in &used_channels {
        let sensor = &layout.sensors[channel];
        input.sensor_signals.insert(
            sensor.sensor_id.clone(),
            samples.channel_signals[channel][..length]
                .iter()
                .map(|sample| f64::from(*sample))
                .collect(),
        );
        input
            .sensor_positions_m
            .insert(sensor.sensor_id.clone(), sensor.position_m);
        input
            .sensor_node_ids
            .insert(sensor.sensor_id.clone(), sensor.node_id.clone());
    }
    (input, used_channels)
}

/// Loudest channel RMS of each node over the window, in dBFS.
fn received_level_dbfs_by_node(
    layout: &SolveSensorLayout,
    samples: &OnsetClusterWindowSamples,
    used_channels: &[usize],
) -> BTreeMap<String, f32> {
    let mut levels: BTreeMap<String, f32> = BTreeMap::new();
    for &channel in used_channels {
        let signal = &samples.channel_signals[channel];
        let rms = (signal.iter().map(|sample| sample * sample).sum::<f32>()
            / signal.len() as f32)
            .sqrt();
        let level_dbfs = DECIBELS_PER_AMPLITUDE_DECADE * rms.max(MINIMUM_RMS_FOR_DBFS).log10();
        let node_id = &layout.sensors[channel].node_id;
        let entry = levels.entry(node_id.clone()).or_insert(level_dbfs);
        *entry = entry.max(level_dbfs);
    }
    levels
}

fn analysis_span(
    samples: &OnsetClusterWindowSamples,
    sample_count: usize,
) -> OnsetClusterAnalysisSpan {
    let duration_ns = (sample_count as f64 * NANOSECONDS_PER_SECOND_F64
        / f64::from(samples.sample_rate_hz))
    .round() as i128;
    OnsetClusterAnalysisSpan {
        analysis_window_id: OnsetClusterAnalysisSpan::new_analysis_window_id(),
        start_ns: samples.window_start_ns,
        end_ns: samples.window_start_ns + duration_ns,
        sample_rate_hz: samples.sample_rate_hz,
    }
}

fn report_consumed_onsets(samples: &OnsetClusterWindowSamples, result: &OnsetClusteringResult) {
    if let Some(sink) = samples.consumed_onset_sink.as_ref() {
        sink(ConsumedOnsetReport {
            window_start_ns: samples.window_start_ns,
            sample_rate_hz: samples.sample_rate_hz,
            consumed_onset_samples_by_node: result.consumed_onset_samples_by_node.clone(),
        });
    }
}

/// Cluster the window and build one manifest per reported cluster.
pub(crate) fn localize_onset_cluster_window(
    context: &OnsetClusterSolveContext<'_>,
    publish: &OnsetClusterPublishContext<'_>,
    samples: &OnsetClusterWindowSamples,
) -> OnsetClusterComputeOutput {
    let (input, used_channels) = onset_clustering_input(context, samples);
    let sample_count = input.sensor_signals.values().next().map_or(0, Vec::len);
    if sample_count == 0 {
        debug!("onset cluster window has no covered sensor; nothing to localize");
        return OnsetClusterComputeOutput::empty();
    }
    let result = localize_onset_clusters(&input, context.clustering);
    report_consumed_onsets(samples, &result);
    let span = analysis_span(samples, sample_count);
    let received_levels = received_level_dbfs_by_node(context.layout, samples, &used_channels);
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

/// `Some` exactly when the payload is an onset analysis window. A window
/// without samples (1A not integrated) localizes nothing.
pub(crate) fn compute_onset_cluster_window(
    payload: &ComputePayload,
) -> Option<OnsetClusterComputeOutput> {
    let window = payload.onset_cluster_window.as_ref()?;
    let Some(samples) = analysis_window_samples(window) else {
        warn!(
            stream_key = %payload.stream_key,
            "onset cluster window carries no samples; nothing localized"
        );
        return Some(OnsetClusterComputeOutput::empty());
    };
    let context = OnsetClusterSolveContext {
        layout: &payload.sensor_layout,
        sound_speed_mps: f64::from(payload.effective_sound_speed_mps),
        interpolation_factor: payload.config.gcc_phat_interp_factor,
        far_field_default_range_m: f64::from(payload.config.localization_far_field_default_range_m),
        clustering: &payload.config.onset_clustering.clustering,
    };
    let publish = OnsetClusterPublishContext {
        source_manifest: &payload.manifest,
        now_ns: payload.now_ns,
        excluded_pairs: payload.pair_admission.excluded_pairs(),
        node_clock_assessments: &payload.node_clock_assessments,
        detector_family: payload.detector_family,
        // Promoting band-distinct tentatives follows Python's attribution
        // flags, which the sidecar does not receive yet: accepted only.
        report_policy: OnsetClusterReportPolicy::default(),
    };
    Some(localize_onset_cluster_window(&context, &publish, samples))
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
    if source_manifest_was_persisted(&payload.manifest) {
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
