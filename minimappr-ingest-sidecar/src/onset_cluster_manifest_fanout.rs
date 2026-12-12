//! Onset-cluster manifest fan-out (plan package 1B).
//!
//! From one analysis window's `OnsetClusteringResult`, build one
//! `localization_result` manifest per reported cluster, each with its own
//! `solve_id`, `attempt_kind = onset_cluster`, the triggering family in
//! `solve_provenance.detector_family`, and `solve_provenance.onset_cluster`
//! (shared `analysis_window_id`, `cluster_index`, `sibling_cluster_count`,
//! status, onset time, member count, band, window span, loudest node).
//!
//! Mirrors the Python reference `OnsetSrpLocalizationStage.localize_candidate`
//! (`minimappr/core/onset_srp_localization_stage.py`): which clusters become
//! products (accepted, then band-distinct persistence-held tentatives when
//! promotion is on) and each product's event time (the earliest led onset).
//! Parity fixture: `tests/fixtures/onset_cluster_fanout_cases.json`.
//!
//! The cluster's own refined position is the solve: `pair_tdoas` stays empty
//! so no Python re-solve replaces it (Python direct publishes it as is).

use std::collections::BTreeMap;

use minimappr_core::detector_families::DetectorFamily;
use minimappr_core::localization_sensor_entry::{
    ExcludedSensorPair, OnsetClusterProvenance, OnsetClusterStatus, SolveAttemptKind,
};
use minimappr_core::onset_clustering::attribution_decision::is_band_distinct_persistence_hold;
use minimappr_core::onset_clustering::echo_checks::SAME_BAND_MIN_OVERLAP_FRACTION;
use minimappr_core::onset_clustering::{ClusterStatus, LocalizedOnsetCluster, OnsetClusteringResult};
use uuid::Uuid;

use crate::{
    dsp_worker::{new_solve_id, NodeClockAssessments, SolveSensorLayout},
    localization_solve_provenance::{build_solve_provenance, SolveProvenanceInputs},
    manifests::{DspManifest, LocalizationManifestPayload},
};

/// `attempted_algorithm` / `resolved_algorithm` of a cluster fix (Python
/// `LOCALIZATION_METHOD_NAME`).
pub(crate) const ONSET_CLUSTER_LOCALIZATION_METHOD: &str = "onset_srp";
const NANOSECONDS_PER_SECOND_F64: f64 = 1.0e9;

/// Which non-accepted clusters still become products.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct OnsetClusterReportPolicy {
    /// Python: `onset_attribution_enabled and
    /// onset_attribution_promote_band_distinct_tentative`.
    pub(crate) promote_band_distinct_tentative: bool,
}

/// The analysis window every sibling cluster shares.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct OnsetClusterAnalysisSpan {
    pub(crate) analysis_window_id: String,
    /// Packet-derived time of the window's sample 0.
    pub(crate) start_ns: i128,
    pub(crate) end_ns: i128,
    pub(crate) sample_rate_hz: u32,
}

impl OnsetClusterAnalysisSpan {
    pub(crate) fn new_analysis_window_id() -> String {
        format!("onset-window-{}", Uuid::new_v4())
    }

    /// Length of the widest window centred on `onset_ns` that stays inside
    /// the analysed span. A cluster's provenance window is centred on its own
    /// onset (the event time a classifier render binds to), so consumers that
    /// rebuild it as `centre ± seconds / 2` must land on analysed audio, not
    /// half a span early as the whole span's length would put them.
    pub(crate) fn onset_centred_window_seconds(&self, onset_ns: i128) -> f64 {
        let half_window_ns = (onset_ns - self.start_ns)
            .min(self.end_ns - onset_ns)
            .max(0);
        (2 * half_window_ns) as f64 / NANOSECONDS_PER_SECOND_F64
    }
}

/// Window indices of the reported clusters, in report order: accepted
/// clusters in window order, then promoted tentatives in window order
/// (Python `accepted += _band_distinct_tentative_clusters(...)`).
pub(crate) fn reported_cluster_indices(
    result: &OnsetClusteringResult,
    policy: OnsetClusterReportPolicy,
) -> Vec<usize> {
    let accepted: Vec<usize> = result
        .clusters
        .iter()
        .enumerate()
        .filter(|(_, cluster)| cluster.status == ClusterStatus::Accepted)
        .map(|(index, _)| index)
        .collect();
    if !policy.promote_band_distinct_tentative {
        return accepted;
    }
    let accepted_bands_hz: Vec<(f64, f64)> = accepted
        .iter()
        .map(|&index| {
            let cluster = &result.clusters[index];
            (cluster.band_min_hz, cluster.band_max_hz)
        })
        .collect();
    let promoted = result.clusters.iter().enumerate().filter(|(_, cluster)| {
        cluster.status == ClusterStatus::Tentative
            && is_band_distinct_persistence_hold(
                &cluster.status_reasons,
                (cluster.band_min_hz, cluster.band_max_hz),
                &accepted_bands_hz,
                SAME_BAND_MIN_OVERLAP_FRACTION,
            )
    });
    accepted
        .into_iter()
        .chain(promoted.map(|(index, _)| index))
        .collect()
}

/// Packet time of a cluster's earliest led onset. Same arithmetic as the
/// Python `span_start_ns + int(min(onset_samples) * 1e9 / sample_rate_hz)`
/// (exact-integer product, one rounded division, truncation). A cluster
/// always leads at least one onset; without one the window start is used.
pub(crate) fn cluster_onset_time_ns(
    window_start_ns: i128,
    onset_samples: &[usize],
    sample_rate_hz: u32,
) -> i128 {
    let earliest_sample = onset_samples.iter().copied().min().unwrap_or(0);
    let offset_ns =
        (earliest_sample as f64 * NANOSECONDS_PER_SECOND_F64 / f64::from(sample_rate_hz)).trunc();
    window_start_ns + offset_ns as i128
}

fn provenance_status(status: ClusterStatus) -> OnsetClusterStatus {
    match status {
        ClusterStatus::Accepted => OnsetClusterStatus::Accepted,
        ClusterStatus::Tentative => OnsetClusterStatus::Tentative,
        ClusterStatus::Echo => OnsetClusterStatus::Echo,
    }
}

fn saturating_i64(value: i128) -> i64 {
    i64::try_from(value).unwrap_or(if value < 0 { i64::MIN } else { i64::MAX })
}

/// One reported cluster with its `onset_cluster` provenance.
pub(crate) struct ReportedOnsetCluster<'result> {
    pub(crate) window_cluster_index: usize,
    pub(crate) cluster: &'result LocalizedOnsetCluster,
    pub(crate) onset_time_ns: i128,
    pub(crate) provenance: OnsetClusterProvenance,
}

pub(crate) fn reported_onset_clusters<'result>(
    result: &'result OnsetClusteringResult,
    span: &OnsetClusterAnalysisSpan,
    policy: OnsetClusterReportPolicy,
) -> Vec<ReportedOnsetCluster<'result>> {
    let indices = reported_cluster_indices(result, policy);
    let sibling_cluster_count = indices.len();
    indices
        .into_iter()
        .enumerate()
        .map(|(cluster_index, window_cluster_index)| {
            let cluster = &result.clusters[window_cluster_index];
            let onset_time_ns =
                cluster_onset_time_ns(span.start_ns, &cluster.onset_samples, span.sample_rate_hz);
            let provenance = OnsetClusterProvenance {
                cluster_id: format!("{}#{cluster_index}", span.analysis_window_id),
                analysis_window_id: span.analysis_window_id.clone(),
                cluster_index,
                sibling_cluster_count,
                status: provenance_status(cluster.status),
                onset_time_ns: saturating_i64(onset_time_ns),
                member_count: cluster.frame_count,
                independent_onset_count: cluster.independent_onset_count,
                band_min_hz: cluster.band_min_hz,
                band_max_hz: cluster.band_max_hz,
                analysis_window_start_ns: saturating_i64(span.start_ns),
                analysis_window_end_ns: saturating_i64(span.end_ns),
                loudest_node_id: (!cluster.loudest_node_id.is_empty())
                    .then(|| cluster.loudest_node_id.clone()),
            };
            ReportedOnsetCluster {
                window_cluster_index,
                cluster,
                onset_time_ns,
                provenance,
            }
        })
        .collect()
}

/// What every cluster manifest of one window shares.
pub(crate) struct OnsetClusterFanoutInputs<'a> {
    /// The triggering manifest: source handles, node context, cluster id.
    pub(crate) source_manifest: &'a DspManifest,
    pub(crate) now_ns: u128,
    pub(crate) layout: &'a SolveSensorLayout,
    /// Layout channels that fed the clustering.
    pub(crate) active_sensor_indices: &'a [usize],
    pub(crate) excluded_pairs: &'a [ExcludedSensorPair],
    pub(crate) node_clock_assessments: &'a NodeClockAssessments,
    pub(crate) detector_family: DetectorFamily,
    pub(crate) sound_speed_mps: f32,
    /// Max channel RMS (dBFS) of each node over the window.
    pub(crate) received_level_dbfs_by_node: &'a BTreeMap<String, f32>,
    pub(crate) span: &'a OnsetClusterAnalysisSpan,
}

fn finite_f32(value: f64) -> Option<f32> {
    value.is_finite().then_some(value as f32)
}

fn cluster_localization_payload(
    reported: ReportedOnsetCluster<'_>,
    inputs: &OnsetClusterFanoutInputs<'_>,
) -> LocalizationManifestPayload {
    let cluster = reported.cluster;
    let solve_id = new_solve_id();
    let mut solve_provenance = build_solve_provenance(
        inputs.layout,
        SolveProvenanceInputs {
            solve_id: &solve_id,
            attempt_kind: SolveAttemptKind::OnsetCluster,
            detector_family: inputs.detector_family,
            active_sensor_indices: inputs.active_sensor_indices,
            excluded_pairs: inputs.excluded_pairs,
            // The cluster's own event time, as Python stamps the cluster's
            // candidate (`event_time_ns = onset_ns`); the shared analysis
            // span is in `onset_cluster.analysis_window_*_ns`.
            window_center_time_ns: reported.onset_time_ns,
            window_seconds: inputs.span.onset_centred_window_seconds(reported.onset_time_ns),
            node_clock_assessments: inputs.node_clock_assessments,
        },
    );
    solve_provenance.onset_cluster = Some(reported.provenance);
    LocalizationManifestPayload {
        attempted_algorithm: ONSET_CLUSTER_LOCALIZATION_METHOD.to_string(),
        resolved_algorithm: ONSET_CLUSTER_LOCALIZATION_METHOD.to_string(),
        steering_direction: None,
        position_m: Some(cluster.position_m.map(|axis| axis as f32)),
        position_covariance_m2: cluster
            .covariance_m2
            .map(|matrix| matrix.map(|row| row.map(|value| value as f32))),
        range_observability: cluster.range_observability.and_then(finite_f32),
        range_projection_mode: cluster.range_projection_mode.clone(),
        confidence: cluster.confidence.clamp(0.0, 1.0) as f32,
        residual_rms_seconds: cluster.residual_rms_seconds.and_then(finite_f32),
        sound_speed_mps: inputs.sound_speed_mps,
        effective_band_hz: Some([cluster.band_min_hz as f32, cluster.band_max_hz as f32]),
        dominant_frequency_hz: None,
        received_level_dbfs: inputs
            .received_level_dbfs_by_node
            .get(&cluster.loudest_node_id)
            .copied(),
        half_space_applied: false,
        pair_tdoas: Vec::new(),
        solve_provenance: Some(solve_provenance),
        // Onset-cluster windows do not apply the joint-coverage rule yet.
        pairs_coverage_excluded: None,
        pairs_coverage_downweighted: None,
        range_lower_bound_m: cluster.range_lower_bound_m.and_then(finite_f32),
        height_constraint: None,
    }
}

fn cluster_localization_result_manifest(
    inputs: &OnsetClusterFanoutInputs<'_>,
    localization: LocalizationManifestPayload,
) -> DspManifest {
    let source = inputs.source_manifest;
    DspManifest {
        manifest_id: format!("manifest-{}", Uuid::new_v4()),
        manifest_type: "localization_result".to_string(),
        created_ns: inputs.now_ns,
        source_handles: source.source_handles.clone(),
        derived_handle: None,
        localization: Some(localization),
        classifier_render: None,
        birdnet: None,
        coverage_stats: None,
        promotion_ready: false,
        env_samples: None,
        node_context: source.node_context.clone(),
        cluster_id: source.cluster_id.clone(),
        cluster_sensor_positions: source.cluster_sensor_positions.clone(),
        raw_payload: None,
        raw_render_bytes: None,
        raw_audio_frame: None,
        raw_audio_bytes: None,
    }
}

/// One `localization_result` manifest per reported cluster, in report order.
pub(crate) fn fan_out_onset_cluster_manifests(
    result: &OnsetClusteringResult,
    inputs: &OnsetClusterFanoutInputs<'_>,
    policy: OnsetClusterReportPolicy,
) -> Vec<DspManifest> {
    reported_onset_clusters(result, inputs.span, policy)
        .into_iter()
        .map(|reported| {
            let localization = cluster_localization_payload(reported, inputs);
            cluster_localization_result_manifest(inputs, localization)
        })
        .collect()
}

#[cfg(test)]
#[path = "onset_cluster_manifest_fanout_tests.rs"]
mod onset_cluster_manifest_fanout_tests;
