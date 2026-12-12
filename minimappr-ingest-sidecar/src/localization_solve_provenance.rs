//! `localization.solve_provenance` and the localization manifests that carry
//! it (`docs/localization_solve_contract.md`).
//!
//! Provenance is built from the layout snapshot the solve ran on (taken at
//! ingest, so a parked solve reports the geometry it triggered with), never
//! from the registry's current state. A classifier render and the
//! `localization_result` of the same payload carry one `solve_id`; a render
//! that covers an earlier event-triggered solve repeats that solve's id (see
//! `dsp_covered_event_solve`).

use minimappr_core::localization_sensor_entry::{
    ExcludedSensor, ExcludedSensorPair, NodeTimingEvidence, SolveExclusionReason, SolveProvenance,
    SolveSensorEntry, SOLVE_PROVENANCE_SCHEMA_VERSION,
};
use uuid::Uuid;

use crate::{
    dsp_worker::{ComputePayload, NodeClockAssessments, PairTdoa, SolveSensorLayout},
    manifests::{DspManifest, LocalizationManifestPayload, PairTdoaDiagnostic},
    srp_phat::{HalfSpace, SrpPhatLocalization},
};

/// A steering vector shorter than this carries no direction.
const MINIMUM_STEERING_DIRECTION_MAGNITUDE: f32 = 1.0e-6;
const NANOSECONDS_PER_SECOND_F64: f64 = 1.0e9;

/// What one solve ran on, beyond its layout snapshot.
pub(crate) struct SolveProvenanceInputs<'a> {
    pub(crate) solve_id: &'a str,
    pub(crate) attempt_kind: minimappr_core::localization_sensor_entry::SolveAttemptKind,
    /// The family whose trigger opened the solve (`ComputePayload::detector_family`).
    pub(crate) detector_family: minimappr_core::detector_families::DetectorFamily,
    pub(crate) active_sensor_indices: &'a [usize],
    /// The solve's pair admission exclusions (`SolvePairAdmission`).
    pub(crate) excluded_pairs: &'a [ExcludedSensorPair],
    pub(crate) window_center_time_ns: i128,
    pub(crate) window_seconds: f64,
    /// The trigger-time clock snapshot the payload carries.
    pub(crate) node_clock_assessments: &'a NodeClockAssessments,
}

/// Layout sensors with their node's clock evidence; a node absent from the
/// snapshot keeps the layout's unknown/null clock fields.
fn sensors_with_clock_evidence(
    layout: &SolveSensorLayout,
    node_clock_assessments: &NodeClockAssessments,
) -> Vec<SolveSensorEntry> {
    let mut sensors = layout.sensors.clone();
    for sensor in &mut sensors {
        if let Some(assessment) = node_clock_assessments.get(&sensor.node_id) {
            sensor.clock_source = assessment.time_quality;
            sensor.clock_offset_std_s = Some(assessment.timing_uncertainty_seconds);
        }
    }
    sensors
}

/// One `node_timing` row per layout node, in sensor order.
fn node_timing_evidence(
    layout: &SolveSensorLayout,
    node_clock_assessments: &NodeClockAssessments,
) -> Vec<NodeTimingEvidence> {
    let mut node_timing: Vec<NodeTimingEvidence> = Vec::new();
    for sensor in &layout.sensors {
        if node_timing.iter().any(|row| row.node_id == sensor.node_id) {
            continue;
        }
        let Some(assessment) = node_clock_assessments.get(&sensor.node_id) else {
            continue;
        };
        node_timing.push(NodeTimingEvidence {
            node_id: assessment.node_id.clone(),
            time_quality: assessment.time_quality,
            clock_offset_std_s: Some(assessment.timing_uncertainty_seconds),
            timeline_residual_ns: assessment
                .timeline_residual_seconds
                .map(|residual| (residual * NANOSECONDS_PER_SECOND_F64).round() as i64),
            last_timestamp_step_ns: assessment.last_timestamp_step_ns,
            timestamp_step_count: u64::from(assessment.timestamp_step_count),
            timeline_step_reanchor_count: u64::from(assessment.timeline_step_reanchor_count),
            timeline_drift_slew_count: u64::from(assessment.timeline_drift_slew_count),
        });
    }
    node_timing
}

/// Every sensor of the layout is either active or excluded with a reason:
/// the layout's own exclusions (geometry, rate, cap) first, and any other
/// inactive sensor because its window coverage fell under the minimum.
pub(crate) fn build_solve_provenance(
    layout: &SolveSensorLayout,
    inputs: SolveProvenanceInputs<'_>,
) -> SolveProvenance {
    let mut excluded_sensors = layout.excluded_sensors.clone();
    for (sensor_index, sensor) in layout.sensors.iter().enumerate() {
        let accounted_for = inputs.active_sensor_indices.contains(&sensor_index)
            || excluded_sensors
                .iter()
                .any(|excluded| excluded.sensor_index == sensor_index);
        if !accounted_for {
            excluded_sensors.push(ExcludedSensor {
                sensor_index,
                sensor_id: sensor.sensor_id.clone(),
                reason: SolveExclusionReason::CoverageBelowThreshold,
            });
        }
    }
    excluded_sensors.sort_by_key(|excluded| excluded.sensor_index);
    SolveProvenance {
        schema_version: SOLVE_PROVENANCE_SCHEMA_VERSION,
        solve_id: inputs.solve_id.to_string(),
        attempt_kind: inputs.attempt_kind,
        buffer_scope: layout.buffer_scope,
        cluster_id: layout.cluster_id.clone(),
        reporting_node_id: layout.reporting_node_id.clone(),
        node_local_routing_reason: layout.node_local_routing_reason,
        coordinate_frame: layout.coordinate_frame.clone(),
        layout_revision: layout.layout_revision,
        geometry_push_revision: layout.geometry_push_revision,
        sensors: sensors_with_clock_evidence(layout, inputs.node_clock_assessments),
        active_sensor_indices: inputs.active_sensor_indices.to_vec(),
        excluded_sensors,
        excluded_pairs: inputs.excluded_pairs.to_vec(),
        node_timing: node_timing_evidence(layout, inputs.node_clock_assessments),
        window_center_time_ns: i64::try_from(inputs.window_center_time_ns).unwrap_or(i64::MAX),
        window_seconds: inputs.window_seconds,
        solve_sample_rate_hz: layout.solve_sample_rate_hz,
        detector_family: inputs.detector_family,
        // Set per cluster by the onset-cluster fan-out (plan 1B).
        onset_cluster: None,
    }
}

/// The band of the reporting node's own pairs, else of the first pair.
fn reporting_array_band_hz(layout: &SolveSensorLayout, pair_tdoas: &[PairTdoa]) -> Option<[f32; 2]> {
    let on_reporter = |channel: usize| {
        layout
            .sensors
            .get(channel)
            .is_some_and(|sensor| sensor.node_id == layout.reporting_node_id)
    };
    pair_tdoas
        .iter()
        .find(|pair| on_reporter(pair.ch_a) && on_reporter(pair.ch_b))
        .or(pair_tdoas.first())
        .and_then(|pair| pair.band_hz)
}

/// The `localization` payload one compute payload publishes, with its provenance.
pub(crate) fn localization_manifest_payload(
    payload: &ComputePayload,
    localization: &SrpPhatLocalization,
    pair_tdoas: &[PairTdoa],
    received_level_dbfs: Option<f32>,
) -> LocalizationManifestPayload {
    let layout = &payload.sensor_layout;
    let effective_band_hz = reporting_array_band_hz(layout, pair_tdoas);
    let pair_tdoas = pair_tdoas
        .iter()
        .map(|pair| PairTdoaDiagnostic {
            ch_a: pair.ch_a,
            ch_b: pair.ch_b,
            delay_samples: pair.tdoa.delay_samples,
            lag_seconds: pair.tdoa.lag_seconds,
            confidence: pair.tdoa.confidence,
            is_cross_node: Some(layout.is_cross_node_pair(pair.ch_a, pair.ch_b)),
            timing_uncertainty_seconds: Some(
                payload
                    .pair_admission
                    .pair_timing_uncertainty_seconds(pair.ch_a, pair.ch_b) as f32,
            ),
            band_hz: pair.band_hz,
            window_taper_fraction: pair.window_taper_fraction,
        })
        .collect();
    let pair_coverage_counts = payload.pair_admission.pair_coverage_counts();
    let steering_magnitude = localization
        .steering_direction
        .iter()
        .map(|axis| axis * axis)
        .sum::<f32>()
        .sqrt();
    LocalizationManifestPayload {
        attempted_algorithm: localization.attempted_algorithm.clone(),
        resolved_algorithm: localization.resolved_algorithm.clone(),
        steering_direction: (steering_magnitude > MINIMUM_STEERING_DIRECTION_MAGNITUDE)
            .then_some(localization.steering_direction),
        position_m: localization.position_m,
        position_covariance_m2: localization.position_covariance_m2,
        range_observability: localization.range_observability,
        range_projection_mode: localization.range_projection_mode.clone(),
        confidence: localization.confidence,
        residual_rms_seconds: localization
            .residual_rms_seconds
            .is_finite()
            .then_some(localization.residual_rms_seconds),
        sound_speed_mps: localization.sound_speed_mps,
        effective_band_hz,
        dominant_frequency_hz: localization.dominant_frequency_hz,
        received_level_dbfs,
        half_space_applied: layout.solve_half_space(payload.pair_admission.solve_sensor_indices())
            != HalfSpace::None,
        pair_tdoas,
        solve_provenance: Some(build_solve_provenance(
            layout,
            SolveProvenanceInputs {
                solve_id: &payload.solve_id,
                attempt_kind: payload.attempt_kind,
                detector_family: payload.detector_family,
                active_sensor_indices: &payload.active_channels,
                excluded_pairs: payload.pair_admission.excluded_pairs(),
                window_center_time_ns: payload.localization_window_center_time_ns,
                window_seconds: payload.localization_window_seconds,
                node_clock_assessments: &payload.node_clock_assessments,
            },
        )),
        pairs_coverage_excluded: pair_coverage_counts.map(|(excluded, _)| excluded as u32),
        pairs_coverage_downweighted: pair_coverage_counts.map(|(_, downweighted)| downweighted as u32),
        // Only onset-cluster solves judge a range interval.
        range_lower_bound_m: None,
        height_constraint: None,
    }
}

/// The `localization_result` manifest of one payload. `render_derived_handle`
/// lets Python pair it with the classifier render built from the same payload.
pub(crate) fn localization_result_manifest(
    payload: &ComputePayload,
    localization: LocalizationManifestPayload,
    render_derived_handle: Option<crate::journal_reader::JournalPayloadHandle>,
    coverage_stats: Option<serde_json::Value>,
) -> DspManifest {
    DspManifest {
        manifest_id: format!("manifest-{}", Uuid::new_v4()),
        manifest_type: "localization_result".to_string(),
        created_ns: payload.now_ns,
        source_handles: payload.manifest.source_handles.clone(),
        derived_handle: render_derived_handle,
        localization: Some(localization),
        classifier_render: None,
        birdnet: None,
        coverage_stats,
        promotion_ready: false,
        env_samples: None,
        node_context: payload.manifest.node_context.clone(),
        cluster_id: payload.manifest.cluster_id.clone(),
        cluster_sensor_positions: payload.manifest.cluster_sensor_positions.clone(),
        raw_payload: None,
        raw_render_bytes: None,
        raw_audio_frame: None,
        raw_audio_bytes: None,
    }
}

#[cfg(test)]
#[path = "localization_solve_provenance_tests.rs"]
mod localization_solve_provenance_tests;
