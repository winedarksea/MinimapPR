//! Tests for `onset_cluster_manifest_fanout`. The parity test reads
//! `tests/fixtures/onset_cluster_fanout_cases.json`, built from the Python
//! `OnsetSrpLocalizationStage` by `tests/onset_cluster_fanout_cases.py`.

use std::collections::BTreeMap;

use minimappr_core::localization_sensor_entry::{
    CoordinateFrameKind, NodeTimeQuality, SensorPositionSource, SolveBufferScope,
    SolveCoordinateFrame, SolveSensorEntry,
};
use serde::Deserialize;

use super::*;
use crate::dsp_worker::{sensor_id_for_node_channel, SolveSensorLayoutParts};

const FIXTURE_SAMPLE_RATE_HZ: u32 = 12_000;

#[derive(Deserialize)]
struct FixtureCluster {
    status: String,
    status_reasons: Vec<String>,
    onset_samples: Vec<usize>,
    band_min_hz: f64,
    band_max_hz: f64,
    frame_count: usize,
    independent_onset_count: usize,
    loudest_node_id: String,
    position_m: [f64; 3],
}

#[derive(Deserialize, Debug, PartialEq)]
struct FixtureReport {
    window_cluster_index: usize,
    cluster_index: usize,
    sibling_cluster_count: usize,
    status: String,
    onset_time_ns: i64,
    member_count: usize,
    independent_onset_count: usize,
    band_min_hz: f64,
    band_max_hz: f64,
    loudest_node_id: String,
    position_m: [f64; 3],
}

#[derive(Deserialize)]
struct FixtureCase {
    name: String,
    span_start_ns: i64,
    sample_rate_hz: u32,
    clusters: Vec<FixtureCluster>,
    expected_accepted_only: Vec<FixtureReport>,
    expected_with_promotion: Vec<FixtureReport>,
}

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<FixtureCase>,
}

fn load_fixture() -> Fixture {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/fixtures/onset_cluster_fanout_cases.json");
    serde_json::from_str(&std::fs::read_to_string(&path).expect("fan-out fixture")).unwrap()
}

fn cluster_status(name: &str) -> ClusterStatus {
    match name {
        "accepted" => ClusterStatus::Accepted,
        "tentative" => ClusterStatus::Tentative,
        "echo" => ClusterStatus::Echo,
        other => panic!("unknown status {other}"),
    }
}

fn localized_cluster(fixture: &FixtureCluster) -> LocalizedOnsetCluster {
    LocalizedOnsetCluster {
        position_m: fixture.position_m,
        covariance_m2: Some([[0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 1.0]]),
        confidence: 0.8,
        gdop: 1.5,
        range_projection_mode: Some("range_refined".to_string()),
        range_observability: Some(0.9),
        residual_rms_seconds: Some(2.0e-5),
        reference_sensor: format!("{}:ch0", fixture.loudest_node_id),
        tdoa_s: BTreeMap::new(),
        status: cluster_status(&fixture.status),
        status_reasons: fixture.status_reasons.clone(),
        onset_samples: fixture.onset_samples.clone(),
        template_node_ids: vec![fixture.loudest_node_id.clone(); fixture.onset_samples.len()],
        band_min_hz: fixture.band_min_hz,
        band_max_hz: fixture.band_max_hz,
        weight: 1.0,
        frame_count: fixture.frame_count,
        independent_onset_count: fixture.independent_onset_count,
        refined_by_least_squares: true,
        used_envelope_fraction: 0.0,
        contributing_node_ids: vec![fixture.loudest_node_id.clone()],
        loudest_node_id: fixture.loudest_node_id.clone(),
        height_resolution: None,
        range_interval_m: None,
        range_lower_bound_m: None,
        attribution_evidence: None,
    }
}

fn clustering_result(clusters: Vec<LocalizedOnsetCluster>) -> OnsetClusteringResult {
    OnsetClusteringResult {
        clusters,
        onset_count: 0,
        frame_count: 0,
        consumed_onset_samples_by_node: BTreeMap::new(),
    }
}

fn status_name(status: OnsetClusterStatus) -> &'static str {
    match status {
        OnsetClusterStatus::Accepted => "accepted",
        OnsetClusterStatus::Tentative => "tentative",
        OnsetClusterStatus::Echo => "echo",
    }
}

fn reports_as_fixture(reported: &[ReportedOnsetCluster<'_>]) -> Vec<FixtureReport> {
    reported
        .iter()
        .map(|report| FixtureReport {
            window_cluster_index: report.window_cluster_index,
            cluster_index: report.provenance.cluster_index,
            sibling_cluster_count: report.provenance.sibling_cluster_count,
            status: status_name(report.provenance.status).to_string(),
            onset_time_ns: report.provenance.onset_time_ns,
            member_count: report.provenance.member_count,
            independent_onset_count: report.provenance.independent_onset_count,
            band_min_hz: report.provenance.band_min_hz,
            band_max_hz: report.provenance.band_max_hz,
            loudest_node_id: report.provenance.loudest_node_id.clone().unwrap_or_default(),
            position_m: report.cluster.position_m,
        })
        .collect()
}

#[test]
fn fan_out_matches_the_python_stage_fixture() {
    let fixture = load_fixture();
    assert!(fixture.cases.len() >= 8, "goldens plus synthetic cases");
    for case in &fixture.cases {
        let result = clustering_result(case.clusters.iter().map(localized_cluster).collect());
        let span = OnsetClusterAnalysisSpan {
            analysis_window_id: "onset-window-fixture".to_string(),
            start_ns: i128::from(case.span_start_ns),
            end_ns: i128::from(case.span_start_ns) + 1_500_000_000,
            sample_rate_hz: case.sample_rate_hz,
        };
        for (policy, expected) in [
            (OnsetClusterReportPolicy::default(), &case.expected_accepted_only),
            (
                OnsetClusterReportPolicy {
                    promote_band_distinct_tentative: true,
                },
                &case.expected_with_promotion,
            ),
        ] {
            let reported = reported_onset_clusters(&result, &span, policy);
            assert_eq!(
                &reports_as_fixture(&reported),
                expected,
                "case {} with {policy:?}",
                case.name
            );
        }
    }
}

#[test]
fn onset_time_truncates_like_python() {
    // 3 samples at 48 kHz = 62 500 ns exactly; 7 samples = 145 833.33 ns -> 145 833.
    assert_eq!(cluster_onset_time_ns(1_000, &[7, 3, 9], 48_000), 1_000 + 62_500);
    assert_eq!(cluster_onset_time_ns(0, &[7], 48_000), 145_833);
    assert_eq!(cluster_onset_time_ns(5, &[], 48_000), 5);
}

fn tetra_layout() -> SolveSensorLayout {
    let sensors = ["node-a", "node-b"]
        .iter()
        .enumerate()
        .flat_map(|(node_index, node_id)| {
            (0..4).map(move |channel| SolveSensorEntry {
                sensor_id: sensor_id_for_node_channel(node_id, channel),
                node_id: node_id.to_string(),
                node_channel_index: channel,
                position_m: [node_index as f64 * 20.0 + channel as f64 * 0.05, 0.0, 0.0],
                sample_rate_hz: FIXTURE_SAMPLE_RATE_HZ,
                position_source: SensorPositionSource::ReportedGps,
                position_std_m: None,
                clock_source: NodeTimeQuality::Unknown,
                clock_domain: "utc".to_string(),
                clock_offset_std_s: None,
            })
        })
        .collect();
    SolveSensorLayout::from_parts(SolveSensorLayoutParts {
        sensors,
        layout_revision: 3,
        geometry_push_revision: None,
        coordinate_frame: SolveCoordinateFrame {
            frame_id: None,
            kind: CoordinateFrameKind::SidecarAutomaticEnu,
            origin: None,
            projection: None,
        },
        buffer_scope: SolveBufferScope::AutomaticSiteCluster,
        cluster_id: Some("auto-gps".to_string()),
        reporting_node_id: "node-a".to_string(),
        node_local_routing_reason: None,
        solve_sample_rate_hz: FIXTURE_SAMPLE_RATE_HZ,
        half_space_by_node: BTreeMap::new(),
        geometry_unusable_node_id: None,
        max_solve_sensors: 16,
    })
}

fn source_manifest() -> DspManifest {
    serde_json::from_value(serde_json::json!({
        "manifest_id": "manifest-source",
        "manifest_type": "raw_audio_append",
        "created_ns": 1,
        "source_handles": [],
        "derived_handle": null,
        "birdnet": null,
        "coverage_stats": null,
        "promotion_ready": false,
        "node_context": {"node_id": "node-a"},
        "cluster_id": "auto-gps"
    }))
    .unwrap()
}

#[test]
fn onset_centred_window_stays_inside_the_span() {
    let span = OnsetClusterAnalysisSpan {
        analysis_window_id: "onset-window-test".to_string(),
        start_ns: 1_000_000_000,
        end_ns: 2_500_000_000,
        sample_rate_hz: 48_000,
    };
    // 0.3 s after the start: limited by the start edge.
    assert!((span.onset_centred_window_seconds(1_300_000_000) - 0.6).abs() < 1e-12);
    // 0.2 s before the end: limited by the end edge.
    assert!((span.onset_centred_window_seconds(2_300_000_000) - 0.4).abs() < 1e-12);
    // An onset on (or outside) an edge has no centred window inside the span.
    assert_eq!(span.onset_centred_window_seconds(1_000_000_000), 0.0);
    assert_eq!(span.onset_centred_window_seconds(900_000_000), 0.0);
}

#[test]
fn every_reported_cluster_gets_its_own_solve_and_onset_provenance() {
    let fixture = load_fixture();
    let case = fixture
        .cases
        .iter()
        .find(|case| case.name == "promotion_mix")
        .unwrap();
    let mut clusters: Vec<LocalizedOnsetCluster> = case.clusters.iter().map(localized_cluster).collect();
    // One cluster carries an open-far-edge range interval; its near edge rides the wire.
    for cluster in clusters.iter_mut() {
        cluster.range_lower_bound_m = None;
    }
    clusters[0].range_lower_bound_m = Some(1234.5);
    let result = clustering_result(clusters);
    let layout = tetra_layout();
    let span = OnsetClusterAnalysisSpan {
        analysis_window_id: "onset-window-test".to_string(),
        start_ns: i128::from(case.span_start_ns),
        end_ns: i128::from(case.span_start_ns) + 3_000_000_000,
        sample_rate_hz: case.sample_rate_hz,
    };
    let source = source_manifest();
    let received_levels = BTreeMap::from([("node-b".to_string(), -31.5_f32)]);
    let active_sensor_indices: Vec<usize> = (0..8).collect();
    let manifests = fan_out_onset_cluster_manifests(
        &result,
        &OnsetClusterFanoutInputs {
            source_manifest: &source,
            now_ns: 42,
            layout: &layout,
            active_sensor_indices: &active_sensor_indices,
            excluded_pairs: &[],
            node_clock_assessments: &NodeClockAssessments::new(),
            detector_family: DetectorFamily::Impulse,
            sound_speed_mps: 343.2,
            received_level_dbfs_by_node: &received_levels,
            span: &span,
        },
        OnsetClusterReportPolicy {
            promote_band_distinct_tentative: true,
        },
    );
    assert_eq!(manifests.len(), 3);
    let mut solve_ids = std::collections::BTreeSet::new();
    for (index, manifest) in manifests.iter().enumerate() {
        assert_eq!(manifest.manifest_type, "localization_result");
        assert_eq!(manifest.node_context, source.node_context);
        assert!(manifest.derived_handle.is_none());
        let localization = manifest.localization.as_ref().unwrap();
        assert_eq!(localization.resolved_algorithm, ONSET_CLUSTER_LOCALIZATION_METHOD);
        assert!(localization.pair_tdoas.is_empty(), "the cluster fix is the solve");
        let provenance = localization.solve_provenance.as_ref().unwrap();
        assert!(solve_ids.insert(provenance.solve_id.clone()), "distinct solve ids");
        assert_eq!(provenance.attempt_kind, SolveAttemptKind::OnsetCluster);
        assert_eq!(provenance.detector_family, DetectorFamily::Impulse);
        // Centre ± seconds/2 is the widest onset-centred window inside the span.
        let onset_ns = i128::from(provenance.window_center_time_ns);
        let half_window_ns = (provenance.window_seconds * 1.0e9 / 2.0).round() as i128;
        assert!(provenance.window_seconds > 0.0 && provenance.window_seconds < 3.0);
        assert!(onset_ns - half_window_ns >= span.start_ns);
        assert!(onset_ns + half_window_ns <= span.end_ns);
        assert!(
            onset_ns - half_window_ns == span.start_ns || onset_ns + half_window_ns == span.end_ns,
            "touches the nearer span edge"
        );
        let onset_cluster = provenance.onset_cluster.as_ref().unwrap();
        assert_eq!(onset_cluster.cluster_index, index);
        assert_eq!(onset_cluster.sibling_cluster_count, 3);
        assert_eq!(onset_cluster.analysis_window_id, "onset-window-test");
        assert_eq!(onset_cluster.cluster_id, format!("onset-window-test#{index}"));
        assert_eq!(provenance.window_center_time_ns, onset_cluster.onset_time_ns);
        assert_eq!(
            localization.position_m.unwrap(),
            case.expected_with_promotion[index].position_m.map(|axis| axis as f32)
        );
        let wire = serde_json::to_value(manifest).unwrap();
        assert_eq!(
            wire["localization"]["solve_provenance"]["attempt_kind"],
            "onset_cluster"
        );
    }
    let lower_bounds: Vec<Option<f32>> = manifests
        .iter()
        .map(|manifest| manifest.localization.as_ref().unwrap().range_lower_bound_m)
        .collect();
    assert_eq!(lower_bounds.iter().filter(|bound| **bound == Some(1234.5)).count(), 1);
    assert_eq!(lower_bounds.iter().filter(|bound| bound.is_none()).count(), 2);
    for manifest in &manifests {
        let wire = serde_json::to_value(manifest).unwrap();
        let bound = manifest.localization.as_ref().unwrap().range_lower_bound_m;
        assert_eq!(wire["localization"].get("range_lower_bound_m").is_some(), bound.is_some());
    }
    let first = manifests[0].localization.as_ref().unwrap();
    assert_eq!(first.received_level_dbfs, Some(-31.5), "loudest node-b's level");
    assert_eq!(first.effective_band_hz, Some([2_000.0, 3_000.0]));
    let promoted = manifests[2].localization.as_ref().unwrap();
    assert_eq!(
        promoted
            .solve_provenance
            .as_ref()
            .unwrap()
            .onset_cluster
            .as_ref()
            .unwrap()
            .status,
        OnsetClusterStatus::Tentative
    );
}
