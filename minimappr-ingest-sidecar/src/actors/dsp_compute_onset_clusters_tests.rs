//! Tests for `dsp_compute_onset_clusters`: two birds calling in one analysis
//! window on three tetra nodes (analytically delayed linear-FM calls, as in
//! the core's `onset_clustering/scenario_tests.rs`).

use std::collections::BTreeMap;
use std::sync::Arc;

use minimappr_core::localization_sensor_entry::{
    CoordinateFrameKind, NodeTimeQuality, OnsetClusterStatus, SensorPositionSource,
    SolveAttemptKind, SolveBufferScope, SolveCoordinateFrame, SolveSensorEntry,
};
use minimappr_core::onset_clustering::{localize_onset_clusters, ClusterStatus, OnsetClusteringInput};

use super::*;
use crate::dsp_worker::{
    sensor_id_for_node_channel, LocalizationTriggerSource, OnsetAnalysisSpan,
    OnsetClusterBufferLane, SolveSensorLayoutParts,
};

const SAMPLE_RATE_HZ: u32 = 12_000;
const SOUND_SPEED_MPS: f64 = 343.2;
const WINDOW_SECONDS: f64 = 1.4;
const WINDOW_START_NS: i128 = 1_764_000_000_000_000_000;
const NOISE_RMS: f64 = 0.002;
const SOURCE_AMPLITUDE: f64 = 2.0;
const TETRA_EDGE_M: f64 = 0.05;
const NODE_ORIGINS_M: [(&str, [f64; 3]); 3] = [
    ("node-a", [0.0, 0.0, 0.0]),
    ("node-b", [20.0, 0.0, 0.0]),
    ("node-c", [10.0, 18.0, 0.0]),
];
/// Horizontal error a full-layout cluster fix must stay under.
const MAXIMUM_HORIZONTAL_FIX_ERROR_M: f64 = 2.0;

struct Bird {
    position_m: [f64; 3],
    call_start_s: f64,
    call_duration_s: f64,
    sweep_hz: (f64, f64),
}

const BIRDS: [Bird; 2] = [
    Bird {
        position_m: [6.0, 12.0, 2.0],
        call_start_s: 0.1,
        call_duration_s: 0.4,
        sweep_hz: (2_000.0, 2_600.0),
    },
    Bird {
        position_m: [13.0, 7.0, 1.5],
        call_start_s: 0.75,
        call_duration_s: 0.4,
        sweep_hz: (3_000.0, 3_500.0),
    },
];

fn tetra_offsets() -> [[f64; 3]; 4] {
    let a = TETRA_EDGE_M;
    let vertices = [
        [0.0, 0.0, 0.0],
        [a, 0.0, 0.0],
        [0.5 * a, 3f64.sqrt() / 2.0 * a, 0.0],
        [0.5 * a, 3f64.sqrt() / 6.0 * a, (2.0 / 3.0f64).sqrt() * a],
    ];
    let centroid: [f64; 3] =
        std::array::from_fn(|axis| vertices.iter().map(|v| v[axis]).sum::<f64>() / 4.0);
    vertices.map(|v| std::array::from_fn(|axis| v[axis] - centroid[axis]))
}

fn layout() -> SolveSensorLayout {
    let sensors = NODE_ORIGINS_M
        .iter()
        .flat_map(|(node_id, origin)| {
            tetra_offsets()
                .into_iter()
                .enumerate()
                .map(move |(channel, offset)| SolveSensorEntry {
                    sensor_id: sensor_id_for_node_channel(node_id, channel),
                    node_id: node_id.to_string(),
                    node_channel_index: channel,
                    position_m: std::array::from_fn(|axis| origin[axis] + offset[axis]),
                    sample_rate_hz: SAMPLE_RATE_HZ,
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
        layout_revision: 1,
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
        solve_sample_rate_hz: SAMPLE_RATE_HZ,
        half_space_by_node: BTreeMap::new(),
        geometry_unusable_node_id: None,
        max_solve_sensors: 16,
    })
}

/// Deterministic approximately Gaussian noise (sum of uniforms from an LCG).
struct NoiseSource(u64);

impl NoiseSource {
    fn gaussian(&mut self) -> f64 {
        (0..12)
            .map(|_| {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (self.0 >> 11) as f64 / (1u64 << 53) as f64
            })
            .sum::<f64>()
            - 6.0
    }
}

fn call_sample(bird: &Bird, time_s: f64) -> f64 {
    if !(0.0..bird.call_duration_s).contains(&time_s) {
        return 0.0;
    }
    let sweep_rate = (bird.sweep_hz.1 - bird.sweep_hz.0) / bird.call_duration_s;
    let phase =
        std::f64::consts::TAU * (bird.sweep_hz.0 * time_s + 0.5 * sweep_rate * time_s * time_s);
    let fade = 0.1 * bird.call_duration_s;
    let envelope = if time_s < fade {
        0.5 - 0.5 * (std::f64::consts::PI * time_s / fade).cos()
    } else if time_s > bird.call_duration_s - fade {
        0.5 - 0.5 * (std::f64::consts::PI * (bird.call_duration_s - time_s) / fade).cos()
    } else {
        1.0
    };
    phase.sin() * envelope
}

fn distance_m(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3).map(|axis| (a[axis] - b[axis]).powi(2)).sum::<f64>().sqrt()
}

fn channel_signals(layout: &SolveSensorLayout) -> Vec<Vec<f32>> {
    let sample_count = (WINDOW_SECONDS * f64::from(SAMPLE_RATE_HZ)) as usize;
    let mut noise = NoiseSource(11);
    layout
        .sensors
        .iter()
        .map(|sensor| {
            (0..sample_count)
                .map(|index| {
                    let time_s = index as f64 / f64::from(SAMPLE_RATE_HZ);
                    let calls: f64 = BIRDS
                        .iter()
                        .map(|bird| {
                            let range = distance_m(&sensor.position_m, &bird.position_m);
                            let delay = bird.call_start_s + range / SOUND_SPEED_MPS;
                            SOURCE_AMPLITUDE / range.max(1.0) * call_sample(bird, time_s - delay)
                        })
                        .sum();
                    (calls + NOISE_RMS * noise.gaussian()) as f32
                })
                .collect()
        })
        .collect()
}

/// A window as `dsp_onset_cluster_window` cuts it (plan 1A): every channel
/// with a non-empty signal is covered; consumed onsets come from `lane`.
fn analysis_window(
    layout: &SolveSensorLayout,
    signals: &[Vec<f32>],
    lane: &OnsetClusterBufferLane,
) -> OnsetClusterAnalysisWindow {
    let opened = lane.open(WINDOW_START_NS, SAMPLE_RATE_HZ, WINDOW_START_NS, 6.0);
    let mut clustering_input = OnsetClusteringInput {
        sensor_signals: BTreeMap::new(),
        sensor_positions_m: BTreeMap::new(),
        sensor_node_ids: BTreeMap::new(),
        sample_rate_hz: SAMPLE_RATE_HZ,
        sound_speed_mps: SOUND_SPEED_MPS,
        interpolation_factor: 4,
        far_field_default_range_m: 50.0,
        compact_array_guard: Default::default(),
        consumed_onset_samples_by_node: opened.consumed_onset_samples_by_node,
        attribution_audible_snr_db: None,
    };
    let mut buffer_channel_by_sensor_id = BTreeMap::new();
    for (channel, signal) in signals.iter().enumerate() {
        if signal.is_empty() {
            continue;
        }
        let sensor = &layout.sensors[channel];
        clustering_input.sensor_signals.insert(
            sensor.sensor_id.clone(),
            signal.iter().map(|sample| f64::from(*sample)).collect(),
        );
        clustering_input
            .sensor_positions_m
            .insert(sensor.sensor_id.clone(), sensor.position_m);
        clustering_input
            .sensor_node_ids
            .insert(sensor.sensor_id.clone(), sensor.node_id.clone());
        buffer_channel_by_sensor_id.insert(sensor.sensor_id.clone(), channel);
    }
    let window_end_ns = WINDOW_START_NS + (WINDOW_SECONDS * 1e9) as i128;
    OnsetClusterAnalysisWindow {
        analysis_window_id: "analysis-window-under-test".to_string(),
        trigger: LocalizationTriggerSource::AbsoluteRms,
        span: OnsetAnalysisSpan {
            trigger_event_time_ns: WINDOW_START_NS,
            span_start_ns: WINDOW_START_NS,
            span_end_ns: window_end_ns,
        },
        clustering_input,
        buffer_channel_by_sensor_id,
        coverage_stop_reason: "all_covered",
        uncovered_sensor_ids: Vec::new(),
        lane_ticket: Arc::new(opened.ticket),
    }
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
        "promotion_ready": false
    }))
    .unwrap()
}

struct Harness {
    layout: SolveSensorLayout,
    clustering: OnsetClusteringConfig,
    source: DspManifest,
    clocks: NodeClockAssessments,
}

impl Harness {
    fn new() -> Self {
        Self {
            layout: layout(),
            clustering: OnsetClusteringConfig::default(),
            source: source_manifest(),
            clocks: NodeClockAssessments::new(),
        }
    }

    fn solve_context(&self) -> OnsetClusterSolveContext<'_> {
        OnsetClusterSolveContext {
            layout: &self.layout,
            sound_speed_mps: SOUND_SPEED_MPS,
            clustering: &self.clustering,
        }
    }

    fn localize(&self, window: &OnsetClusterAnalysisWindow) -> OnsetClusterComputeOutput {
        localize_onset_cluster_window(
            &self.solve_context(),
            &OnsetClusterPublishContext {
                source_manifest: &self.source,
                now_ns: 7,
                excluded_pairs: &[],
                node_clock_assessments: &self.clocks,
                detector_family: DetectorFamily::Broadband,
                report_policy: OnsetClusterReportPolicy::default(),
            },
            window,
        )
    }
}

#[test]
fn two_birds_in_one_window_give_two_solves_each_on_its_bird() {
    let harness = Harness::new();
    let lane = OnsetClusterBufferLane::default();
    let window = analysis_window(&harness.layout, &channel_signals(&harness.layout), &lane);
    let output = harness.localize(&window);
    assert_eq!(output.manifests.len(), 2, "one localization_result per bird");
    let provenances: Vec<_> = output
        .manifests
        .iter()
        .map(|manifest| {
            manifest
                .localization
                .as_ref()
                .unwrap()
                .solve_provenance
                .as_ref()
                .unwrap()
        })
        .collect();
    assert_ne!(provenances[0].solve_id, provenances[1].solve_id);
    let window_ids: Vec<_> = provenances
        .iter()
        .map(|p| p.onset_cluster.as_ref().unwrap().analysis_window_id.clone())
        .collect();
    assert_eq!(window_ids[0], window_ids[1], "siblings share the window id");
    assert_eq!(window_ids[0], window.analysis_window_id);
    let window_end_ns = WINDOW_START_NS + (WINDOW_SECONDS * 1e9) as i128;
    for (manifest, provenance) in output.manifests.iter().zip(&provenances) {
        assert_eq!(provenance.attempt_kind, SolveAttemptKind::OnsetCluster);
        assert_eq!(provenance.active_sensor_indices, (0..12).collect::<Vec<_>>());
        let onset_cluster = provenance.onset_cluster.as_ref().unwrap();
        assert_eq!(onset_cluster.status, OnsetClusterStatus::Accepted);
        assert_eq!(onset_cluster.sibling_cluster_count, 2);
        assert_eq!(i128::from(onset_cluster.analysis_window_start_ns), WINDOW_START_NS);
        assert_eq!(i128::from(onset_cluster.analysis_window_end_ns), window_end_ns);
        // Each fix is near the bird whose call starts closest to its onset.
        let onset_s = (i128::from(onset_cluster.onset_time_ns) - WINDOW_START_NS) as f64 / 1e9;
        let bird = BIRDS
            .iter()
            .min_by(|a, b| {
                (a.call_start_s - onset_s)
                    .abs()
                    .total_cmp(&(b.call_start_s - onset_s).abs())
            })
            .unwrap();
        let fix = manifest.localization.as_ref().unwrap().position_m.unwrap();
        let horizontal_error = ((f64::from(fix[0]) - bird.position_m[0]).powi(2)
            + (f64::from(fix[1]) - bird.position_m[1]).powi(2))
        .sqrt();
        assert!(
            horizontal_error < MAXIMUM_HORIZONTAL_FIX_ERROR_M,
            "fix {fix:?} vs bird {:?} (onset {onset_s:.3} s)",
            bird.position_m
        );
    }
    let onset_times: Vec<i64> = provenances
        .iter()
        .map(|p| p.onset_cluster.as_ref().unwrap().onset_time_ns)
        .collect();
    assert_ne!(onset_times[0], onset_times[1]);
}

/// The published positions are exactly the core pipeline's on the same
/// input; core vs Python is pinned by the onset-clustering parity gate, and
/// the fan-out selection by `onset_cluster_fanout_cases.json`.
#[test]
fn published_fixes_are_the_core_pipelines_accepted_clusters() {
    let harness = Harness::new();
    let lane = OnsetClusterBufferLane::default();
    let window = analysis_window(&harness.layout, &channel_signals(&harness.layout), &lane);
    let core_result = localize_onset_clusters(&window.clustering_input, &harness.clustering);
    let core_fixes: Vec<[f32; 3]> = core_result
        .clusters
        .iter()
        .filter(|cluster| cluster.status == ClusterStatus::Accepted)
        .map(|cluster| cluster.position_m.map(|axis| axis as f32))
        .collect();
    let published: Vec<[f32; 3]> = harness
        .localize(&window)
        .manifests
        .iter()
        .map(|manifest| manifest.localization.as_ref().unwrap().position_m.unwrap())
        .collect();
    assert_eq!(published, core_fixes);
}

#[test]
fn active_sensor_indices_are_the_covered_layout_channels() {
    let harness = Harness::new();
    let lane = OnsetClusterBufferLane::default();
    let mut signals = channel_signals(&harness.layout);
    signals[5].clear();
    let output = harness.localize(&analysis_window(&harness.layout, &signals, &lane));
    assert!(!output.manifests.is_empty());
    let expected: Vec<usize> = (0..12).filter(|&channel| channel != 5).collect();
    for manifest in &output.manifests {
        let provenance = manifest
            .localization
            .as_ref()
            .unwrap()
            .solve_provenance
            .as_ref()
            .unwrap();
        assert_eq!(provenance.active_sensor_indices, expected);
    }
}

/// Compute records the window's consumed onsets through the lane ticket, so
/// the buffer's next overlapping window does not localize them again.
#[test]
fn consumed_onsets_are_recorded_in_the_lane_and_not_relocalized() {
    let harness = Harness::new();
    let lane = OnsetClusterBufferLane::default();
    let signals = channel_signals(&harness.layout);
    let first = analysis_window(&harness.layout, &signals, &lane);
    assert_eq!(harness.localize(&first).manifests.len(), 2);
    drop(first);
    assert!(!lane.is_busy(), "dropping the window frees the lane");
    assert!(!lane.consumed_onset_times_ns().is_empty());
    let second = analysis_window(&harness.layout, &signals, &lane);
    assert!(!second.clustering_input.consumed_onset_samples_by_node.is_empty());
    assert!(harness.localize(&second).manifests.is_empty());
}

#[test]
fn a_window_without_covered_sensors_localizes_nothing() {
    let harness = Harness::new();
    let lane = OnsetClusterBufferLane::default();
    let window = analysis_window(&harness.layout, &vec![Vec::new(); 12], &lane);
    let output = harness.localize(&window);
    assert!(output.manifests.is_empty());
    assert_eq!(output.onset_count, 0);
}
