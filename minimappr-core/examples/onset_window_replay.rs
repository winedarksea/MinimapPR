//! Replay recorded call windows through onset clustering and print each
//! frame's pair-correlation peaks and the resulting clusters, next to the
//! TDOAs a known source position predicts. A bench diagnostic for the phone
//! mesh localizer; the windows come from aligned field captures.
//!
//! cargo run --release --example onset_window_replay -- <windows dir> <positions json> [correlation band max Hz]
//!
//! `<windows dir>/manifest.json` lists window directories, each holding one
//! mono float WAV per node (`<node id>.wav`, same rate and length). The
//! positions JSON is `{"nodes": {"<id>": [x, y, z]}, "source": [x, y, z]}`.

use std::collections::BTreeMap;
use std::path::Path;

use minimappr_core::onset_clustering::{localize_onset_clusters_traced, OnsetClusteringConfig, OnsetClusteringInput, OnsetClusteringTrace};

const SOUND_SPEED_MPS: f64 = 343.0;

fn read_mono(path: &Path) -> (Vec<f64>, u32) {
    let mut reader = hound::WavReader::open(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    let rate = reader.spec().sample_rate;
    (reader.samples::<f32>().map(|sample| f64::from(sample.expect("sample"))).collect(), rate)
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let windows_dir = Path::new(&arguments[1]);
    let layout: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&arguments[2]).expect("positions")).expect("json");
    let positions: BTreeMap<String, [f64; 3]> = serde_json::from_value(layout["nodes"].clone()).expect("nodes");
    let source: [f64; 3] = serde_json::from_value(layout["source"].clone()).expect("source");
    let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(windows_dir.join("manifest.json")).expect("manifest")).expect("json");
    let mut config = OnsetClusteringConfig::default();
    if let Some(band_max_hz) = arguments.get(3) {
        config.correlation_band_max_hz = Some(band_max_hz.parse().expect("correlation band max Hz"));
    }
    for window in manifest["windows"].as_array().expect("windows") {
        let name = window.as_str().expect("name");
        let mut input = OnsetClusteringInput {
            sensor_signals: BTreeMap::new(),
            sensor_positions_m: BTreeMap::new(),
            sensor_node_ids: BTreeMap::new(),
            sample_rate_hz: 0,
            sound_speed_mps: SOUND_SPEED_MPS,
            interpolation_factor: 4,
            far_field_default_range_m: 50.0,
            compact_array_guard: Default::default(),
            consumed_onset_samples_by_node: BTreeMap::new(),
            attribution_audible_snr_db: Some(3.0),
        };
        for (node, position) in &positions {
            let (samples, rate) = read_mono(&windows_dir.join(name).join(format!("{node}.wav")));
            input.sample_rate_hz = rate;
            input.sensor_signals.insert(node.clone(), samples);
            input.sensor_positions_m.insert(node.clone(), *position);
            input.sensor_node_ids.insert(node.clone(), node.clone());
        }
        let expected_lag_s = |a: &str, b: &str| (distance(source, positions[b]) - distance(source, positions[a])) / SOUND_SPEED_MPS;
        let mut trace = OnsetClusteringTrace::default();
        let result = localize_onset_clusters_traced(&input, &config, Some(&mut trace));
        println!("== {name}: {} onsets, {} frames, direction grid {}", result.onset_count, result.frame_count, trace.is_direction_grid);
        for frame in &trace.frames {
            let curves: Vec<String> = frame
                .curves
                .iter()
                .map(|curve| {
                    format!(
                        "{}:{:+.3}ms(exp {:+.3}, bw {:.0}Hz{}, w {:.0})",
                        curve.sensor_b,
                        curve.peak_lag_s * 1e3,
                        expected_lag_s(&frame.reference_sensor, &curve.sensor_b) * 1e3,
                        curve.effective_bandwidth_hz,
                        if curve.used_envelope { " env" } else { "" },
                        curve.weight_sum
                    )
                })
                .collect();
            println!("  frame {:2} ref {} @{:5} w {:.2}  {}", frame.frame_index, frame.reference_sensor, frame.onset_sample, frame.weight, curves.join("  "));
        }
        for cluster in &result.clusters {
            let tdoas: Vec<String> = cluster
                .tdoa_s
                .iter()
                .map(|(sensor, tdoa)| format!("{sensor}:{:+.3}ms(exp {:+.3})", tdoa * 1e3, expected_lag_s(&cluster.reference_sensor, sensor) * 1e3))
                .collect();
            let p = cluster.position_m;
            println!(
                "  cluster {:?} ref {} pos ({:+.2},{:+.2},{:+.2}) err {:.2} m mode {:?} frames {} reasons {:?}  {}",
                cluster.status,
                cluster.reference_sensor,
                p[0],
                p[1],
                p[2],
                distance(p, source),
                cluster.range_projection_mode,
                cluster.frame_count,
                cluster.status_reasons,
                tdoas.join(" ")
            );
        }
    }
}
