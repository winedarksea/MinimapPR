//! Network curvature guard (plan 2.5): mirrors `tests/test_network_curvature_guard.py`.

use std::collections::BTreeMap;

use nalgebra::Vector3;

use super::cartesian_tdoa_solve::solve_cartesian_tdoa;
use super::measurement_types::{PairTdoaMeasurement, SensorPositions};
use super::network_curvature_guard::{network_curvature_evidence_chi_square, NetworkCurvatureGuardInputs};
use super::test_support::*;
use crate::range_projection::{is_unobservable, RANGE_REFINED};

const TETRA_OFFSETS_M: [[f64; 3]; 4] = [
    [-0.016238, 0.025000, -0.010205],
    [0.027063, 0.000000, -0.010205],
    [-0.016238, -0.025000, -0.010205],
    [0.005413, 0.000000, 0.030615],
];

/// Three tetras ~10 m apart (the parity-case layout).
fn three_tetras() -> (SensorPositions, BTreeMap<String, String>) {
    let mut layout = SensorPositions::new();
    let mut node_ids = BTreeMap::new();
    for (node, origin) in [("a", [0.0, 0.0, 1.5]), ("b", [10.0, 0.0, 1.2]), ("c", [3.0, 9.0, 1.8])] {
        for (index, offset) in TETRA_OFFSETS_M.iter().enumerate() {
            let sensor = format!("{node}:ch{index}");
            layout.insert(
                sensor.clone(),
                Vector3::new(origin[0] + offset[0], origin[1] + offset[1], origin[2] + offset[2]),
            );
            node_ids.insert(sensor, node.to_string());
        }
    }
    (layout, node_ids)
}

fn solve_mode(source_m: Vector3<f64>, guard_enabled: bool) -> &'static str {
    let (layout, node_ids) = three_tetras();
    let one_sample_s = 1.0 / (SAMPLE_RATE_HZ as f64 * INTERPOLATION_FACTOR as f64);
    let measurements =
        synthetic_measurements(&layout, &source_m, 0.5 * one_sample_s, &mut DeterministicGaussian::new(7));
    let mut request = request_for(layout, measurements);
    request.sensor_node_ids = Some(node_ids);
    request.network_curvature_guard_enabled = guard_enabled;
    solve_cartesian_tdoa(&request).expect("solve").range_projection_mode
}

#[test]
fn guard_demotes_a_kilometre_source_only_when_enabled() {
    let source_m = Vector3::new(3000.0, 1500.0, 200.0);
    assert_eq!(solve_mode(source_m, false), RANGE_REFINED);
    assert!(is_unobservable(Some(solve_mode(source_m, true))));
}

#[test]
fn guard_keeps_a_source_with_real_curvature() {
    assert_eq!(solve_mode(Vector3::new(40.0, 25.0, 8.0), true), RANGE_REFINED);
}

#[test]
fn cross_node_pairs_of_one_node_pair_count_once() {
    let layout = SensorPositions::new();
    let node_ids: BTreeMap<String, String> = [("a0", "a"), ("a1", "a"), ("b0", "b"), ("b1", "b")]
        .into_iter()
        .map(|(sensor, node)| (sensor.to_string(), node.to_string()))
        .collect();
    let pair = |sensor_a: &str, sensor_b: &str| PairTdoaMeasurement {
        sensor_a: sensor_a.to_string(),
        sensor_b: sensor_b.to_string(),
        tdoa_seconds: 0.0,
        correlation_peak: 0.8,
        weight: 1.0,
    };
    // One intra-node pair and the four a-b pairs.
    let measurements = vec![pair("a0", "a1"), pair("a0", "b0"), pair("a0", "b1"), pair("a1", "b0"), pair("a1", "b1")];
    let inputs = NetworkCurvatureGuardInputs {
        centroid_m: Vector3::zeros(),
        near_field_position_m: Vector3::zeros(),
        plane_wave_direction: None,
        sensor_positions: &layout,
        measurements: &measurements,
        sensor_node_ids: &node_ids,
        sound_speed_mps: SOUND_SPEED_MPS,
        reference_time_std_s: 1.0,
        timing_floor_s: 0.0,
        array_aperture_m: 10.0,
        placeholder_range_m: 50.0,
    };
    let near = [0.0; 5];
    let far = [1.0, 2.0, 2.0, 2.0, 2.0];
    // Intra pair: 1; the a-b group: mean gain 4, once.
    let evidence = network_curvature_evidence_chi_square(&inputs, &near, &far);
    assert!((evidence - 5.0).abs() < 1e-12, "{evidence}");
}
