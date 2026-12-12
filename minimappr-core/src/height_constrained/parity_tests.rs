//! Rust reproduces the Python-written parity fixture
//! (`tests/test_height_constrained_horizontal_parity.py` regenerates it).

use serde_json::Value;

use super::geometry::{HeightConstrainedSolverConfig, PointNodePairTdoa, PointNodeSensor};
use super::localization::{height_constrained_localization, PointNodeChannels, HEIGHT_CONSTRAINED_ALGORITHM};
use super::solve::{solve_height_constrained_horizontal, HeightConstrainedHorizontalOutcome};
use crate::gcc_phat::{PairTdoa, TdoaResult};
use crate::range_projection::RANGE_REFINED;

const FIXTURE_JSON: &str = include_str!("../../../tests/fixtures/height_constrained_horizontal_parity_cases.json");
/// Both engines stop a local solve at a 1e-5 m step, so converged points agree
/// to ~1e-8 relative; a far-field covariance (condition ~1e4) amplifies that.
const RELATIVE_TOLERANCE: f64 = 1.0e-6;
const ABSOLUTE_TOLERANCE: f64 = 1.0e-9;

fn number(value: &Value) -> f64 {
    value.as_f64().expect("fixture number")
}

fn config_from(value: &Value) -> HeightConstrainedSolverConfig {
    HeightConstrainedSolverConfig {
        source_z_min_m: number(&value["source_z_min_m"]),
        source_z_max_m: number(&value["source_z_max_m"]),
        max_radial_std_fraction: number(&value["max_radial_std_fraction"]),
        max_bearing_std_rad: number(&value["max_bearing_std_rad"]),
        max_range_m: number(&value["max_range_m"]),
        bearing_projection_range_m: number(&value["bearing_projection_range_m"]),
        minimum_vertical_std_m: number(&value["minimum_vertical_std_m"]),
        seed_ring_aperture_multiples: value["seed_ring_aperture_multiples"].as_array().unwrap().iter().map(number).collect(),
        seed_directions_per_ring: value["seed_directions_per_ring"].as_u64().unwrap() as usize,
        levenberg_marquardt_max_iterations: value["levenberg_marquardt_max_iterations"].as_u64().unwrap() as usize,
        levenberg_marquardt_initial_damping: number(&value["levenberg_marquardt_initial_damping"]),
        levenberg_marquardt_max_damping: number(&value["levenberg_marquardt_max_damping"]),
        levenberg_marquardt_damping_factor: number(&value["levenberg_marquardt_damping_factor"]),
        convergence_step_m: number(&value["convergence_step_m"]),
        duplicate_minimum_distance_m: number(&value["duplicate_minimum_distance_m"]),
        duplicate_minimum_range_fraction: number(&value["duplicate_minimum_range_fraction"]),
        closure_chi2_gate: number(&value["closure_chi2_gate"]),
        equal_cost_tolerance: number(&value["equal_cost_tolerance"]),
        distinct_alternative_chi2: number(&value["distinct_alternative_chi2"]),
        radial_interval_sigma_multiplier: number(&value["radial_interval_sigma_multiplier"]),
        far_alternative_search_range_multiple: number(&value["far_alternative_search_range_multiple"]),
    }
}

fn inputs_from(case: &Value) -> (Vec<PointNodeSensor>, Vec<PointNodePairTdoa>) {
    let sensors = case["sensors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|sensor| {
            let position: Vec<f64> = sensor["position_m"].as_array().unwrap().iter().map(number).collect();
            PointNodeSensor {
                position_m: [position[0], position[1], position[2]],
                position_std_m: number(&sensor["position_std_m"]),
                clock_offset_variance_s2: number(&sensor["clock_offset_variance_s2"]),
            }
        })
        .collect();
    let pairs = case["pairs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|pair| PointNodePairTdoa {
            sensor_index_a: pair["sensor_index_a"].as_u64().unwrap() as usize,
            sensor_index_b: pair["sensor_index_b"].as_u64().unwrap() as usize,
            arrival_difference_s: number(&pair["arrival_difference_s"]),
            measurement_std_s: number(&pair["measurement_std_s"]),
        })
        .collect();
    (sensors, pairs)
}

fn outcome_json(outcome: &HeightConstrainedHorizontalOutcome) -> Value {
    let option = |value: Option<f64>| value.map_or(Value::Null, |value| serde_json::json!(value));
    serde_json::json!({
        "kind": outcome.kind.as_str(),
        "reason": outcome.reason.as_str(),
        "plane_z_m": outcome.plane_z_m,
        "centroid_xy_m": outcome.centroid_xy_m,
        "position_m": outcome.position_m.map_or(Value::Null, |position| serde_json::json!(position)),
        "horizontal_covariance_m2": outcome.horizontal_covariance_m2.map_or(Value::Null, |matrix| serde_json::json!(matrix)),
        "range_m": option(outcome.range_m),
        "radial_std_m": option(outcome.radial_std_m),
        "azimuth_rad": option(outcome.azimuth_rad),
        "azimuth_std_rad": option(outcome.azimuth_std_rad),
        "closure_chi2": option(outcome.closure_chi2),
        "alternative_positions_m": outcome.alternative_positions_m,
    })
}

fn assert_close(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Object(actual_map), Value::Object(expected_map)) => {
            assert_eq!(actual_map.len(), expected_map.len(), "{path}: key sets differ");
            for (key, expected_value) in expected_map {
                assert_close(&actual_map[key], expected_value, &format!("{path}.{key}"));
            }
        }
        (Value::Array(actual_items), Value::Array(expected_items)) => {
            assert_eq!(actual_items.len(), expected_items.len(), "{path}: lengths differ");
            for (index, (left, right)) in actual_items.iter().zip(expected_items).enumerate() {
                assert_close(left, right, &format!("{path}[{index}]"));
            }
        }
        (Value::Number(_), Value::Number(_)) => {
            let (left, right) = (number(actual), number(expected));
            assert!(
                (left - right).abs() <= ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * right.abs(),
                "{path}: rust {left} vs python {right}"
            );
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}

#[test]
fn rust_reproduces_the_python_parity_fixture() {
    let fixture: Value = serde_json::from_str(FIXTURE_JSON).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 10);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let (sensors, pairs) = inputs_from(case);
        let config = config_from(&case["config"]);
        let outcome = solve_height_constrained_horizontal(&sensors, &pairs, number(&case["sound_speed_mps"]), &config).unwrap();
        assert_close(&outcome_json(&outcome), &case["expected"], name);
    }
}

fn pair_tdoa(ch_a: usize, ch_b: usize, lag_seconds: f64) -> PairTdoa {
    PairTdoa {
        ch_a,
        ch_b,
        tdoa: TdoaResult {
            delay_samples: 0.0,
            lag_seconds: lag_seconds as f32,
            confidence: 0.6,
            peak_value: 0.0,
            negative_to_positive_peak_ratio: None,
        },
        band_hz: None,
        window_taper_fraction: None,
    }
}

#[test]
fn sidecar_adapter_places_a_speaker_on_its_known_plane() {
    let nodes = [[0.0_f32, 0.0, 1.5], [100.0, 0.0, 1.0], [40.0, 85.0, 2.0]];
    let source = [45.0_f64, 30.0, 1.2];
    let arrival = |node: [f32; 3]| {
        let offset = [source[0] - f64::from(node[0]), source[1] - f64::from(node[1]), source[2] - f64::from(node[2])];
        (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt() / 343.0
    };
    // Buffer channels 2, 5, 7 carry the three nodes; the pair lags index buffer channels.
    let mut positions_m = vec![[0.0_f32; 3]; 8];
    for (channel, node) in [2_usize, 5, 7].into_iter().zip(nodes) {
        positions_m[channel] = node;
    }
    let pairs = [
        pair_tdoa(2, 5, arrival(nodes[0]) - arrival(nodes[1])),
        pair_tdoa(2, 7, arrival(nodes[0]) - arrival(nodes[2])),
        pair_tdoa(5, 7, arrival(nodes[1]) - arrival(nodes[2])),
    ];
    let channels = PointNodeChannels {
        solve_channels: &[2, 5, 7],
        positions_m: &positions_m,
        clock_offset_std_s: &[2.0e-5; 8],
        position_std_m: &[0.3; 8],
    };
    let config = HeightConstrainedSolverConfig::with_defaults(1.2, 1.2, 0.25, 10.0_f64.to_radians(), 5_000.0, 50.0);
    let solved = height_constrained_localization(&pairs, &channels, 1.0 / 192_000.0, 343.0, &config).unwrap();
    let localization = solved.localization;
    assert_eq!(localization.resolved_algorithm, HEIGHT_CONSTRAINED_ALGORITHM);
    assert_eq!(localization.range_projection_mode.as_deref(), Some(RANGE_REFINED));
    let position = localization.position_m.unwrap();
    assert!((f64::from(position[0]) - source[0]).hypot(f64::from(position[1]) - source[1]) < 0.05, "{position:?}");
    assert!((f64::from(position[2]) - 1.2).abs() < 1.0e-6);
    // Known plane: the vertical variance is the survey floor, not a solver artefact.
    let covariance = localization.position_covariance_m2.unwrap();
    assert!((f64::from(covariance[2][2]) - 0.01).abs() < 1.0e-6);
}
