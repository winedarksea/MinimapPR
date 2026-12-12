use super::*;

/// Python's result for each case (`python -m tests.supplementary_covariance_parity_cases`).
const PARITY_FIXTURE_JSON: &str = include_str!("../../tests/fixtures/supplementary_covariance_parity_cases.json");
/// Same f64 operations up to summation order and the 3x3 inverse (numpy LU
/// vs the adjugate). A GPS pair weighted ~1 beside NTP pairs weighted ~3e-6
/// puts the normal matrix's condition number near 1e6, so the two inverses
/// agree to ~1e-6, not machine precision.
const PARITY_RELATIVE_TOLERANCE: f64 = 1.0e-5;

fn vec3(value: &serde_json::Value) -> [f64; 3] {
    let axes = value.as_array().expect("3-vector");
    [0, 1, 2].map(|axis| axes[axis].as_f64().expect("number"))
}

fn usize_list(value: &serde_json::Value) -> Vec<usize> {
    value.as_array().expect("list").iter().map(|entry| entry.as_u64().expect("index") as usize).collect()
}

fn f64_list(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().expect("list").iter().map(|entry| entry.as_f64().expect("number")).collect()
}

#[test]
fn clock_correlation_term_matches_the_python_parity_fixture() {
    let fixture: serde_json::Value = serde_json::from_str(PARITY_FIXTURE_JSON).expect("fixture JSON");
    let sound_speed_mps = fixture["sound_speed_mps"].as_f64().expect("sound speed");
    let reference_time_std_s = fixture["reference_time_std_s"].as_f64().expect("reference std");
    let cases = fixture["clock_correlation_cases"].as_array().expect("cases");
    assert!(cases.len() >= 4);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let sensors: Vec<[f64; 3]> = case["sensor_positions_m"].as_array().expect("sensors").iter().map(vec3).collect();
        let rows: Vec<WeightedTdoaRow> = case["tdoa_rows"]
            .as_array()
            .expect("rows")
            .iter()
            .map(|row| WeightedTdoaRow {
                sensor_a: row["sensor_a"].as_u64().expect("a") as usize,
                sensor_b: row["sensor_b"].as_u64().expect("b") as usize,
                weight: row["weight"].as_f64().expect("weight"),
            })
            .collect();
        let additional: Vec<[f64; 3]> = case["additional_normal_matrix"].as_array().expect("matrix").iter().map(vec3).collect();
        let clock_index_by_sensor = usize_list(&case["clock_index_by_sensor"]);
        let clock_offset_std_s = f64_list(&case["clock_offset_std_s"]);
        let actual = clock_correlation_covariance_m2(
            vec3(&case["position_m"]),
            &sensors,
            &rows,
            [additional[0], additional[1], additional[2]],
            sound_speed_mps,
            reference_time_std_s,
            case["measurement_time_std_s"].as_f64().expect("measurement std"),
            SensorClockOffsetStd { clock_index_by_sensor: &clock_index_by_sensor, clock_offset_std_s: &clock_offset_std_s },
        )
        .unwrap_or_else(|| panic!("{name}: Rust returned no term"));
        let expected: Vec<[f64; 3]> = case["covariance_m2"].as_array().expect("expected").iter().map(vec3).collect();
        let scale = expected.iter().flatten().fold(0.0_f64, |largest, value| largest.max(value.abs()));
        for row in 0..3 {
            for column in 0..3 {
                let difference = (actual[row][column] - expected[row][column]).abs();
                assert!(difference <= PARITY_RELATIVE_TOLERANCE * scale, "{name} [{row}][{column}]: {} vs {}", actual[row][column], expected[row][column]);
            }
        }
    }
}

/// All N(N-1)/2 pairs of N equal clocks, weights embedding the clock: the
/// independent reading has N/2 times the clock information, so the total
/// (independent + this term) must equal the exact per-node sandwich.
#[test]
fn equal_clocks_restore_the_per_node_sandwich() {
    let sensors: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0], [50.0, 0.0, 3.0], [0.0, 50.0, -2.0], [50.0, 50.0, 6.0], [25.0, -15.0, 12.0], [-10.0, 30.0, -8.0]];
    let position = [30.0, 18.0, 20.0];
    let reference_time_std_s: f64 = 5.0e-6;
    let clock_std_s: f64 = 2.0e-3;
    let weight = 1.0 / (1.0 + 2.0 * (clock_std_s / reference_time_std_s).powi(2));
    let mut rows = Vec::new();
    for a in 0..sensors.len() {
        for b in (a + 1)..sensors.len() {
            rows.push(WeightedTdoaRow { sensor_a: a, sensor_b: b, weight });
        }
    }
    let clock_index_by_sensor: Vec<usize> = (0..sensors.len()).collect();
    let clock_offset_std_s = vec![clock_std_s; sensors.len()];
    let term = clock_correlation_covariance_m2(
        position,
        &sensors,
        &rows,
        [[0.0; 3]; 3],
        343.0,
        reference_time_std_s,
        reference_time_std_s,
        SensorClockOffsetStd { clock_index_by_sensor: &clock_index_by_sensor, clock_offset_std_s: &clock_offset_std_s },
    )
    .expect("term");
    // Independent reading: sigma_ref^2 (J^T W J)^-1. Exact: per-node arrivals,
    // sigma_c^2 (U_c^T U_c)^-1 with U_c the centred unit vectors over c, plus
    // the measurement part sigma_ref^2 (J^T J)^-1 (weight's 1/q = 1).
    let unit = |sensor: [f64; 3]| {
        let offset = [0, 1, 2].map(|axis| position[axis] - sensor[axis]);
        let norm = (offset[0] * offset[0] + offset[1] * offset[1] + offset[2] * offset[2]).sqrt();
        offset.map(|axis| axis / norm / 343.0)
    };
    let units: Vec<[f64; 3]> = sensors.iter().map(|sensor| unit(*sensor)).collect();
    let mean = [0, 1, 2].map(|axis| units.iter().map(|value| value[axis]).sum::<f64>() / units.len() as f64);
    let mut centred_normal = [[0.0_f64; 3]; 3];
    for value in &units {
        for row in 0..3 {
            for column in 0..3 {
                centred_normal[row][column] += (value[row] - mean[row]) * (value[column] - mean[column]);
            }
        }
    }
    let exact_clock = invert_symmetric_3x3(centred_normal).expect("inverse").map(|row| row.map(|value| value * clock_std_s * clock_std_s));
    let pair_normal = centred_normal.map(|row| row.map(|value| value * sensors.len() as f64));
    let pair_inverse = invert_symmetric_3x3(pair_normal).expect("inverse");
    let independent_clock = pair_inverse.map(|row| row.map(|value| value * 2.0 * clock_std_s * clock_std_s));
    for row in 0..3 {
        for column in 0..3 {
            let total = independent_clock[row][column] + term[row][column];
            let scale = exact_clock[row][row].abs().max(exact_clock[column][column].abs());
            assert!((total - exact_clock[row][column]).abs() <= 1.0e-6 * scale, "[{row}][{column}] {total} vs {}", exact_clock[row][column]);
        }
    }
}

#[test]
fn one_shared_clock_adds_nothing() {
    let sensors: Vec<[f64; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let rows: Vec<WeightedTdoaRow> = vec![
        WeightedTdoaRow { sensor_a: 1, sensor_b: 0, weight: 1.0 },
        WeightedTdoaRow { sensor_a: 2, sensor_b: 0, weight: 1.0 },
        WeightedTdoaRow { sensor_a: 3, sensor_b: 0, weight: 1.0 },
    ];
    let term = clock_correlation_covariance_m2(
        [5.0, 6.0, 7.0],
        &sensors,
        &rows,
        [[0.0; 3]; 3],
        343.0,
        5.0e-6,
        5.0e-6,
        SensorClockOffsetStd { clock_index_by_sensor: &[0, 0, 0, 0], clock_offset_std_s: &[1.0e-3] },
    );
    assert!(term.is_none());
}
