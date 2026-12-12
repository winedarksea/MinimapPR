use super::*;

/// Python's result for each case (`python -m tests.supplementary_covariance_parity_cases`).
const PARITY_FIXTURE_JSON: &str = include_str!("../../tests/fixtures/supplementary_covariance_parity_cases.json");
const PARITY_RELATIVE_TOLERANCE: f64 = 1.0e-7;
/// A term this small (m^2) is "nothing added" when Python wrote all zeros.
const NEGLIGIBLE_TERM_M2: f64 = 1.0e-9;

fn vector(value: &serde_json::Value) -> Vector3<f64> {
    let axes = value.as_array().expect("3-vector");
    Vector3::new(axes[0].as_f64().expect("x"), axes[1].as_f64().expect("y"), axes[2].as_f64().expect("z"))
}

fn f64_list(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().expect("list").iter().map(|entry| entry.as_f64().expect("number")).collect()
}

#[test]
fn plane_mirror_term_matches_the_python_parity_fixture() {
    let fixture: serde_json::Value = serde_json::from_str(PARITY_FIXTURE_JSON).expect("fixture JSON");
    let sound_speed_mps = fixture["sound_speed_mps"].as_f64().expect("sound speed");
    let cases = fixture["plane_mirror_cases"].as_array().expect("cases");
    assert!(cases.len() >= 5);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let sensors: Vec<Vector3<f64>> = case["sensor_positions_m"].as_array().expect("sensors").iter().map(vector).collect();
        let actual = plane_mirror_covariance_m2(
            vector(&case["position_m"]),
            &sensors,
            &f64_list(&case["relative_arrival_s"]),
            &f64_list(&case["arrival_std_s"]),
            sound_speed_mps,
        )
        .unwrap_or_else(|| panic!("{name}: Rust returned no term"));
        let expected_rows: Vec<Vector3<f64>> = case["covariance_m2"].as_array().expect("expected").iter().map(vector).collect();
        let expected = Matrix3::from_rows(&[expected_rows[0].transpose(), expected_rows[1].transpose(), expected_rows[2].transpose()]);
        let scale = expected.abs().max().max(NEGLIGIBLE_TERM_M2);
        assert!((actual - expected).abs().max() <= PARITY_RELATIVE_TOLERANCE * scale, "{name}: {actual} vs {expected}");
    }
}

#[test]
fn exactly_level_layout_keeps_half_weight_on_the_mirror() {
    let sensors: Vec<Vector3<f64>> =
        [[0.0, 0.0, 1.5], [40.0, 0.0, 1.5], [0.0, 40.0, 1.5], [40.0, 40.0, 1.5], [20.0, -10.0, 1.5]].iter().map(|p| Vector3::new(p[0], p[1], p[2])).collect();
    let source = Vector3::new(15.0, 25.0, 11.5);
    let arrivals: Vec<f64> = sensors.iter().map(|sensor| (source - sensor).norm() / 343.0).collect();
    let term = plane_mirror_covariance_m2(source, &sensors, &arrivals, &[1.0e-5; 5], 343.0).expect("term");
    // Mirror 20 m below: w = 0.5, so the vertical variance is 0.5 * 20^2.
    assert!((term[(2, 2)] - 200.0).abs() < 1.0e-6, "{term}");
    assert!(term[(0, 0)].abs() < 1.0e-9 && term[(1, 1)].abs() < 1.0e-9);
}

#[test]
fn volumetric_layout_rules_the_mirror_out() {
    let sensors: Vec<Vector3<f64>> =
        [[0.0, 0.0, 1.0], [20.0, 0.0, 12.0], [0.0, 20.0, 6.0], [20.0, 20.0, 1.5], [10.0, 10.0, 18.0]].iter().map(|p| Vector3::new(p[0], p[1], p[2])).collect();
    let source = Vector3::new(8.0, 14.0, 9.0);
    let arrivals: Vec<f64> = sensors.iter().map(|sensor| (source - sensor).norm() / 343.0).collect();
    let term = plane_mirror_covariance_m2(source, &sensors, &arrivals, &[1.0e-5; 5], 343.0).expect("term");
    assert!(term.abs().max() < 1.0e-12, "{term}");
}
