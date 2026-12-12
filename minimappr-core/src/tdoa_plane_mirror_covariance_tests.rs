use super::*;

/// Python's result for each case (`python -m tests.supplementary_covariance_parity_cases`).
const PARITY_FIXTURE_JSON: &str = include_str!("../../tests/fixtures/supplementary_covariance_parity_cases.json");
const PARITY_RELATIVE_TOLERANCE: f64 = 1.0e-7;
/// A term this small (m^2) is "nothing added" when Python wrote all zeros.
const NEGLIGIBLE_TERM_M2: f64 = 1.0e-9;
const SOUND_SPEED_MPS: f64 = 343.0;

fn vector(value: &serde_json::Value) -> Vector3<f64> {
    let axes = value.as_array().expect("3-vector");
    Vector3::new(axes[0].as_f64().expect("x"), axes[1].as_f64().expect("y"), axes[2].as_f64().expect("z"))
}

fn f64_list(value: &serde_json::Value) -> Vec<f64> {
    value.as_array().expect("list").iter().map(|entry| entry.as_f64().expect("number")).collect()
}

fn common_offsets(value: &serde_json::Value) -> Vec<CommonArrivalOffset> {
    value
        .as_array()
        .expect("offsets")
        .iter()
        .map(|offset| CommonArrivalOffset {
            sensor_indices: offset["sensor_indices"].as_array().expect("indices").iter().map(|index| index.as_u64().expect("index") as usize).collect(),
            std_s: offset["std_s"].as_f64().expect("std"),
        })
        .collect()
}

fn points(coordinates: &[[f64; 3]]) -> Vec<Vector3<f64>> {
    coordinates.iter().map(|point| Vector3::new(point[0], point[1], point[2])).collect()
}

fn exact_arrivals(source: Vector3<f64>, sensors: &[Vector3<f64>]) -> Vec<f64> {
    sensors.iter().map(|sensor| (source - sensor).norm() / SOUND_SPEED_MPS).collect()
}

#[test]
fn plane_mirror_term_matches_the_python_parity_fixture() {
    let fixture: serde_json::Value = serde_json::from_str(PARITY_FIXTURE_JSON).expect("fixture JSON");
    let sound_speed_mps = fixture["sound_speed_mps"].as_f64().expect("sound speed");
    let cases = fixture["plane_mirror_cases"].as_array().expect("cases");
    assert!(cases.len() >= 10);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let sensors: Vec<Vector3<f64>> = case["sensor_positions_m"].as_array().expect("sensors").iter().map(vector).collect();
        let actual = plane_mirror_covariance_m2(
            vector(&case["position_m"]),
            &sensors,
            &f64_list(&case["relative_arrival_s"]),
            case["measurement_time_std_s"].as_f64().expect("measurement std"),
            &common_offsets(&case["common_offsets"]),
            sound_speed_mps,
        );
        if case["covariance_m2"].is_null() {
            assert!(actual.is_none(), "{name}: Python returned no term, Rust {actual:?}");
            continue;
        }
        let actual = actual.unwrap_or_else(|| panic!("{name}: Rust returned no term"));
        let expected_rows: Vec<Vector3<f64>> = case["covariance_m2"].as_array().expect("expected").iter().map(vector).collect();
        let expected = Matrix3::from_rows(&[expected_rows[0].transpose(), expected_rows[1].transpose(), expected_rows[2].transpose()]);
        let scale = expected.abs().max().max(NEGLIGIBLE_TERM_M2);
        assert!((actual - expected).abs().max() <= PARITY_RELATIVE_TOLERANCE * scale, "{name}: {actual} vs {expected}");
    }
}

#[test]
fn exactly_level_layout_keeps_half_weight_on_the_mirror() {
    let sensors = points(&[[0.0, 0.0, 1.5], [40.0, 0.0, 1.5], [0.0, 40.0, 1.5], [40.0, 40.0, 1.5], [20.0, -10.0, 1.5]]);
    let source = Vector3::new(15.0, 25.0, 11.5);
    let term = plane_mirror_covariance_m2(source, &sensors, &exact_arrivals(source, &sensors), 1.0e-5, &[], SOUND_SPEED_MPS).expect("term");
    // Mirror 20 m below: w = 0.5, so the vertical variance is 0.5 * 20^2.
    assert!((term[(2, 2)] - 200.0).abs() < 1.0e-6, "{term}");
    assert!(term[(0, 0)].abs() < 1.0e-9 && term[(1, 1)].abs() < 1.0e-9);
}

#[test]
fn tilted_layout_widens_along_its_normal_not_height() {
    // Plane z = 0.5 x: its normal leans 27 degrees from vertical.
    let sensors = points(&[[0.0, 0.0, 0.0], [40.0, 0.0, 20.0], [0.0, 40.0, 0.0], [40.0, 40.0, 20.0], [20.0, -10.0, 10.0]]);
    let source = Vector3::new(15.0, 25.0, 20.0);
    let term = plane_mirror_covariance_m2(source, &sensors, &exact_arrivals(source, &sensors), 1.0e-5, &[], SOUND_SPEED_MPS).expect("term");
    let normal = Vector3::new(-0.5, 0.0, 1.0).normalize();
    let eigen = term.symmetric_eigen();
    let largest = eigen.eigenvalues.imax();
    assert!(eigen.eigenvectors.column(largest).dot(&normal).abs() > 1.0 - 1.0e-9, "{term}");
    assert!(term[(0, 0)] > 1.0, "a tilted plane's mirror moves x too: {term}");
}

#[test]
fn volumetric_layout_rules_the_mirror_out() {
    let sensors = points(&[[0.0, 0.0, 1.0], [20.0, 0.0, 12.0], [0.0, 20.0, 6.0], [20.0, 20.0, 1.5], [10.0, 10.0, 18.0]]);
    let source = Vector3::new(8.0, 14.0, 9.0);
    let term = plane_mirror_covariance_m2(source, &sensors, &exact_arrivals(source, &sensors), 1.0e-5, &[], SOUND_SPEED_MPS).expect("term");
    assert!(term.abs().max() < 1.0e-12, "{term}");
}

#[test]
fn coincident_and_duplicate_sensors_have_no_term() {
    let source = Vector3::new(20.0, 10.0, 3.0);
    let duplicate = points(&[[5.0, 5.0, 1.5], [5.0, 5.0, 1.5], [5.0, 5.0, 1.5], [5.0, 5.0, 1.5]]);
    assert!(plane_mirror_covariance_m2(source, &duplicate, &exact_arrivals(source, &duplicate), 1.0e-5, &[], SOUND_SPEED_MPS).is_none());
    // A millimetre apart under a 34 mm timing resolution (1e-4 s): no geometry either.
    let within_timing = points(&[[5.0, 5.0, 1.5], [5.001, 5.0, 1.5], [5.0, 5.001, 1.5], [5.0, 5.0, 1.501]]);
    assert!(plane_mirror_covariance_m2(source, &within_timing, &exact_arrivals(source, &within_timing), 1.0e-4, &[], SOUND_SPEED_MPS).is_none());
    let one_sensor = points(&[[5.0, 5.0, 1.5]]);
    assert!(plane_mirror_covariance_m2(source, &one_sensor, &[0.0], 1.0e-5, &[], SOUND_SPEED_MPS).is_none());
}

#[test]
fn two_sensors_hold_the_whole_ring_about_their_line() {
    let sensors = points(&[[0.0, 0.0, 0.0], [30.0, 0.0, 0.0]]);
    let source = Vector3::new(10.0, 0.0, 4.0);
    let term = plane_mirror_covariance_m2(source, &sensors, &exact_arrivals(source, &sensors), 1.0e-5, &[], SOUND_SPEED_MPS).expect("term");
    // rho = 4: radial (z) 3/2 rho^2, tangential (y) 1/2 rho^2, nothing along the line.
    assert!((term[(2, 2)] - 24.0).abs() < 1.0e-9 && (term[(1, 1)] - 8.0).abs() < 1.0e-9, "{term}");
    assert!(term[(0, 0)].abs() < 1.0e-12, "{term}");
}

#[test]
fn shared_node_offsets_leave_a_tetrahedron_able_to_rule_out_its_mirror() {
    let sensors = points(&[[0.0, 0.0, 0.0], [0.06, 0.0, 0.0], [0.03, 0.052, 0.0], [0.03, 0.017, 0.049]]);
    let source = Vector3::new(3.0, 4.0, 2.0);
    let arrivals = exact_arrivals(source, &sensors);
    let node = vec![CommonArrivalOffset { sensor_indices: vec![0, 1, 2, 3], std_s: 2.0e-3 }];
    let term = plane_mirror_covariance_m2(source, &sensors, &arrivals, 5.0e-6, &node, SOUND_SPEED_MPS).expect("term");
    assert!(term.abs().max() < 1.0e-9, "{term}");
}
