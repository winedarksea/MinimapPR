use super::*;

/// Python's result for each case (`python -m tests.clock_pair_weight_parity_cases`).
const PARITY_FIXTURE_JSON: &str =
    include_str!("../../tests/fixtures/clock_pair_weight_parity_cases.json");
/// Both sides are f64; only `hypot` and `powi` vs `**` may differ in the last bits.
const PARITY_RELATIVE_TOLERANCE: f64 = 1.0e-12;

fn assert_relative_close(actual: f64, expected: f64, what: &str) {
    let scale = expected.abs().max(f64::MIN_POSITIVE);
    assert!(
        ((actual - expected) / scale).abs() <= PARITY_RELATIVE_TOLERANCE,
        "{what}: rust {actual:e} vs python {expected:e}"
    );
}

#[test]
fn clock_pair_weight_matches_the_python_parity_fixture() {
    let fixture: serde_json::Value = serde_json::from_str(PARITY_FIXTURE_JSON).expect("fixture JSON");
    let cases = fixture["cases"].as_array().expect("cases");
    assert!(cases.len() >= 8);
    for case in cases {
        let name = case["name"].as_str().expect("name");
        let sample_rate_hz = case["sample_rate_hz"].as_u64().expect("rate") as u32;
        let interpolation_factor = case["interpolation_factor"].as_u64().expect("interp") as usize;
        let reference_time_std_seconds =
            solver_reference_time_std_seconds(sample_rate_hz, interpolation_factor);
        assert_relative_close(
            reference_time_std_seconds,
            case["expected_reference_time_std_seconds"].as_f64().expect("reference"),
            &format!("{name} reference std"),
        );
        let weight = cross_node_clock_pair_weight(
            case["node_a_sigma_seconds"].as_f64().expect("sigma a"),
            case["node_b_sigma_seconds"].as_f64().expect("sigma b"),
            reference_time_std_seconds,
        );
        assert!(weight > 0.0 && weight <= 1.0, "{name}: {weight}");
        assert_relative_close(
            weight,
            case["expected_weight"].as_f64().expect("weight"),
            &format!("{name} weight"),
        );
    }
}

#[test]
fn a_clock_free_pair_weighs_exactly_one() {
    assert_eq!(cross_node_clock_pair_weight(0.0, 0.0, 5.0e-6), 1.0);
}
