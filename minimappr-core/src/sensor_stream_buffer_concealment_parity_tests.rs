//! Listener gap concealment parity with `minimappr/core/listener_gap_concealment.py`:
//! both sides map the shared fixture's (samples, coverage, rate) to `expected`.

use super::conceal_missing_spans_in_window;

const FIXTURE_JSON: &str =
    include_str!("../../tests/fixtures/listener_gap_concealment_parity_cases.json");

#[test]
fn concealment_matches_the_shared_python_fixture() {
    let fixture: serde_json::Value =
        serde_json::from_str(FIXTURE_JSON).expect("concealment fixture parses");
    let tolerance = fixture["tolerance"].as_f64().unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let sample_rate_hz = case["sample_rate_hz"].as_u64().unwrap() as u32;
        let mut samples: Vec<f32> = case["samples"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap() as f32)
            .collect();
        let coverage: Vec<bool> = case["coverage"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_bool().unwrap())
            .collect();
        let expected: Vec<f64> = case["expected"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        conceal_missing_spans_in_window(&mut samples, &coverage, sample_rate_hz);
        assert_eq!(samples.len(), expected.len(), "{name}");
        for (index, (got, want)) in samples.iter().zip(&expected).enumerate() {
            assert!(
                (f64::from(*got) - want).abs() <= tolerance,
                "{name}: sample {index} got {got} want {want}"
            );
        }
    }
}
