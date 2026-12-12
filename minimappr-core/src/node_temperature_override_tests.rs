use super::*;
use serde_json::Value;

const CASES_JSON: &str = include_str!("../../tests/fixtures/node_temperature_override_cases.json");

fn fixture() -> Value {
    serde_json::from_str(CASES_JSON).expect("node_temperature_override_cases.json parses")
}

#[test]
fn rule_matches_shared_fixture() {
    let fixture = fixture();
    let tolerance_c = fixture["tolerance_c"].as_f64().unwrap();
    for case in fixture["rule_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let sensor_node_ids: Vec<Option<&str>> = case["sensor_node_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(Value::as_str)
            .collect();
        let overrides: BTreeMap<String, f64> = case["overrides_c"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(node_id, value)| (node_id.clone(), value.as_f64().unwrap()))
            .collect();
        let actual = solve_temperature_override_c(sensor_node_ids, &overrides);
        match case["expected_temperature_c"].as_f64() {
            None => assert_eq!(actual, None, "{name}"),
            Some(expected) => {
                let actual = actual.unwrap_or_else(|| panic!("{name}: expected an override"));
                assert!((actual - expected).abs() <= tolerance_c, "{name}: {actual} != {expected}");
            }
        }
    }
}

#[test]
fn validation_matches_shared_fixture() {
    let fixture = fixture();
    assert_eq!(fixture["temperature_min_c"].as_f64(), Some(NODE_OVERRIDE_TEMPERATURE_MIN_C));
    assert_eq!(fixture["temperature_max_c"].as_f64(), Some(NODE_OVERRIDE_TEMPERATURE_MAX_C));
    for case in fixture["validation_cases"].as_array().unwrap() {
        let temperature_c = case["temperature_c"].as_f64().unwrap();
        assert_eq!(
            is_valid_node_temperature_override_c(temperature_c),
            case["valid"].as_bool().unwrap(),
            "{temperature_c}"
        );
    }
    assert!(!is_valid_node_temperature_override_c(f64::NAN));
    assert!(!is_valid_node_temperature_override_c(f64::INFINITY));
}
