//! Field-by-field parity with the dict Python forwards (plan 1C), read from
//! `tests/fixtures/onset_clustering_forwarding_cases.json` (Python side:
//! `tests/test_onset_clustering_sidecar_forwarding.py`).

use std::collections::BTreeSet;

use serde::Deserialize;
use serde_json::{Map, Value};

use super::onset_clustering_launch_config_validation::{field_rule_keys, ORDERING_RULES};
use super::*;

const FIXTURE_JSON: &str =
    include_str!("../../tests/fixtures/onset_clustering_forwarding_cases.json");

#[derive(Deserialize)]
struct Fixture {
    rust_only_keys: Vec<String>,
    cases: Vec<ForwardingCase>,
    invalid_cases: Vec<FieldCase>,
    valid_boundary_cases: Vec<FieldCase>,
    disabled_accepted_cases: Vec<FieldCase>,
}

#[derive(Deserialize)]
struct ForwardingCase {
    name: String,
    forwarded: Map<String, Value>,
}

#[derive(Deserialize)]
struct FieldCase {
    field: String,
    value: Value,
}

fn fixture() -> Fixture {
    serde_json::from_str(FIXTURE_JSON).unwrap()
}

fn serialized_without_rust_only_keys(
    config: &OnsetClusteringLaunchConfig,
    rust_only_keys: &[String],
) -> Map<String, Value> {
    let Value::Object(mut object) = serde_json::to_value(config).unwrap() else {
        panic!("launch config must serialize to an object");
    };
    for key in rust_only_keys {
        object.remove(key);
    }
    object
}

fn parse(object: &Map<String, Value>) -> Result<OnsetClusteringLaunchConfig, String> {
    parse_onset_clustering_launch_config_json(&Value::Object(object.clone()).to_string())
}

#[test]
fn every_python_forwarded_value_lands_unchanged() {
    let fixture = fixture();
    for case in &fixture.cases {
        let config =
            parse(&case.forwarded).unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let round_tripped = serialized_without_rust_only_keys(&config, &fixture.rust_only_keys);
        // Same key set and bit-identical values: nothing dropped, renamed or
        // left at a Rust default.
        assert_eq!(
            round_tripped.keys().collect::<BTreeSet<_>>(),
            case.forwarded.keys().collect::<BTreeSet<_>>(),
            "{}",
            case.name
        );
        for (key, python_value) in &case.forwarded {
            let rust_value = &round_tripped[key];
            match (python_value.as_f64(), rust_value.as_f64()) {
                (Some(python_number), Some(rust_number)) => {
                    assert_eq!(
                        python_number.to_bits(),
                        rust_number.to_bits(),
                        "{} {key}",
                        case.name
                    )
                }
                _ => assert_eq!(python_value, rust_value, "{} {key}", case.name),
            }
        }
    }
}

#[test]
fn rust_defaults_equal_python_defaults() {
    let fixture = fixture();
    let defaults = fixture
        .cases
        .iter()
        .find(|case| case.name == "defaults")
        .unwrap();
    let rust_defaults = serialized_without_rust_only_keys(
        &OnsetClusteringLaunchConfig::default(),
        &fixture.rust_only_keys,
    );
    assert_eq!(&rust_defaults, &defaults.forwarded);
}

#[test]
fn perturbed_case_moves_every_field_off_its_rust_default() {
    let fixture = fixture();
    let perturbed = fixture
        .cases
        .iter()
        .find(|case| case.name == "every_field_perturbed")
        .unwrap();
    let config = parse(&perturbed.forwarded).unwrap();
    let parsed = serialized_without_rust_only_keys(&config, &fixture.rust_only_keys);
    let defaults = serialized_without_rust_only_keys(
        &OnsetClusteringLaunchConfig::default(),
        &fixture.rust_only_keys,
    );
    let unchanged: Vec<&String> = parsed
        .keys()
        .filter(|key| parsed[*key] == defaults[*key])
        .collect();
    assert!(unchanged.is_empty(), "fields not forwarded: {unchanged:?}");
}

#[test]
fn every_config_field_has_exactly_one_rule() {
    let serialized =
        serialized_without_rust_only_keys(&OnsetClusteringLaunchConfig::default(), &[]);
    let rule_keys: Vec<&str> = field_rule_keys().collect();
    assert_eq!(
        rule_keys.len(),
        rule_keys.iter().collect::<BTreeSet<_>>().len()
    );
    assert_eq!(
        serialized
            .keys()
            .map(String::as_str)
            .collect::<BTreeSet<_>>(),
        rule_keys.into_iter().collect::<BTreeSet<_>>()
    );
    for (larger, smaller, _) in ORDERING_RULES {
        assert!(serialized.contains_key(*larger) && serialized.contains_key(*smaller));
    }
}

/// The default forwarded dict with clustering `enabled` and one field
/// replaced (values are only validated while clustering is enabled).
fn defaults_with_enabled(enabled: bool, field: &str, value: &Value) -> Map<String, Value> {
    let fixture = fixture();
    let mut object = fixture
        .cases
        .into_iter()
        .find(|case| case.name == "defaults")
        .unwrap()
        .forwarded;
    object.insert("enabled".to_string(), Value::Bool(enabled));
    object.insert(field.to_string(), value.clone());
    object
}

fn defaults_with(field: &str, value: &Value) -> Map<String, Value> {
    defaults_with_enabled(true, field, value)
}

#[test]
fn shared_disabled_cases_are_accepted_only_while_clustering_is_off() {
    for case in fixture().disabled_accepted_cases {
        let disabled = parse(&defaults_with_enabled(false, &case.field, &case.value));
        assert!(disabled.is_ok(), "{} = {}: {disabled:?}", case.field, case.value);
        assert!(
            parse(&defaults_with(&case.field, &case.value)).is_err(),
            "{} = {} was accepted with clustering on",
            case.field,
            case.value
        );
    }
}

#[test]
fn unknown_keys_and_the_enabled_flag_are_checked_while_clustering_is_off() {
    assert!(parse(&defaults_with_enabled(false, "unknown_key", &serde_json::json!(1.0))).is_err());
    assert!(parse_onset_clustering_launch_config_json(r#"{"enabled": 1}"#).is_err());
}

#[test]
fn shared_invalid_cases_are_rejected() {
    for case in fixture().invalid_cases {
        assert!(
            parse(&defaults_with(&case.field, &case.value)).is_err(),
            "{} = {} was accepted",
            case.field,
            case.value
        );
    }
}

#[test]
fn shared_boundary_cases_are_accepted() {
    for case in fixture().valid_boundary_cases {
        let parsed = parse(&defaults_with(&case.field, &case.value));
        assert!(
            parsed.is_ok(),
            "{} = {}: {parsed:?}",
            case.field,
            case.value
        );
    }
}

#[test]
fn rust_only_correlation_ceiling_is_validated() {
    assert!(parse(&defaults_with("correlation_band_max_hz", &Value::Null)).is_ok());
    assert!(parse(&defaults_with(
        "correlation_band_max_hz",
        &serde_json::json!(9500.0)
    ))
    .is_ok());
    assert!(parse(&defaults_with(
        "correlation_band_max_hz",
        &serde_json::json!(0.0)
    ))
    .is_err());
}

#[test]
fn ordering_is_checked_against_defaults_for_missing_keys() {
    // band_min alone above the default band_max.
    let error = parse_onset_clustering_launch_config_json(
        r#"{"enabled": true, "band_min_hz": 13000.0}"#,
    )
    .unwrap_err();
    assert!(error.contains("band_max_hz"), "{error}");
}
