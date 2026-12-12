use super::*;
use serde_json::Value;

const SOUND_SPEED_CASES_JSON: &str = include_str!("../../tests/fixtures/sound_speed_cases.json");

fn fixture() -> Value {
    serde_json::from_str(SOUND_SPEED_CASES_JSON).expect("sound_speed_cases.json parses")
}

fn number(value: &Value, key: &str) -> f64 {
    value[key].as_f64().unwrap_or_else(|| panic!("missing {key}"))
}

#[test]
fn model_matches_shared_fixture() {
    let fixture = fixture();
    let tolerance = number(&fixture, "tolerance_mps");
    for case in fixture["model_cases"].as_array().unwrap() {
        let actual = speed_of_sound_mps(
            number(case, "temperature_c"),
            number(case, "humidity_fraction"),
        );
        let expected = number(case, "expected_sound_speed_mps");
        assert!((actual - expected).abs() <= tolerance, "{}: {actual} != {expected}", case["name"]);
    }
}

#[test]
fn no_environment_resolution_matches_shared_fixture() {
    let fixture = fixture();
    let tolerance = number(&fixture, "tolerance_mps");
    for case in fixture["no_environment_cases"].as_array().unwrap() {
        let actual = no_environment_sound_speed_mps(
            case["shared_sound_speed_enabled"].as_bool().unwrap(),
            number(case, "default_temperature_c"),
            number(case, "default_humidity_fraction"),
        );
        let expected = number(case, "expected_sound_speed_mps");
        assert!((actual - expected).abs() <= tolerance, "{}: {actual} != {expected}", case["name"]);
    }
}

#[test]
fn default_environment_and_legacy_constants_match_fixture() {
    let fixture = fixture();
    let defaults = &fixture["default_environment"];
    assert_eq!(number(defaults, "temperature_c"), DEFAULT_AIR_TEMPERATURE_C);
    assert_eq!(number(defaults, "humidity_fraction"), DEFAULT_HUMIDITY_FRACTION);
    assert_eq!(number(defaults, "legacy_fixed_sound_speed_mps"), LEGACY_FIXED_SOUND_SPEED_MPS);
    let expected = number(defaults, "expected_sound_speed_mps");
    assert!((default_environment_sound_speed_mps() - expected).abs() < 1e-9);
}

#[test]
fn shipped_flag_default_matches_fixture() {
    let fixture = fixture();
    assert_eq!(
        fixture["default_shared_sound_speed_enabled"].as_bool().unwrap(),
        DEFAULT_SHARED_SOUND_SPEED_ENABLED
    );
    let expected = number(&fixture, "shipped_no_environment_sound_speed_mps");
    assert!((shipped_no_environment_sound_speed_mps() - expected).abs() < 1e-9);
}

#[test]
fn f32_front_end_rounds_the_f64_model_once() {
    let actual = speed_of_sound_mps_f32(20.0, 0.5);
    assert_eq!(actual, 344.04_f64 as f32);
}

#[test]
fn derived_f32_constant_equals_the_old_literal() {
    assert_eq!(crate::dsp_math::SPEED_OF_SOUND_MPS, 343.2_f32);
}
