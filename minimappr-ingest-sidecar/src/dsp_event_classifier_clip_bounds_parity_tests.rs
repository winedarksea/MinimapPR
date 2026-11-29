//! Shared fixture `tests/fixtures/event_classifier_clip_bounds_cases.json`
//! (Python twin: `tests/test_event_clip_bounds_parity.py`): the event clip
//! bounds rule, family policy over global `classifier_event_clip_*`.

use super::*;
use minimappr_core::detector_families::builtin_detector_family_policy;
use serde_json::Value;

const EVENT_CLASSIFIER_CLIP_BOUNDS_CASES_JSON: &str =
    include_str!("../../tests/fixtures/event_classifier_clip_bounds_cases.json");

fn optional_seconds(value: &Value) -> Option<f64> {
    if value.is_null() {
        None
    } else {
        Some(value.as_f64().expect("seconds are numbers or null"))
    }
}

#[test]
fn event_clip_bounds_match_shared_python_fixture() {
    let document: Value = serde_json::from_str(EVENT_CLASSIFIER_CLIP_BOUNDS_CASES_JSON).unwrap();
    let cases = document["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let family: DetectorFamily = serde_json::from_value(case["family"].clone()).unwrap();
        let mut policy = builtin_detector_family_policy(family);
        policy.classifier_clip_seconds = optional_seconds(&case["family_classifier_clip_seconds"]);
        policy.classifier_clip_pre_onset_seconds =
            optional_seconds(&case["family_classifier_clip_pre_onset_seconds"]);
        let bounds = event_classifier_clip_bounds(
            &policy,
            case["global_clip_seconds"].as_f64().unwrap(),
            case["global_pre_onset_seconds"].as_f64().unwrap(),
            i128::from(case["onset_ns"].as_i64().unwrap()),
        );
        assert_eq!(
            bounds.clip_start_ns,
            i128::from(case["expected_clip_start_ns"].as_i64().unwrap()),
            "{name}: clip start"
        );
        assert_eq!(
            bounds.clip_end_ns,
            i128::from(case["expected_clip_end_ns"].as_i64().unwrap()),
            "{name}: clip end"
        );
        assert_eq!(
            bounds.clip_seconds,
            case["expected_clip_seconds"].as_f64().unwrap(),
            "{name}: clip length"
        );
    }
}
