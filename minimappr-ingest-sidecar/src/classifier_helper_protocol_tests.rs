//! Shared fixture `tests/fixtures/classifier_helper_protocol_cases.json`
//! (Python twin: `tests/test_sidecar_classifier_helper_protocol.py`).

use super::*;
use serde_json::Value;

const CLASSIFIER_HELPER_PROTOCOL_CASES_JSON: &str =
    include_str!("../../tests/fixtures/classifier_helper_protocol_cases.json");

fn fixture() -> Value {
    serde_json::from_str(CLASSIFIER_HELPER_PROTOCOL_CASES_JSON).expect("fixture JSON")
}

fn negotiate(requested_protocol_version: u32, response: &Value) -> Result<NegotiatedClassifierHelperOutput, String> {
    let fields: ClassifierHelperResponseV2Fields =
        serde_json::from_value(response.clone()).map_err(|error| error.to_string())?;
    negotiate_classifier_helper_response(requested_protocol_version, fields)
}

#[test]
fn request_options_serialize_as_pinned() {
    for case in fixture()["request_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let args = &case["options_args"];
        let options = ClassifierHelperRequestOptions::when_needed(
            serde_json::from_value(args["score_pooling"].clone()).unwrap(),
            args["include_segment_rows"].as_bool().unwrap(),
            serde_json::from_value(args["clip_kind"].clone()).unwrap(),
            serde_json::from_value(args["detector_family"].clone()).unwrap(),
            args["clip_start_ns"].as_i64(),
        );
        let serialized = match options {
            Some(options) => serde_json::to_value(options).unwrap(),
            None => Value::Null,
        };
        assert_eq!(serialized, case["expect_options_json"], "{name}");
    }
}

#[test]
fn responses_negotiate_as_pinned() {
    for case in fixture()["response_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let requested = case["requested_protocol_version"].as_u64().unwrap() as u32;
        let outcome = negotiate(requested, &case["response"]);
        if let Some(fragment) = case.get("expect_error_contains") {
            let error = outcome.expect_err(name);
            assert!(error.contains(fragment.as_str().unwrap()), "{name}: {error}");
            continue;
        }
        let output = outcome.unwrap_or_else(|error| panic!("{name}: {error}"));
        let expected = &case["expect"];
        assert_eq!(
            u64::from(output.protocol_version),
            expected["protocol_version"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            output.score_pooling_applied,
            serde_json::from_value::<ClassifierScorePooling>(expected["score_pooling_applied"].clone()).unwrap(),
            "{name}"
        );
        let expected_rows: Vec<ClassifierSegmentRow> =
            serde_json::from_value(expected["segment_rows"].clone()).unwrap();
        assert_eq!(output.segment_rows, expected_rows, "{name}");
    }
}

#[test]
fn every_helper_built_response_negotiates_cleanly() {
    for case in fixture()["helper_build_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let requested = case["request_extra"]
            .get("protocol_version")
            .and_then(Value::as_u64)
            .unwrap_or(u64::from(CLASSIFIER_HELPER_PROTOCOL_VERSION_V1)) as u32;
        negotiate(requested, &case["expect_response"]).unwrap_or_else(|error| panic!("{name}: {error}"));
    }
}
