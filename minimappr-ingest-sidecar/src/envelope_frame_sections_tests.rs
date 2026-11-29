//! Envelope parse of the firmware-generated MMB3 0x0040 / 0x0080 fixture
//! (`tests/fixtures/mmb3_frame_section_parity_cases.json`, shared with
//! minimappr-core and the Python decoder tests).

use super::{
    extract_binary_first_frame_timing_json, extract_binary_node_json, parse_capture_envelope,
    REPORTED_POSITION_FIX_METADATA_KEY,
};
use serde_json::Value;

const SECTION_CASES_JSON: &str =
    include_str!("../../tests/fixtures/mmb3_frame_section_parity_cases.json");

fn fixture_cases() -> Vec<Value> {
    let fixture: Value = serde_json::from_str(SECTION_CASES_JSON).expect("fixture parses");
    fixture["cases"].as_array().expect("cases").clone()
}

fn hex_bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).expect("hex digit pair"))
        .collect()
}

/// Field-by-field: the fixture writes whole numbers as JSON integers.
fn assert_json_numbers_match(decoded: &Value, expected: &Value, context: &str) {
    let expected_fields = expected.as_object().unwrap();
    assert_eq!(
        decoded.as_object().unwrap().len(),
        expected_fields.len(),
        "{context}"
    );
    for (field, expected_value) in expected_fields {
        if expected_value.is_null() {
            assert!(
                decoded[field].is_null(),
                "{context}: {field} should be null"
            );
        } else {
            assert_eq!(
                decoded[field].as_f64(),
                expected_value.as_f64(),
                "{context}: {field}"
            );
        }
    }
}

#[test]
fn every_fixture_case_parses_with_sections_carried_on_the_envelope() {
    for case in fixture_cases() {
        let name = case["name"].as_str().unwrap();
        let payload = hex_bytes(case["payload_hex"].as_str().unwrap());
        let frames = case["frames"].as_array().unwrap();
        let envelope = parse_capture_envelope("/api/v1/ingest/binary", &payload)
            .unwrap_or_else(|error| panic!("{name}: {error}"));

        let expected_sample_count: u64 = frames
            .iter()
            .map(|frame| frame["samples_per_channel"].as_u64().unwrap())
            .sum();
        assert_eq!(envelope.sample_count, Some(expected_sample_count), "{name}");
        assert_eq!(
            envelope.first_sequence,
            frames[0]["sequence"].as_u64(),
            "{name}"
        );
        assert_eq!(
            envelope.last_sequence,
            frames.last().unwrap()["sequence"].as_u64(),
            "{name}"
        );

        let expected_format = &frames[0]["audio_sample_format"];
        match envelope.audio_sample_format {
            None => assert!(expected_format.is_null(), "{name}: format missing"),
            Some(format) => {
                assert_eq!(
                    Some(u64::from(format.bits_per_sample)),
                    expected_format["bits_per_sample"].as_u64()
                );
                assert_eq!(
                    Some(u64::from(format.gain_shift_bits)),
                    expected_format["gain_shift_bits"].as_u64()
                );
                assert_eq!(
                    Some(format.tpdf_dither()),
                    expected_format["tpdf_dither"].as_bool()
                );
            }
        }
        let expected_codec = if expected_format["bits_per_sample"].as_u64() == Some(24) {
            "binary_mmb3_pcm24le"
        } else {
            "binary_mmb3_pcm16le"
        };
        assert_eq!(envelope.payload_codec, expected_codec, "{name}");

        let expected_fix = frames
            .iter()
            .map(|frame| &frame["position_fix"])
            .find(|fix| !fix.is_null());
        let node = extract_binary_node_json(&payload).expect("node json");
        let node_fix = node["metadata"].get(REPORTED_POSITION_FIX_METADATA_KEY);
        match expected_fix {
            None => {
                assert!(envelope.reported_position_fix.is_none(), "{name}");
                assert!(
                    node_fix.is_none(),
                    "{name}: absent section adds no metadata"
                );
            }
            Some(expected_fix) => {
                let decoded = envelope
                    .reported_position_fix
                    .expect("position fix")
                    .to_json();
                assert_json_numbers_match(&decoded, expected_fix, name);
                assert_json_numbers_match(node_fix.expect("node metadata fix"), expected_fix, name);
            }
        }

        // The diagnostics JSON walk still skips the new sections cleanly.
        let timing = extract_binary_first_frame_timing_json(&payload).expect("timing json");
        assert_eq!(
            timing["sequence"].as_u64(),
            frames[0]["sequence"].as_u64(),
            "{name}"
        );
    }
}

#[test]
fn legacy_case_node_json_is_unchanged_by_the_section_walk() {
    let case = fixture_cases()
        .into_iter()
        .find(|case| case["name"] == "legacy_pcm16_no_sections")
        .unwrap();
    let payload = hex_bytes(case["payload_hex"].as_str().unwrap());
    let node = extract_binary_node_json(&payload).expect("node json");
    let metadata_keys: Vec<&str> = node["metadata"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect();
    assert!(!metadata_keys.contains(&REPORTED_POSITION_FIX_METADATA_KEY));
}
