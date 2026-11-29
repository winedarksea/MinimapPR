use super::*;
use crate::classifier_helper::ClassifierRequest;
use crate::dsp_render_output::classifier_render_sample_encoding::legacy_pcm16le;
use minimappr_core::pcm_sample_codec::{decode_pcm_samples, encode_pcm_samples, PcmQuantization};

const FIXTURE_JSON: &str =
    include_str!("../../tests/fixtures/classifier_helper_sample_encoding_cases.json");

fn fixture() -> serde_json::Value {
    serde_json::from_str(FIXTURE_JSON).expect("sample encoding fixture parses")
}

fn hex_bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).unwrap())
        .collect()
}

#[test]
fn capabilities_query_matches_the_fixture() {
    let document = fixture();
    let request_id = document["capabilities_query"]["request_id"]
        .as_u64()
        .unwrap();
    assert_eq!(
        serde_json::to_value(ClassifierHelperCapabilitiesQuery::new(request_id)).unwrap(),
        document["capabilities_query"]
    );
}

#[test]
fn negotiation_cases_match_the_fixture() {
    let document = fixture();
    let request_id = document["capabilities_query"]["request_id"]
        .as_u64()
        .unwrap();
    let render_samples = [0.25_f32, -0.125, 1.0e-6];
    for case in document["negotiation_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let parsed =
            parse_capabilities_response(request_id, &case["capabilities_response"].to_string());
        if case["expect_error"].as_bool() == Some(true) {
            assert!(parsed.is_err(), "{name}");
            continue;
        }
        let support = parsed.unwrap();
        let render_encoding =
            PcmSampleEncoding::from_wire_name(case["render_encoding"].as_str().unwrap()).unwrap();
        let render_bytes =
            encode_pcm_samples(&render_samples, render_encoding, PcmQuantization::Round);
        let wire =
            classifier_helper_wire_audio(&render_bytes, render_encoding, Some(&support)).unwrap();
        let expected =
            PcmSampleEncoding::from_wire_name(case["expect_wire_encoding"].as_str().unwrap())
                .unwrap();
        assert_eq!(wire.encoding, expected, "{name}");
        if expected == render_encoding {
            assert_eq!(wire.bytes.as_ref(), render_bytes.as_slice(), "{name}");
        } else {
            // Converted bytes are exactly a flag-off render of the same samples.
            assert_eq!(
                wire.bytes.as_ref(),
                legacy_pcm16le(&render_samples).as_slice(),
                "{name}"
            );
        }
    }
}

#[test]
fn a_pcm16le_render_needs_no_capabilities_answer() {
    let bytes = legacy_pcm16le(&[0.5, -0.5]);
    let wire = classifier_helper_wire_audio(&bytes, PcmSampleEncoding::Pcm16Le, None).unwrap();
    assert_eq!(wire.encoding, PcmSampleEncoding::Pcm16Le);
    assert_eq!(wire.bytes.as_ref(), bytes.as_slice());
}

#[test]
fn request_cases_match_the_fixture() {
    for case in fixture()["request_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let encoding =
            PcmSampleEncoding::from_wire_name(case["wire_encoding"].as_str().unwrap()).unwrap();
        let audio = hex_bytes(case["audio_hex"].as_str().unwrap());
        let audio_b64 = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &audio);
        let request = ClassifierRequest::new(
            case["request_id"].as_u64().unwrap(),
            encoding,
            &audio_b64,
            case["sample_rate_hz"].as_u64().unwrap() as u32,
            None,
        );
        assert_eq!(
            serde_json::to_value(&request).unwrap(),
            case["expect_request"],
            "{name}"
        );
        let decoded: Vec<f64> = decode_pcm_samples(&audio, encoding)
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect();
        let expected: Vec<f64> = case["expect_decoded"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        for (got, want) in decoded.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-15, "{name}: {got} vs {want}");
        }
    }
}
