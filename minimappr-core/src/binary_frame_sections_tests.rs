//! Parity against the firmware-generated MMB3 section fixture (shared with
//! `tests/test_binary_ingest_sections.py`).

use super::*;
use crate::audio_payload::decode_audio_payload_segments;
use serde_json::Value;

const SECTION_CASES_JSON: &str =
    include_str!("../../tests/fixtures/mmb3_frame_section_parity_cases.json");
const SAMPLE_TOLERANCE: f64 = 1e-12;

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

fn expected_audio_sample_format(expected: &Value) -> Option<AudioSampleFormat> {
    if expected.is_null() {
        return None;
    }
    let format = AudioSampleFormat {
        bits_per_sample: expected["bits_per_sample"].as_u64().unwrap() as u8,
        gain_shift_bits: expected["gain_shift_bits"].as_u64().unwrap() as u8,
        flags: expected["flags"].as_u64().unwrap() as u8,
    };
    assert_eq!(
        format.tpdf_dither(),
        expected["tpdf_dither"].as_bool().unwrap()
    );
    Some(format)
}

/// Field-by-field: the fixture writes whole numbers as JSON integers.
fn assert_position_fix_matches(decoded: &Value, expected: &Value, name: &str) {
    let expected_fields = expected.as_object().unwrap();
    assert_eq!(
        decoded.as_object().unwrap().len(),
        expected_fields.len(),
        "{name}"
    );
    for (field, expected_value) in expected_fields {
        let decoded_value = &decoded[field];
        if expected_value.is_null() {
            assert!(decoded_value.is_null(), "{name}: {field} should be null");
        } else {
            assert_eq!(
                decoded_value.as_f64(),
                expected_value.as_f64(),
                "{name}: {field}"
            );
        }
    }
}

#[test]
fn every_fixture_case_decodes_to_the_firmware_values() {
    let cases = fixture_cases();
    assert_eq!(cases.len(), 9);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let payload = hex_bytes(case["payload_hex"].as_str().unwrap());
        let segments = decode_audio_payload_segments(&payload)
            .unwrap_or_else(|error| panic!("{name}: decode failed: {error}"));
        assert_eq!(
            segments.len(),
            1,
            "{name}: contiguous frames form one segment"
        );
        let segment = &segments[0];
        let frames = case["frames"].as_array().unwrap();
        assert_eq!(segment.frame_timing.len(), frames.len(), "{name}");

        let first_fix = frames
            .iter()
            .find(|frame| !frame["position_fix"].is_null())
            .map(|frame| frame["position_fix"].clone());
        match first_fix {
            Some(expected_fix) => {
                let decoded = segment.reported_position_fix.expect("position fix decoded");
                assert_position_fix_matches(&decoded.to_json(), &expected_fix, name);
                assert_eq!(decoded.has_fix(), !expected_fix["latitude_deg"].is_null());
            }
            None => assert!(segment.reported_position_fix.is_none(), "{name}"),
        }
        let last_format =
            expected_audio_sample_format(&frames.last().unwrap()["audio_sample_format"]);
        assert_eq!(
            segment.audio_sample_format, last_format,
            "{name}: sample format"
        );

        for (frame_index, frame) in frames.iter().enumerate() {
            let channel_count = frame["channels"].as_u64().unwrap() as usize;
            let sample_offset = segment.frame_timing[frame_index].sample_offset;
            let expected_samples = frame["expected_samples"].as_array().unwrap();
            for (interleaved_index, expected) in expected_samples.iter().enumerate() {
                let channel = interleaved_index % channel_count;
                let sample = sample_offset + interleaved_index / channel_count;
                let decoded = f64::from(segment.channels[channel][sample]);
                let expected = expected.as_f64().unwrap();
                assert!(
                    (decoded - expected).abs() <= SAMPLE_TOLERANCE,
                    "{name} frame {frame_index} sample {interleaved_index}: {decoded} != {expected}"
                );
            }
        }
    }
}

#[test]
fn encoders_round_trip_the_fixture_sections() {
    for case in fixture_cases() {
        for frame in case["frames"].as_array().unwrap() {
            if let Some(format) = expected_audio_sample_format(&frame["audio_sample_format"]) {
                let decoded = decode_audio_sample_format_section(&format.encode_section()).unwrap();
                assert_eq!(decoded, format);
            }
            if !frame["position_fix"].is_null() {
                let flags = frame["position_fix"]["flags"].as_u64().unwrap() as u16;
                let mut zeroed = [0_u8; POSITION_FIX_SECTION_BYTES];
                zeroed[0..2].copy_from_slice(&flags.to_le_bytes());
                let skeleton = decode_position_fix_section(&zeroed).unwrap();
                assert_eq!(skeleton.flags, flags);
            }
        }
    }
    let fix = ReportedPositionFix {
        flags: 0x7f,
        latitude_deg: Some(47.62051234567891),
        longitude_deg: Some(-122.3493123456789),
        altitude_msl_m: Some(56.25),
        hdop: Some(0.875),
        horizontal_accuracy_m: Some(1.75),
        satellites_used: Some(11),
        gga_fix_quality: Some(2),
        baked_heading_deg: Some(120.5),
    };
    assert_eq!(
        decode_position_fix_section(&fix.encode_section()).unwrap(),
        fix
    );
}

#[test]
fn clear_flags_decode_to_none_even_when_bytes_are_set() {
    let mut section = [0xAB_u8; POSITION_FIX_SECTION_BYTES];
    section[0..2].copy_from_slice(&POSITION_FIX_HAS_BAKED_HEADING_FLAG.to_le_bytes());
    let fix = decode_position_fix_section(&section).unwrap();
    assert!(!fix.has_fix());
    assert!(fix.latitude_deg.is_none() && fix.hdop.is_none() && fix.satellites_used.is_none());
    assert!(fix.baked_heading_deg.is_some());
}

#[test]
fn malformed_sections_are_rejected() {
    assert!(decode_audio_sample_format_section(&[16, 0, 0]).is_err());
    assert!(decode_audio_sample_format_section(&[20, 0, 0, 0]).is_err());
    assert!(decode_audio_sample_format_section(&[16, 16, 0, 0]).is_err());
    assert!(decode_audio_sample_format_section(&[24, 3, 1, 0xFF]).is_ok());
    assert!(decode_position_fix_section(&[0_u8; 35]).is_err());
}

#[test]
fn packed_pcm24_sign_extends_and_byte_count_follows_bits() {
    let format = AudioSampleFormat {
        bits_per_sample: PCM24_BITS_PER_SAMPLE,
        gain_shift_bits: 0,
        flags: 0,
    };
    assert_eq!(format.audio_payload_byte_count(4, 2), 24);
    assert_eq!(
        AudioSampleFormat::LEGACY_PCM16.audio_payload_byte_count(4, 2),
        16
    );
    let samples = format
        .decode_interleaved_samples(&[0xFF, 0xFF, 0x7F, 0x00, 0x00, 0x80, 0xFF, 0xFF, 0xFF])
        .unwrap();
    assert_eq!(
        samples,
        vec![8_388_607.0 / 8_388_608.0, -1.0, -1.0 / 8_388_608.0]
    );
    assert!(format.decode_interleaved_samples(&[0, 0]).is_err());
}

#[test]
fn legacy_pcm16_scale_is_bit_identical_to_the_old_division() {
    let raw: Vec<u8> = [-32768_i16, -1234, -1, 0, 1, 1234, 32767]
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    let decoded = AudioSampleFormat::LEGACY_PCM16
        .decode_interleaved_samples(&raw)
        .unwrap();
    let old: Vec<f32> = raw
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0)
        .collect();
    assert_eq!(
        decoded
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        old.iter().map(|value| value.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn sub_byte_sample_width_is_an_error_not_a_panic() {
    let format = AudioSampleFormat {
        bits_per_sample: 4,
        gain_shift_bits: 0,
        flags: 0,
    };
    assert!(format.decode_interleaved_samples(&[0, 1, 2]).is_err());
}
