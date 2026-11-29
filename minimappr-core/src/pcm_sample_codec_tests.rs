use super::*;

const FIXTURE_JSON: &str = include_str!("../../tests/fixtures/pcm_sample_codec_cases.json");

fn fixture() -> serde_json::Value {
    serde_json::from_str(FIXTURE_JSON).expect("pcm codec fixture parses")
}

fn hex_bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).unwrap())
        .collect()
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn floats(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_f64().unwrap())
        .collect()
}

fn quantization(value: &serde_json::Value) -> PcmQuantization {
    match value["kind"].as_str().unwrap() {
        "round" => PcmQuantization::Round,
        "tpdf_dither" => PcmQuantization::TpdfDither {
            seed: value["seed"].as_u64().unwrap() as u32,
            first_sample_index: value["first_sample_index"].as_u64().unwrap(),
        },
        other => panic!("unknown quantization {other}"),
    }
}

#[test]
fn encode_cases_match_the_shared_fixture() {
    for case in fixture()["encode_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let encoding =
            PcmSampleEncoding::from_wire_name(case["encoding"].as_str().unwrap()).unwrap();
        let samples: Vec<f32> = floats(&case["input_samples"])
            .into_iter()
            .map(|value| value as f32)
            .collect();
        let bytes = encode_pcm_samples(&samples, encoding, quantization(&case["quantization"]));
        assert_eq!(
            to_hex(&bytes),
            case["expected_hex"].as_str().unwrap(),
            "{name}"
        );
        let decoded = decode_pcm_samples(&bytes, encoding).unwrap();
        let expected = floats(&case["expected_decoded"]);
        assert_eq!(decoded.len(), expected.len(), "{name}");
        for (got, want) in decoded.iter().zip(expected) {
            assert_eq!(*got as f64, want, "{name}");
        }
    }
}

#[test]
fn dither_cases_match_the_shared_fixture() {
    for case in fixture()["dither_cases"].as_array().unwrap() {
        let seed = case["seed"].as_u64().unwrap() as u32;
        let first = case["first_sample_index"].as_u64().unwrap();
        for (offset, want) in floats(&case["expected_dither_lsb"]).into_iter().enumerate() {
            // serde_json's default float parse is not round-trip exact (the
            // encode cases pin bytes exactly); 1e-15 LSB is far below that.
            assert!((tpdf_dither_lsb(seed, first + offset as u64) - want).abs() < 1e-15);
        }
    }
}

#[test]
fn decode_cases_match_the_shared_fixture() {
    let document = fixture();
    for case in document["decode_cases"].as_array().unwrap() {
        let encoding =
            PcmSampleEncoding::from_wire_name(case["encoding"].as_str().unwrap()).unwrap();
        let decoded =
            decode_pcm_samples(&hex_bytes(case["hex"].as_str().unwrap()), encoding).unwrap();
        let expected = floats(&case["expected_decoded"]);
        let decoded: Vec<f64> = decoded.into_iter().map(f64::from).collect();
        assert_eq!(decoded, expected, "{}", case["name"]);
    }
    for case in document["misaligned_decode_cases"].as_array().unwrap() {
        let encoding =
            PcmSampleEncoding::from_wire_name(case["encoding"].as_str().unwrap()).unwrap();
        assert!(matches!(
            decode_pcm_samples(&hex_bytes(case["hex"].as_str().unwrap()), encoding),
            Err(PcmSampleCodecError::MisalignedLength { .. })
        ));
    }
}

#[test]
fn non_finite_samples_encode_as_zero() {
    let bytes = encode_pcm_samples(
        &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        PcmSampleEncoding::Pcm16Le,
        PcmQuantization::Round,
    );
    assert_eq!(bytes, vec![0; 6]);
}

#[test]
fn tpdf_dither_is_triangular_with_zero_mean() {
    let count = 200_000_u64;
    let draws: Vec<f64> = (0..count).map(|index| tpdf_dither_lsb(99, index)).collect();
    let mean = draws.iter().sum::<f64>() / count as f64;
    let variance = draws.iter().map(|value| value * value).sum::<f64>() / count as f64;
    assert!(draws.iter().all(|value| value.abs() < 1.0));
    assert!(mean.abs() < 0.01, "mean {mean}");
    // Triangular on (-1, 1): variance 1/6.
    assert!((variance - 1.0 / 6.0).abs() < 0.005, "variance {variance}");
}

#[test]
fn dithered_requantisation_keeps_a_sub_lsb_tone_that_rounding_erases() {
    // A 0.4 LSB tone rounds to silence; dither keeps it in the average.
    let amplitude_lsb = 0.4_f64;
    let samples: Vec<f32> = (0..48_000)
        .map(|index| {
            (amplitude_lsb / 32_768.0 * (2.0 * std::f64::consts::PI * index as f64 / 48.0).sin())
                as f32
        })
        .collect();
    let rounded = encode_pcm_samples(&samples, PcmSampleEncoding::Pcm16Le, PcmQuantization::Round);
    assert!(rounded.iter().all(|byte| *byte == 0));
    let dithered = encode_pcm_samples(
        &samples,
        PcmSampleEncoding::Pcm16Le,
        PcmQuantization::TpdfDither {
            seed: 1,
            first_sample_index: 0,
        },
    );
    let decoded = decode_pcm_samples(&dithered, PcmSampleEncoding::Pcm16Le).unwrap();
    let correlation: f64 = decoded
        .iter()
        .zip(samples.iter())
        .map(|(got, reference)| *got as f64 * *reference as f64)
        .sum::<f64>()
        / samples
            .iter()
            .map(|value| (*value as f64).powi(2))
            .sum::<f64>();
    assert!(
        (correlation - 1.0).abs() < 0.1,
        "dithered gain {correlation}"
    );
}

#[test]
fn interleaving_is_frame_major_and_truncates_to_the_shortest_channel() {
    let bytes = encode_interleaved_channels(
        &[vec![0.5, 0.25, 0.125], vec![-0.5, -0.25]],
        PcmSampleEncoding::Pcm24Le,
        PcmQuantization::Round,
    )
    .unwrap();
    let decoded = decode_pcm_samples(&bytes, PcmSampleEncoding::Pcm24Le).unwrap();
    assert_eq!(decoded, vec![0.5, -0.5, 0.25, -0.25]);
    assert!(
        encode_interleaved_channels(&[], PcmSampleEncoding::F32Le, PcmQuantization::Round)
            .is_none()
    );
}

#[test]
fn wire_names_round_trip() {
    for encoding in [
        PcmSampleEncoding::F32Le,
        PcmSampleEncoding::Pcm16Le,
        PcmSampleEncoding::Pcm24Le,
    ] {
        assert_eq!(
            PcmSampleEncoding::from_wire_name(encoding.wire_name()),
            Ok(encoding)
        );
    }
    assert!(PcmSampleEncoding::from_wire_name("pcm8").is_err());
}
