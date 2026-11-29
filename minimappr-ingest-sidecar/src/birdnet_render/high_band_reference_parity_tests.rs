//! Shared fixture `tests/fixtures/classifier_high_band_reference_parity_cases.json`
//! (Python twin: `tests/test_classifier_high_band_reference_parity.py`),
//! plus physics checks of the reference-mic high band on the Sirith tetra.

use super::high_band_reference::{render_unsteered_band_split_f32, UnsteeredBandSplitRenderConfig};
use super::*;
use serde_json::Value;

const CLASSIFIER_HIGH_BAND_REFERENCE_CASES_JSON: &str =
    include_str!("../../../tests/fixtures/classifier_high_band_reference_parity_cases.json");
/// Tighter than contract §5 (1e-3 RMS); f32 lands ~1e-6 on these inputs.
const RUST_FIXTURE_RMS_TOLERANCE: f64 = 1e-4;

fn f32_rows(value: &Value) -> Vec<Vec<f32>> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        })
        .collect()
}

fn xyz(value: &Value) -> [f32; 3] {
    let coords: Vec<f32> = value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    [coords[0], coords[1], coords[2]]
}

#[test]
fn renders_match_shared_python_fixture() {
    let fixture: Value = serde_json::from_str(CLASSIFIER_HIGH_BAND_REFERENCE_CASES_JSON).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 5);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let channels = f32_rows(&case["channels"]);
        let mic_positions: Vec<[f32; 3]> = case["mic_positions_m"]
            .as_array()
            .unwrap()
            .iter()
            .map(xyz)
            .collect();
        let sample_rate_hz = case["sample_rate_hz"].as_u64().unwrap() as u32;
        let sound_speed_mps = case["sound_speed_mps"].as_f64().unwrap() as f32;
        let (samples, reference_index) = match case["kind"].as_str().unwrap() {
            "steered" => {
                let source = ClassifierHighBandSource::from_reference_mic_enabled(
                    case["high_band_reference_mic_enabled"].as_bool().unwrap(),
                );
                let config = BandSplitRenderConfig {
                    sound_speed_mps,
                    ..Default::default()
                };
                let out = render_band_split_f32_with_high_band_source(
                    &channels,
                    xyz(&case["steer_position_m"]),
                    &mic_positions,
                    sample_rate_hz,
                    config,
                    source,
                );
                (out.samples, out.high_band_reference_channel)
            }
            "unsteered" => {
                let config = UnsteeredBandSplitRenderConfig {
                    sound_speed_mps,
                    ..Default::default()
                };
                let out = render_unsteered_band_split_f32(
                    &channels,
                    &mic_positions,
                    sample_rate_hz,
                    config,
                );
                (out.samples, Some(out.reference_channel_index))
            }
            other => panic!("unknown case kind {other}"),
        };
        let expected: Vec<f64> = case["expected_samples"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(samples.len(), expected.len(), "{name}");
        let rms_error = (samples
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (*a as f64 - b).powi(2))
            .sum::<f64>()
            / expected.len() as f64)
            .sqrt();
        assert!(
            rms_error <= RUST_FIXTURE_RMS_TOLERANCE,
            "{name}: RMS error {rms_error}"
        );
        let expected_reference = case["expected_reference_channel_index"]
            .as_u64()
            .map(|v| v as usize);
        assert_eq!(reference_index, expected_reference, "{name}");
    }
}

const SIRITH: [[f32; 3]; 4] = [
    [0.0, 0.050, 0.0],
    [0.0433, 0.025, 0.0],
    [0.0, 0.0, 0.0],
    [0.02165, 0.025, 0.04082],
];

fn point_source_tone(src: [f32; 3], f0: f32, sr: u32, n: usize) -> Vec<Vec<f32>> {
    let c = 343.2_f32;
    SIRITH
        .iter()
        .map(|mic| {
            let d =
                ((src[0] - mic[0]).powi(2) + (src[1] - mic[1]).powi(2) + (src[2] - mic[2]).powi(2))
                    .sqrt();
            (0..n)
                .map(|i| {
                    let t = i as f32 / sr as f32 - d / c;
                    0.2 * (2.0 * std::f32::consts::PI * f0 * t).sin()
                })
                .collect()
        })
        .collect()
}

#[test]
fn high_band_reference_mic_keeps_tone_the_channel_mean_combs() {
    // 5 kHz (above the ~3.3 kHz alias cutoff) from near-endfire along +y,
    // where mic0 leads mic2 by the full 50 mm: the mean loses most of it.
    let sr = 16_000u32;
    let n = 8000usize;
    let src = [0.0_f32, 6.0, 0.0];
    let channels = point_source_tone(src, 5000.0, sr, n);
    let config = BandSplitRenderConfig {
        sound_speed_mps: 343.2,
        ..Default::default()
    };
    let reference = render_band_split_f32_with_high_band_source(
        &channels,
        src,
        &SIRITH,
        sr,
        config,
        ClassifierHighBandSource::ReferenceMicrophone,
    );
    let mean = render_band_split_f32_with_high_band_source(
        &channels,
        src,
        &SIRITH,
        sr,
        config,
        ClassifierHighBandSource::ChannelMean,
    );
    assert_eq!(reference.high_band_reference_channel, Some(0));
    assert_eq!(mean.high_band_reference_channel, None);
    let rms = |x: &[f32]| (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
    let reference_rms = rms(&reference.samples[1000..7000]);
    let mean_rms = rms(&mean.samples[1000..7000]);
    // 0.2-amplitude sine → RMS ≈ 0.1414 when one mic is passed through.
    assert!(
        (reference_rms - 0.1414).abs() < 0.003,
        "reference {reference_rms}"
    );
    assert!(mean_rms < 0.7 * reference_rms, "mean {mean_rms}");
}

#[test]
fn default_render_uses_channel_mean_and_flag_selects_reference_mic() {
    let channels: Vec<Vec<f32>> = (0..4).map(|_| vec![0.01_f32; 256]).collect();
    let out = render_band_split_pcm16le(
        &channels,
        [0.0, -5.0, 0.0],
        &SIRITH,
        16_000,
        BandSplitRenderConfig::default(),
    );
    assert_eq!(out.high_band_reference_channel, None);
    let flagged = render_band_split_pcm16le_with_high_band_source(
        &channels,
        [0.0, -5.0, 0.0],
        &SIRITH,
        16_000,
        BandSplitRenderConfig::default(),
        ClassifierHighBandSource::from_reference_mic_enabled(true),
    );
    // mic2 at the origin is nearest to (0, -5, 0).
    assert_eq!(flagged.high_band_reference_channel, Some(2));
}
