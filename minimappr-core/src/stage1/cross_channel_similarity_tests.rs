//! Parity with the Python reference on
//! `tests/fixtures/cross_channel_similarity_parity_cases.json`.

use super::*;
use base64::Engine as _;
use serde::Deserialize;

const FIXTURE: &str =
    include_str!("../../../tests/fixtures/cross_channel_similarity_parity_cases.json");
const PCM16_FULL_SCALE: f32 = 32768.0;
const SCORE_TOLERANCE: f64 = 1.0e-9;

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<Case>,
    window_cases: Vec<WindowCase>,
}

#[derive(Deserialize)]
struct WindowCase {
    name: String,
    sample_rate_hz: f64,
    loud_start: usize,
    loud_end: usize,
    hold_seconds: f64,
    pcm16le_b64_by_channel: Vec<String>,
    expected_start: usize,
    expected_end: usize,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    sample_rate_hz: f64,
    sensor_offsets_m: Vec<[f64; 3]>,
    pcm16le_b64_by_channel: Vec<String>,
    expected: Expected,
}

#[derive(Deserialize)]
struct Expected {
    same_sound: bool,
    live_channel_count: usize,
    band_scores: [Option<f64>; SIMILARITY_BAND_COUNT],
    band_thresholds: [f64; SIMILARITY_BAND_COUNT],
}

fn decoded(pcm16le_b64_by_channel: &[String]) -> Vec<Vec<f32>> {
    pcm16le_b64_by_channel
        .iter()
        .map(|text| {
            base64::engine::general_purpose::STANDARD
                .decode(text)
                .expect("base64 pcm")
                .chunks_exact(2)
                .map(|bytes| f32::from(i16::from_le_bytes([bytes[0], bytes[1]])) / PCM16_FULL_SCALE)
                .collect()
        })
        .collect()
}

#[test]
fn rust_reproduces_the_python_decisions_and_scores() {
    let fixture: Fixture = serde_json::from_str(FIXTURE).expect("parity fixture");
    let mut similarity = CrossChannelSimilarity::new();
    assert!(!fixture.cases.is_empty());
    for case in &fixture.cases {
        let decision =
            similarity.decide_same_sound(&decoded(&case.pcm16le_b64_by_channel), case.sample_rate_hz, &case.sensor_offsets_m);
        assert_eq!(decision.same_sound, case.expected.same_sound, "{}", case.name);
        assert_eq!(decision.live_channel_count, case.expected.live_channel_count, "{}", case.name);
        assert_eq!(decision.band_thresholds, case.expected.band_thresholds, "{}", case.name);
        for (score, expected) in decision.band_scores.iter().zip(case.expected.band_scores) {
            match (score, expected) {
                (Some(score), Some(expected)) => assert!(
                    (score - expected).abs() <= SCORE_TOLERANCE,
                    "{}: {score} vs {expected}",
                    case.name
                ),
                (score, expected) => assert_eq!(*score, expected, "{}", case.name),
            }
        }
    }
}

#[test]
fn rust_places_the_scored_window_where_python_does() {
    let fixture: Fixture = serde_json::from_str(FIXTURE).expect("parity fixture");
    assert!(!fixture.window_cases.is_empty());
    for case in &fixture.window_cases {
        let bounds = similarity_window_bounds(
            &decoded(&case.pcm16le_b64_by_channel),
            case.sample_rate_hz,
            case.loud_start..case.loud_end,
            case.hold_seconds,
        );
        assert_eq!(bounds, case.expected_start..case.expected_end, "{}", case.name);
    }
}

/// `cargo test --release -p minimappr-core similarity_cost -- --ignored --nocapture`
#[test]
#[ignore = "timing report"]
fn similarity_cost_report() {
    let mut similarity = CrossChannelSimilarity::new();
    for (channel_count, spacing_m) in [(4_usize, 0.05_f64), (4, 6.0), (8, 6.0)] {
        let positions: Vec<[f64; 3]> =
            (0..channel_count).map(|index| [spacing_m * index as f64 / channel_count as f64, 0.0, 0.0]).collect();
        let window: Vec<Vec<f32>> = (0..channel_count)
            .map(|channel| (0..3840).map(|n| ((n * (channel + 7) * 31) % 97) as f32 / 97.0).collect())
            .collect();
        let started = std::time::Instant::now();
        for _ in 0..200 {
            std::hint::black_box(similarity.decide_same_sound(&window, 48_000.0, &positions));
        }
        println!("{channel_count} mics @ {spacing_m} m: {:?} per check", started.elapsed() / 200);
    }
}
