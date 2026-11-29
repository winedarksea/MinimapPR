//! Tests for `short_block_excess_decision`: the shared fixture
//! `tests/fixtures/impulse_detector_family_cases.json` (Python reference:
//! `tests/impulse_detector_family_cases.py`) and the warm-up seeding fix.

use super::*;
use crate::stage1::noise_floor_relative_trigger::{NoiseFloorRelativeTrigger, RelativeTriggerConfig};
use serde_json::Value;

const IMPULSE_DETECTOR_FAMILY_CASES_JSON: &str =
    include_str!("../../../tests/fixtures/impulse_detector_family_cases.json");
const RELATIVE_TOLERANCE: f64 = 1e-9;

fn cases_of_kind(kind: &str) -> Vec<Value> {
    let document: Value = serde_json::from_str(IMPULSE_DETECTOR_FAMILY_CASES_JSON).unwrap();
    let cases: Vec<Value> = document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["kind"] == kind)
        .cloned()
        .collect();
    assert!(!cases.is_empty(), "no {kind} cases in the shared fixture");
    cases
}

fn assert_close(actual: f64, expected: f64, label: &str) {
    let tolerance = RELATIVE_TOLERANCE * expected.abs().max(1e-12);
    assert!((actual - expected).abs() <= tolerance, "{label}: {actual} vs {expected}");
}

fn config_of(case: &Value) -> RelativeTriggerConfig {
    let config = &case["config"];
    RelativeTriggerConfig {
        snr_db: config["snr_db"].as_f64().unwrap(),
        rise_seconds: config["rise_seconds"].as_f64().unwrap(),
        fall_seconds: config["fall_seconds"].as_f64().unwrap(),
        warmup_seconds: config["warmup_seconds"].as_f64().unwrap(),
        minimum_rms: config["minimum_rms"].as_f64().unwrap(),
        fluctuation_multiplier: config["fluctuation_multiplier"].as_f64().unwrap(),
    }
}

#[test]
fn decision_sequences_match_the_python_reference() {
    for (case_index, case) in cases_of_kind("decision_sequence").iter().enumerate() {
        let mut trigger = NoiseFloorRelativeTrigger::new(config_of(case));
        let frames = case["frames"].as_array().unwrap();
        let expected_steps = case["expected_steps"].as_array().unwrap();
        for (step, (frame, expected)) in frames.iter().zip(expected_steps).enumerate() {
            let label = format!("case {case_index} step {step}");
            let node = frame[0].as_str().unwrap();
            let block_rms = frame[2].as_f64().unwrap_or(f64::NAN);
            let observation = trigger.observe_with_decision(
                node,
                frame[1].as_f64().unwrap(),
                frame[3].as_f64().unwrap(),
                Some(block_rms),
            );
            let Some(observation) = observation else {
                assert!(expected.is_null(), "{label}: ignored frame expected {expected}");
                continue;
            };
            assert_eq!(observation.frame_triggered, expected[0].as_bool().unwrap(), "{label}");
            match observation.short_block {
                None => assert!(expected[1].is_null(), "{label}"),
                Some(decision) => {
                    assert_eq!(decision.fired, expected[1].as_bool().unwrap(), "{label}");
                    assert_close(decision.required_excess_db, expected[2].as_f64().unwrap(), &label);
                }
            }
            assert_close(trigger.floor_rms(node).unwrap(), expected[3].as_f64().unwrap(), &label);
        }
    }
}

#[test]
fn onset_offsets_match_the_python_reference() {
    for case in cases_of_kind("onset_offset") {
        let channels: Vec<Vec<f32>> = case["channels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|channel| channel.as_array().unwrap().iter().map(|sample| sample.as_f64().unwrap() as f32).collect())
            .collect();
        let offset = short_block_onset_offset_seconds(
            &channels,
            case["sample_rate_hz"].as_f64().unwrap(),
            case["block_samples"].as_u64().unwrap() as usize,
            case["level_rms"].as_f64().unwrap(),
        );
        assert_eq!(offset, case["expected_onset_offset_seconds"].as_f64());
    }
}

#[test]
fn onset_is_none_for_an_empty_frame_and_the_loudest_block_when_nothing_reaches_the_level() {
    assert_eq!(short_block_onset_offset_seconds::<Vec<f32>>(&[], 16_000.0, 80, 1.0), None);
    let mut channel = vec![0.0_f32; 200];
    channel[150] = 1.0;
    // Blocks [0,80), [80,160) and the tail [120,200): the loudest is [80,160).
    assert_eq!(short_block_onset_offset_seconds(&[channel], 1_000.0, 80, 10.0), Some(0.08));
}

#[test]
fn bootstrapped_smoothing_is_a_running_mean_until_the_one_pole_constant_takes_over() {
    let frame_seconds = 0.02;
    assert_close(bootstrapped_excess_smoothing(frame_seconds, 20.0, frame_seconds), 1.0, "first frame");
    assert_close(bootstrapped_excess_smoothing(frame_seconds, 20.0, 10.0 * frame_seconds), 0.1, "tenth frame");
    let long_after = bootstrapped_excess_smoothing(frame_seconds, 20.0, 100.0);
    assert_close(long_after, one_pole_smoothing(frame_seconds, 20.0), "converged");
    assert_close(bootstrapped_excess_smoothing(frame_seconds, 20.0, 0.0), one_pole_smoothing(frame_seconds, 20.0), "unfed");
}

/// Rain-like block fluctuation from the first frame: before the seeding fix
/// the block allowance started at 0 dB and crept up on a 20 s constant, so
/// clicks right after the 1 s warm-up met a bare `snr_db` bar and fired.
#[test]
fn warm_up_seeding_keeps_startup_clicks_below_the_block_bar_and_still_admits_a_chip() {
    let frame_seconds = 0.02;
    let floor_rms = 1e-4;
    let mut trigger = NoiseFloorRelativeTrigger::new(RelativeTriggerConfig::default());
    let mut seed = 7_u32;
    let mut fired_in_first_ten_seconds = 0;
    for _ in 0..500 {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // Clicks 3-9 dB over the frame level in every block peak.
        let click_db = 3.0 + 6.0 * f64::from(seed >> 8) / f64::from(1_u32 << 24);
        let observation = trigger
            .observe_with_decision("n", floor_rms, frame_seconds, Some(floor_rms * rms_from_db(click_db)))
            .unwrap();
        fired_in_first_ten_seconds += usize::from(observation.short_block_fired());
    }
    assert_eq!(fired_in_first_ten_seconds, 0);
    let chip = trigger
        .observe_with_decision("n", floor_rms * 1.2, frame_seconds, Some(floor_rms * rms_from_db(25.0)))
        .unwrap();
    assert!(chip.short_block_fired() && !chip.frame_triggered);
}
