//! Tests for `dsp_sustained_narrowband_family`.

use super::*;
use minimappr_core::detector_families::builtin_detector_family_policy;

const SAMPLE_RATE_HZ: u32 = 16_000;
const FRAME_SAMPLES: usize = 320;
const NOISE_RMS: f32 = 1.0e-3;
const FAMILY_GATE_KEY: &str =
    "cluster::a@solve_sample_rate_hz=16000@detector_family=sustained_narrowband";
const NS_PER_SECOND: i128 = 1_000_000_000;

/// Deterministic pseudo-noise (LCG): no rand dependency.
fn noise(sample_index: u64, channel: usize) -> f32 {
    let mut state = sample_index
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407 + channel as u64 * 97);
    state ^= state >> 33;
    state = state.wrapping_mul(0xff51_afd7_ed55_8ccd);
    state ^= state >> 33;
    // Sum of uniforms ~ Gaussian.
    let uniform = |shift: u32| ((state >> shift) & 0xffff) as f32 / 65_535.0 - 0.5;
    NOISE_RMS * 2.0 * (uniform(0) + uniform(16) + uniform(32) + uniform(48))
}

/// Four channels of one frame ending at `frame_end_sample`; a tone sounds in
/// `tone_seconds`.
fn frame(frame_end_sample: u64, tone_seconds: (f64, f64)) -> Vec<Vec<f32>> {
    (0..4)
        .map(|channel| {
            (frame_end_sample - FRAME_SAMPLES as u64..frame_end_sample)
                .map(|sample_index| {
                    let time = sample_index as f64 / f64::from(SAMPLE_RATE_HZ);
                    let tone = if time >= tone_seconds.0 && time < tone_seconds.1 {
                        0.004 * (2.0 * std::f64::consts::PI * 850.0 * time).sin()
                    } else {
                        0.0
                    };
                    noise(sample_index, channel) + tone as f32
                })
                .collect()
        })
        .collect()
}

fn sample_time_ns(sample_index: u64) -> i128 {
    i128::from(sample_index) * NS_PER_SECOND / i128::from(SAMPLE_RATE_HZ)
}

/// Feeds `seconds` of frames for `node_id` (its feed reading exactly the new
/// frame) and returns the calls that closed.
fn run_node(
    state: &mut SustainedNarrowbandFamilyState,
    node_id: &str,
    seconds: f64,
    tone_seconds: (f64, f64),
    skip_seconds: Option<(f64, f64)>,
) -> Vec<SustainedNarrowbandCall> {
    let configuration = SustainedNarrowbandDetectorConfiguration::default();
    let frame_count = (seconds * f64::from(SAMPLE_RATE_HZ)) as u64 / FRAME_SAMPLES as u64;
    let mut calls = Vec::new();
    for frame_number in 1..=frame_count {
        let frame_end_sample = frame_number * FRAME_SAMPLES as u64;
        let time = frame_end_sample as f64 / f64::from(SAMPLE_RATE_HZ);
        if skip_seconds.is_some_and(|(start, end)| time > start && time <= end) {
            continue;
        }
        let audio = frame(frame_end_sample, tone_seconds);
        calls.extend(
            state
                .observe_node_audio(
                    FAMILY_GATE_KEY,
                    node_id,
                    SAMPLE_RATE_HZ,
                    sample_time_ns(frame_end_sample),
                    &configuration,
                    |requested_seconds| {
                        let requested =
                            (requested_seconds * f64::from(SAMPLE_RATE_HZ)).round() as usize;
                        Some(
                            audio
                                .iter()
                                .map(|channel| {
                                    channel[channel.len().saturating_sub(requested)..].to_vec()
                                })
                                .collect(),
                        )
                    },
                )
                .unwrap(),
        );
    }
    calls
}

#[test]
fn a_sustained_call_closes_with_its_span_on_the_buffer_timeline() {
    let mut state = SustainedNarrowbandFamilyState::default();
    let calls = run_node(&mut state, "node-a", 8.0, (3.0, 5.5), None);
    assert_eq!(calls.len(), 1, "{calls:?}");
    let call = &calls[0];
    let start_seconds = call.start_ns as f64 / 1e9;
    let end_seconds = call.end_ns as f64 / 1e9;
    assert!((2.8..=3.1).contains(&start_seconds), "{start_seconds}");
    assert!((5.4..=5.7).contains(&end_seconds), "{end_seconds}");
    assert!(call.band_low_hz <= 850.0 && call.band_high_hz >= 850.0);
    assert!(!state.call_is_open(FAMILY_GATE_KEY));
}

#[test]
fn a_feed_gap_restarts_the_detector_without_breaking_the_timeline() {
    let mut state = SustainedNarrowbandFamilyState::default();
    // A 2 s delivery gap before the call: the call still lands at its time.
    let calls = run_node(&mut state, "node-a", 9.0, (4.0, 6.5), Some((1.5, 3.5)));
    assert_eq!(calls.len(), 1, "{calls:?}");
    let start_seconds = calls[0].start_ns as f64 / 1e9;
    assert!((3.8..=4.1).contains(&start_seconds), "{start_seconds}");
}

fn call(
    node_id: &str,
    start_seconds: f64,
    end_seconds: f64,
    capped: bool,
) -> SustainedNarrowbandCall {
    SustainedNarrowbandCall {
        node_id: node_id.to_string(),
        start_ns: (start_seconds * 1e9) as i128,
        end_ns: (end_seconds * 1e9) as i128,
        band_low_hz: 800.0,
        band_high_hz: 900.0,
        reached_max_open_seconds: capped,
    }
}

#[test]
fn the_same_call_closing_on_another_node_is_one_event() {
    let mut state = SustainedNarrowbandFamilyState::default();
    let window = |_: &str| 0.8;
    assert!(state.admit_call(FAMILY_GATE_KEY, call("node-a", 3.0, 5.5, false), window));
    assert_eq!(
        state
            .take_pending_call(FAMILY_GATE_KEY)
            .map(|pending| pending.node_id),
        Some("node-a".to_string())
    );
    // node-b hears the same howl 0.3 s later (travel time).
    assert!(!state.admit_call(FAMILY_GATE_KEY, call("node-b", 3.3, 5.8, false), window));
    assert!(state.take_pending_call(FAMILY_GATE_KEY).is_none());
    // A new howl after the cooldown is a new event.
    assert!(state.admit_call(FAMILY_GATE_KEY, call("node-b", 7.0, 9.0, false), window));
}

#[test]
fn a_capped_segment_continuation_opens_the_next_solve() {
    let mut state = SustainedNarrowbandFamilyState::default();
    let window = |_: &str| 0.8;
    assert!(state.admit_call(FAMILY_GATE_KEY, call("node-a", 1.0, 5.0, true), window));
    assert!(state.take_pending_call(FAMILY_GATE_KEY).is_some());
    assert!(state.admit_call(FAMILY_GATE_KEY, call("node-a", 4.95, 8.0, false), window));
    assert!(state.take_pending_call(FAMILY_GATE_KEY).is_some());
    // ...but another node's copy of that continuation is still the same event.
    assert!(!state.admit_call(FAMILY_GATE_KEY, call("node-b", 5.2, 8.2, false), window));
}

#[test]
fn a_call_that_lost_its_frame_to_an_earlier_source_does_not_suppress_its_other_copies() {
    let mut state = SustainedNarrowbandFamilyState::default();
    let window = |_: &str| 0.8;
    assert!(state.admit_call(FAMILY_GATE_KEY, call("node-a", 3.0, 5.5, false), window));
    // Broadband (or impulse) won node-a's frame: the call was never solved.
    state.discard_pending_call(FAMILY_GATE_KEY);
    assert!(state.take_pending_call(FAMILY_GATE_KEY).is_none());
    // node-b's close of the same howl is admitted and solves.
    assert!(state.admit_call(FAMILY_GATE_KEY, call("node-b", 3.3, 5.8, false), window));
    assert_eq!(
        state.take_pending_call(FAMILY_GATE_KEY).map(|pending| pending.node_id),
        Some("node-b".to_string())
    );
}

#[test]
fn forget_gate_drops_every_family_entry_under_the_rate_gate_key() {
    let mut state = SustainedNarrowbandFamilyState::default();
    run_node(&mut state, "node-a", 1.0, (10.0, 11.0), None);
    state.admit_call(FAMILY_GATE_KEY, call("node-a", 0.1, 0.9, false), |_| 0.8);
    state.take_pending_call(FAMILY_GATE_KEY);
    state.admit_call(FAMILY_GATE_KEY, call("node-a", 3.1, 3.9, false), |_| 0.8);
    state.forget_gate("cluster::a@solve_sample_rate_hz=16000");
    assert!(state.feeds.is_empty());
    assert!(state.last_admitted_call_by_gate.is_empty());
    assert!(state.pending_call_by_gate.is_empty());
}

fn event_timing(event_span_seconds: f64) -> DerivedEventTiming {
    DerivedEventTiming {
        cross_node_lag_seconds: 0.0,
        event_span_seconds,
        coverage_total_cap_seconds: 1.0,
        lag_bounded: false,
    }
}

const SOLVE_WINDOW_CASES_JSON: &str =
    include_str!("../../tests/fixtures/sustained_narrowband_solve_window_cases.json");

/// Python reads the same fixture (`tests/test_ingest_detector_families.py`).
#[test]
fn solve_windows_match_the_shared_fixture() {
    use minimappr_core::detector_families::{
        detector_family_policy_overrides_from_value, resolve_detector_family_policies,
        DetectorFamilyEnables,
    };
    let fixture: serde_json::Value = serde_json::from_str(SOLVE_WINDOW_CASES_JSON).unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let overrides = detector_family_policy_overrides_from_value(
            &serde_json::json!({ "sustained_narrowband": case["policy_overrides"] }),
        )
        .unwrap();
        let enables = DetectorFamilyEnables {
            sustained_narrowband: true,
            ..DetectorFamilyEnables::default()
        };
        let policies = resolve_detector_family_policies(&overrides, enables).unwrap();
        let fixture_call = SustainedNarrowbandCall {
            start_ns: i128::from(case["span_start_ns"].as_i64().unwrap()),
            end_ns: i128::from(case["span_end_ns"].as_i64().unwrap()),
            ..call("node-a", 0.0, 0.0, false)
        };
        let window = sustained_narrowband_solve_window(
            &fixture_call,
            policies.policy(DetectorFamily::SustainedNarrowband),
            &event_timing(case["event_span_seconds"].as_f64().unwrap()),
            case["node_local_window_seconds"].as_f64().unwrap(),
            case["max_buffer_seconds"].as_f64().unwrap(),
        );
        let expect = &case["expect"];
        assert_eq!(
            window.center_time_ns,
            i128::from(expect["center_time_ns"].as_i64().unwrap()),
            "{name}"
        );
        assert!(
            (window.window_seconds - expect["window_seconds"].as_f64().unwrap()).abs() < 1e-9,
            "{name}: {}",
            window.window_seconds
        );
    }
}

#[test]
fn the_detector_closes_at_the_policy_max_solve_span() {
    let mut policy = builtin_detector_family_policy(DetectorFamily::SustainedNarrowband);
    policy.max_solve_span_seconds = Some(2.5);
    assert_eq!(
        sustained_narrowband_detector_configuration(&policy).max_open_seconds,
        2.5
    );
}
