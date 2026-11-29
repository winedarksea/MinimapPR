use super::*;
use serde_json::Value;

const PARITY_FIXTURE_JSON: &str =
    include_str!("../../tests/fixtures/timeline_rate_fit_parity_cases.json");

fn integer(value: &Value) -> i128 {
    i128::from(
        value
            .as_i64()
            .unwrap_or_else(|| panic!("not an integer: {value}")),
    )
}

fn policy_from_json(value: &Value) -> TimelineRateFitPolicy {
    if value.is_null() {
        return TimelineRateFitPolicy::default();
    }
    TimelineRateFitPolicy {
        bucket_duration_ns: integer(&value["bucket_duration_ns"]),
        fit_span_ns: integer(&value["fit_span_ns"]),
        minimum_fit_span_ns: integer(&value["minimum_fit_span_ns"]),
        minimum_bucket_count: value["minimum_bucket_count"].as_u64().unwrap() as usize,
        max_abs_rate_offset_ppb: value["max_abs_rate_offset_ppb"].as_i64().unwrap(),
    }
}

/// (frame number, start sample index, packet timestamp) per the fixture's generator.
fn generated_frames(spec: &Value) -> Vec<(i64, i64, i128)> {
    let sample_rate_hz = spec["sample_rate_hz"].as_u64().unwrap() as u32;
    let frame_samples = spec["frame_samples"].as_i64().unwrap();
    let start_sample_index = spec["start_sample_index"].as_i64().unwrap();
    let start_time_ns = integer(&spec["start_time_ns"]);
    let true_rate_offset_ppb = spec["true_rate_offset_ppb"].as_i64().unwrap();
    let jitter: Vec<i128> = spec["jitter_ns_cycle"]
        .as_array()
        .unwrap()
        .iter()
        .map(integer)
        .collect();
    let lost: Vec<i64> = spec["lost_frames"]
        .as_array()
        .map(|frames| frames.iter().map(|frame| frame.as_i64().unwrap()).collect())
        .unwrap_or_default();
    let late: Vec<(i64, i128)> = spec["late_frames"]
        .as_array()
        .map(|entries| {
            entries
                .iter()
                .map(|entry| {
                    (
                        entry["frame"].as_i64().unwrap(),
                        integer(&entry["extra_ns"]),
                    )
                })
                .collect()
        })
        .unwrap_or_default();
    (0..spec["frame_count"].as_i64().unwrap())
        .filter(|frame| !lost.contains(frame))
        .map(|frame| {
            let delta = frame * frame_samples;
            let late_ns = late
                .iter()
                .find(|(late_frame, _)| *late_frame == frame)
                .map_or(0, |entry| entry.1);
            let packet_timestamp_ns = start_time_ns
                + elapsed_ns_for_sample_delta(delta, sample_rate_hz, true_rate_offset_ppb)
                + jitter[frame as usize % jitter.len()]
                + late_ns;
            (frame, start_sample_index + delta, packet_timestamp_ns)
        })
        .collect()
}

fn outcome_to_json(frame: i64, outcome: TimelineRateFitOutcome) -> Value {
    match outcome {
        TimelineRateFitOutcome::InsufficientSpan => {
            serde_json::json!({"frame": frame, "outcome": "insufficient"})
        }
        TimelineRateFitOutcome::Fitted(mapping) => serde_json::json!({
            "frame": frame,
            "outcome": "fitted",
            "rate_offset_ppb": mapping.rate_offset_ppb,
            "origin_sample_index": mapping.origin_sample_index,
            "origin_time_ns": mapping.origin_time_ns as i64,
        }),
        TimelineRateFitOutcome::RejectedRateOffset { rate_offset_ppb } => serde_json::json!({
            "frame": frame,
            "outcome": "rejected",
            "rate_offset_ppb": rate_offset_ppb,
        }),
    }
}

#[test]
fn fits_match_the_shared_parity_fixture() {
    let fixture: Value = serde_json::from_str(PARITY_FIXTURE_JSON).unwrap();
    for case in fixture["fit_cases"].as_array().unwrap() {
        let spec = &case["frames"];
        let mut fitter = TimelineRateFitter::new(
            policy_from_json(&case["policy"]),
            spec["sample_rate_hz"].as_u64().unwrap() as u32,
        );
        let resets: Vec<i64> = case["reset_before_frames"]
            .as_array()
            .map(|frames| frames.iter().map(|frame| frame.as_i64().unwrap()).collect())
            .unwrap_or_default();
        let mut outcomes = Vec::new();
        for (frame, sample_index, packet_timestamp_ns) in generated_frames(spec) {
            if resets.contains(&frame) {
                fitter.reset();
            }
            if let Some(outcome) = fitter.observe_frame(sample_index, packet_timestamp_ns) {
                outcomes.push(outcome_to_json(frame, outcome));
            }
        }
        assert_eq!(
            Value::Array(outcomes),
            case["expect"],
            "{}",
            case["name"].as_str().unwrap()
        );
    }
}

#[test]
fn mappings_match_the_shared_parity_fixture() {
    let fixture: Value = serde_json::from_str(PARITY_FIXTURE_JSON).unwrap();
    for case in fixture["mapping_cases"].as_array().unwrap() {
        let mapping = SampleTimelineMapping {
            origin_time_ns: integer(&case["origin_time_ns"]),
            origin_sample_index: case["origin_sample_index"].as_i64().unwrap(),
            sample_rate_hz: case["sample_rate_hz"].as_u64().unwrap() as u32,
            rate_offset_ppb: case["rate_offset_ppb"].as_i64().unwrap(),
        };
        assert_eq!(
            mapping.time_at_sample_index_ns(case["sample_index"].as_i64().unwrap()),
            integer(&case["expect_time_ns"]),
            "{case}"
        );
        assert_eq!(
            mapping.sample_index_at_time_ns(integer(&case["time_ns"])),
            case["expect_sample_index"].as_i64().unwrap(),
            "{case}"
        );
    }
}

#[test]
fn a_20_ppm_crystal_is_fitted_within_a_part_per_million_and_tracks_the_packet_clock() {
    let sample_rate_hz = 16_000_u32;
    let frame_samples = 512_i64;
    let true_rate_offset_ppb = 20_000_i64;
    let mut fitter = TimelineRateFitter::new(TimelineRateFitPolicy::default(), sample_rate_hz);
    let mut last_fit = None;
    // 32 ms frames with ±0.9 ms deterministic jitter for 90 s.
    for frame in 0..2_813_i64 {
        let sample_index = frame * frame_samples;
        let jitter_ns = i128::from((frame * 7_919) % 1_801 - 900) * 1_000;
        let packet_timestamp_ns =
            elapsed_ns_for_sample_delta(sample_index, sample_rate_hz, true_rate_offset_ppb)
                + jitter_ns;
        if let Some(TimelineRateFitOutcome::Fitted(mapping)) =
            fitter.observe_frame(sample_index, packet_timestamp_ns)
        {
            last_fit = Some(mapping);
        }
    }
    let mapping = last_fit.expect("a fit after 90 s");
    assert!(
        (mapping.rate_offset_ppb - true_rate_offset_ppb).abs() < 1_000,
        "{mapping:?}"
    );
    let true_time_at_origin_ns = elapsed_ns_for_sample_delta(
        mapping.origin_sample_index,
        sample_rate_hz,
        true_rate_offset_ppb,
    );
    assert!(
        (mapping.origin_time_ns - true_time_at_origin_ns).abs() < 200_000,
        "intercept error {} ns",
        mapping.origin_time_ns - true_time_at_origin_ns
    );
}

#[test]
fn a_late_frame_for_a_closed_bucket_is_ignored() {
    let mut fitter = TimelineRateFitter::new(TimelineRateFitPolicy::default(), 1_000);
    assert_eq!(fitter.observe_frame(0, 0), None);
    assert_eq!(
        fitter.observe_frame(1_000, 1_000_000_000),
        Some(TimelineRateFitOutcome::InsufficientSpan)
    );
    assert_eq!(fitter.observe_frame(500, 500_000_000), None);
}
