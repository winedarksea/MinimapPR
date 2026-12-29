//! Clock-trust state machine parity with Python (C3): the frame sequences of
//! `tests/fixtures/clock_trust_parity_cases.json` (written by
//! `tests/clock_trust_parity_cases.py` from `BufferTimelineDiscipline`) replayed
//! through the tracker, the buffer timeline corrected as the worker corrects it.

use std::collections::BTreeMap;

use minimappr_core::{
    localization_sensor_entry::NodeTimeQuality, packet_frame_timing::PacketFrameTiming,
    timestamp_step_detector::SampleTimelineMapping,
};
use serde_json::Value;

use super::super::{NodeClockQualityTracker, NodeFrameTimingObservation};
use crate::localization_solve_config::{ClockClassUncertaintySeconds, LocalizationSolveConfig};

const FIXTURE: &str = include_str!("../../tests/fixtures/clock_trust_parity_cases.json");
const NODE: &str = "node-a";
const BOOT: u32 = 3;
const NOW_NS: u128 = 5_000_000_000;
/// Residuals are integer ns on the Python side and f64 seconds here.
const SECONDS_TOLERANCE: f64 = 1.0e-9;

fn number(settings: &Value, key: &str) -> f64 {
    settings[key].as_f64().unwrap_or_else(|| panic!("{key}"))
}

fn config(settings: &Value) -> LocalizationSolveConfig {
    let class_uncertainty: BTreeMap<String, f64> = settings
        ["localization_clock_class_uncertainty_seconds"]
        .as_object()
        .expect("class map")
        .iter()
        .map(|(class, seconds)| (class.clone(), seconds.as_f64().expect("seconds")))
        .collect();
    LocalizationSolveConfig {
        localization_timestamp_step_threshold_seconds: number(settings, "localization_timestamp_step_threshold_seconds"),
        localization_timestamp_step_recovery_holdoff_seconds: number(
            settings,
            "localization_timestamp_step_recovery_holdoff_seconds",
        ),
        localization_cross_node_max_timeline_residual_seconds: number(
            settings,
            "localization_cross_node_max_timeline_residual_seconds",
        ),
        localization_timeline_residual_over_limit_clear_ratio: number(
            settings,
            "localization_timeline_residual_over_limit_clear_ratio",
        ),
        localization_timeline_residual_window_frames: number(settings, "localization_timeline_residual_window_frames")
            as usize,
        localization_timeline_residual_percentile: number(settings, "localization_timeline_residual_percentile"),
        localization_timestamp_step_confirm_frames: number(settings, "localization_timestamp_step_confirm_frames")
            as usize,
        localization_timeline_drift_slew_fraction: number(settings, "localization_timeline_drift_slew_fraction"),
        localization_timeline_step_reanchor_enabled: settings["localization_timeline_step_reanchor_enabled"]
            .as_bool()
            .expect("bool"),
        localization_timeline_rate_fit_enabled: settings["localization_timeline_rate_fit_enabled"]
            .as_bool()
            .expect("bool"),
        localization_clock_class_uncertainty_seconds: ClockClassUncertaintySeconds(class_uncertainty),
        localization_clock_unknown_uncertainty_seconds: number(
            settings,
            "localization_clock_unknown_uncertainty_seconds",
        ),
        ..LocalizationSolveConfig::default()
    }
}

fn assert_optional_seconds(actual: Option<f64>, expected: &Value, what: &str) {
    match (actual, expected.as_f64()) {
        (None, None) => {}
        (Some(actual), Some(expected)) => assert!(
            (actual - expected).abs() <= SECONDS_TOLERANCE,
            "{what}: {actual} vs {expected}"
        ),
        (actual, _) => panic!("{what}: {actual:?} vs {expected}"),
    }
}

#[test]
fn clock_trust_state_matches_the_python_parity_fixture() {
    let fixture: Value = serde_json::from_str(FIXTURE).expect("fixture");
    let sample_rate_hz = fixture["sample_rate_hz"].as_u64().expect("rate") as u32;
    assert_eq!(fixture["time_quality"], "ntp_disciplined");
    for case in fixture["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().expect("name");
        let mut tracker = NodeClockQualityTracker::new(&config(&case["settings"]));
        let mut timeline: Option<SampleTimelineMapping> = None;
        let frames = case["frames"].as_array().expect("frames");
        let expected_frames = case["expected"].as_array().expect("expected");
        assert_eq!(frames.len(), expected_frames.len(), "{name}");
        for (frame_number, (frame, expected)) in frames.iter().zip(expected_frames).enumerate() {
            let what = |field: &str| format!("{name} frame {frame_number} {field}");
            let kind = frame["kind"].as_str().expect("kind");
            let sample_index = frame["sample_index"].as_i64().expect("index");
            let packet_timestamp_ns = i128::from(frame["packet_timestamp_ns"].as_i64().expect("ns"));
            let on_packet_time = kind != "receipt";
            if kind == "restart" {
                timeline = Some(SampleTimelineMapping::nominal(packet_timestamp_ns, sample_index, sample_rate_hz));
            }
            let frame_timing = [PacketFrameTiming {
                sample_offset: 0,
                packet_timestamp_ns: on_packet_time.then_some(packet_timestamp_ns),
                time_quality: NodeTimeQuality::NtpDisciplined,
                reported_clock_holdover: None,
                sequence: None,
                boot_session: Some(BOOT),
                boot_id: None,
            }];
            let buffer_timeline = if on_packet_time { timeline } else { None };
            let corrections = tracker.observe(NodeFrameTimingObservation {
                node_id: NODE,
                frame_timing: &frame_timing,
                segment_start_sample_index: Some(sample_index),
                sample_rate_hz,
                segment_on_packet_time: on_packet_time,
                segment_clock_skew_exceeds_trust: false,
                buffer_timeline,
                buffer_reanchored: kind == "restart",
                now_ns: NOW_NS,
            });
            if let Some(current) = buffer_timeline {
                timeline = Some(corrections.apply_to_mapping(current));
            }
            let assessment = tracker.assessment(NODE);
            assert_optional_seconds(
                tracker.step_penalty_seconds_for_test(NODE),
                &expected["step_penalty_held_seconds"],
                &what("held penalty"),
            );
            assert_eq!(
                assessment.residual_over_hard_limit,
                expected["residual_over_hard_limit"].as_bool().expect("bool"),
                "{}",
                what("gate")
            );
            assert_optional_seconds(
                assessment.timeline_residual_seconds,
                &expected["windowed_residual_seconds"],
                &what("windowed residual"),
            );
            if on_packet_time {
                // The reported penalty is the sigma's step term; the fixture
                // keeps it apart so a receipt-time frame can show it unreported.
                assert_optional_seconds(
                    Some(assessment.timing_uncertainty_seconds),
                    &expected["timing_uncertainty_seconds"],
                    &what("sigma"),
                );
            } else {
                assert!(expected["step_penalty_reported_seconds"].is_null(), "{}", what("reported penalty"));
                assert!(assessment.cross_node_clock_untrusted, "{}", what("untrusted"));
            }
        }
    }
}
