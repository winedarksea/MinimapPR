//! Shared fixture `tests/fixtures/continuous_source_cadence_cases.json`
//! (Python twin: `tests/test_continuous_source_cadence.py`).

use super::*;
use crate::detector_families::{builtin_detector_family_policy, DetectorFamily};

const CONTINUOUS_SOURCE_CADENCE_CASES_JSON: &str =
    include_str!("../../../tests/fixtures/continuous_source_cadence_cases.json");

#[test]
fn every_fixture_case_schedules_as_pinned() {
    let fixture: serde_json::Value =
        serde_json::from_str(CONTINUOUS_SOURCE_CADENCE_CASES_JSON).expect("fixture JSON");
    let cases = fixture["cases"].as_array().expect("cases");
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let config: ContinuousSourceCadenceConfig =
            serde_json::from_value(case["config"].clone()).expect(name);
        let frames: Vec<ContinuousSourceCadenceFrame> =
            serde_json::from_value(case["frames"].clone()).expect(name);
        let expected_due: Vec<usize> =
            serde_json::from_value(case["expect_due_frame_indices"].clone()).expect(name);
        let expected_phases: Vec<ContinuousSourceCadencePhase> =
            serde_json::from_value(case["expect_phases"].clone()).expect(name);
        let mut scheduler = ContinuousSourceCadenceScheduler::new(config);
        let mut due = Vec::new();
        let mut phases = Vec::new();
        for (index, frame) in frames.into_iter().enumerate() {
            let decision = scheduler.observe(frame);
            if decision.cadence_solve_due {
                due.push(index);
            }
            phases.push(decision.phase);
        }
        assert_eq!(due, expected_due, "{name}: due frames");
        assert_eq!(phases, expected_phases, "{name}: phases");
    }
}

#[test]
fn config_comes_from_the_continuous_source_policy_only() {
    let continuous = builtin_detector_family_policy(DetectorFamily::ContinuousSource);
    let config = ContinuousSourceCadenceConfig::from_policy(&continuous).expect("cadence");
    assert_eq!(config.cadence_seconds, continuous.cadence_seconds.unwrap());
    assert_eq!(
        config.close_after_quiet_seconds,
        DEFAULT_CONTINUOUS_SOURCE_CLOSE_AFTER_QUIET_SECONDS
    );
    assert_eq!(config.max_open_seconds, DEFAULT_CONTINUOUS_SOURCE_MAX_OPEN_SECONDS);
    let broadband = builtin_detector_family_policy(DetectorFamily::Broadband);
    assert_eq!(ContinuousSourceCadenceConfig::from_policy(&broadband), None);
}

#[test]
fn a_quiet_gate_never_opens() {
    let config = ContinuousSourceCadenceConfig {
        cadence_seconds: 0.5,
        close_after_quiet_seconds: 0.4,
        max_open_seconds: 180.0,
    };
    let mut scheduler = ContinuousSourceCadenceScheduler::new(config);
    for frame_index in 0..100u128 {
        let decision = scheduler.observe(ContinuousSourceCadenceFrame {
            audio_ns: frame_index * 100_000_000,
            trigger_open_evidence: false,
            other_solve_opened: frame_index % 8 == 0,
        });
        assert!(!decision.cadence_solve_due);
        assert_eq!(decision.phase, ContinuousSourceCadencePhase::Closed);
    }
}

#[test]
fn default_config_is_the_continuous_source_policy_cadence() {
    let continuous = builtin_detector_family_policy(DetectorFamily::ContinuousSource);
    assert_eq!(
        Some(ContinuousSourceCadenceConfig::default()),
        ContinuousSourceCadenceConfig::from_policy(&continuous)
    );
}
