//! Shared fixture `tests/fixtures/detector_family_policy_cases.json`
//! (Python twin: `tests/test_detector_family_config.py`).

use super::policy::{
    detector_family_policy_overrides_from_value, resolve_detector_family_policies,
    DetectorFamilyEnables, DetectorFamilyPolicySet,
};
use super::{ClassifierScorePooling, DetectorFamily};

const DETECTOR_FAMILY_POLICY_CASES_JSON: &str =
    include_str!("../../../tests/fixtures/detector_family_policy_cases.json");

fn resolve_case(case: &serde_json::Value) -> Result<DetectorFamilyPolicySet, String> {
    let enables: DetectorFamilyEnables =
        serde_json::from_value(case["family_enables"].clone()).expect("fixture enables");
    let overrides = detector_family_policy_overrides_from_value(&case["policies"])?;
    resolve_detector_family_policies(&overrides, enables)
}

#[test]
fn every_fixture_case_resolves_as_pinned() {
    let fixture: serde_json::Value =
        serde_json::from_str(DETECTOR_FAMILY_POLICY_CASES_JSON).expect("fixture JSON");
    for case in fixture["cases"].as_array().expect("cases") {
        let name = case["name"].as_str().unwrap();
        let outcome = resolve_case(case);
        if let Some(fragment) = case.get("expect_error_contains") {
            let error = outcome.expect_err(name);
            assert!(
                error.contains(fragment.as_str().unwrap()),
                "{name}: error {error:?} lacks {fragment}"
            );
            continue;
        }
        let resolved = serde_json::to_value(outcome.unwrap_or_else(|error| panic!("{name}: {error}")).policies)
            .unwrap();
        if let Some(expected) = case.get("expect_policies") {
            assert_eq!(&resolved, expected, "{name}");
        }
        if let Some(expected_fields) = case.get("expect_fields") {
            for (family, fields) in expected_fields.as_object().unwrap() {
                for (field, value) in fields.as_object().unwrap() {
                    assert_eq!(&resolved[family][field], value, "{name}: {family}.{field}");
                }
            }
        }
    }
}

#[test]
fn default_set_is_todays_behaviour() {
    let defaults = DetectorFamilyPolicySet::default();
    let broadband = defaults.policy(DetectorFamily::Broadband);
    assert!(broadband.enabled);
    assert_eq!(broadband.effective_solve_window_seconds(0.08), 0.08);
    assert_eq!(broadband.effective_cooldown_seconds(0.8), 0.8);
    assert_eq!(
        broadband.effective_classifier_score_pooling(ClassifierScorePooling::Mean),
        ClassifierScorePooling::Mean
    );
    for family in [
        DetectorFamily::Impulse,
        DetectorFamily::SustainedNarrowband,
        DetectorFamily::ContinuousSource,
    ] {
        assert!(!defaults.is_enabled(family), "{family:?}");
    }
}

#[test]
fn family_wire_names_round_trip() {
    for family in DetectorFamily::ALL {
        assert_eq!(serde_json::to_value(family).unwrap(), family.as_str());
        assert_eq!(DetectorFamily::from_wire_name(family.as_str()), Some(family));
    }
    for pooling in ClassifierScorePooling::ALL {
        assert_eq!(serde_json::to_value(pooling).unwrap(), pooling.as_str());
    }
}
