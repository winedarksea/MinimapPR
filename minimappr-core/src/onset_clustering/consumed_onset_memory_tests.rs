//! Replays the shared fixture `tests/fixtures/consumed_onset_memory_cases.json`
//! (generated from the Python reference; `tests/test_consumed_onset_memory_parity.py`
//! replays the same steps through `OnsetSrpLocalizationStage`).

use std::collections::BTreeMap;

use serde::Deserialize;

use super::ConsumedOnsetMemory;

const FIXTURE_JSON: &str = include_str!("../../../tests/fixtures/consumed_onset_memory_cases.json");

#[derive(Deserialize)]
struct Fixture {
    cases: Vec<FixtureCase>,
}

#[derive(Deserialize)]
struct FixtureCase {
    name: String,
    dedupe_ttl_seconds: f64,
    steps: Vec<FixtureStep>,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum FixtureStep {
    Remember {
        consumed_onset_samples_by_node: BTreeMap<String, Vec<usize>>,
        span_start_ns: i64,
        sample_rate_hz: u32,
        now_ns: i64,
        expected_consumed_onset_times_ns: BTreeMap<String, Vec<i64>>,
    },
    ConsumedSamples {
        span_start_ns: i64,
        sample_rate_hz: u32,
        expected_consumed_onset_samples_by_node: BTreeMap<String, Vec<i64>>,
    },
}

fn widen(map: &BTreeMap<String, Vec<i64>>) -> BTreeMap<String, Vec<i128>> {
    map.iter()
        .map(|(node, values)| {
            (
                node.clone(),
                values.iter().map(|&v| i128::from(v)).collect(),
            )
        })
        .collect()
}

#[test]
fn replays_python_reference_fixture() {
    let fixture: Fixture = serde_json::from_str(FIXTURE_JSON).unwrap();
    assert!(fixture.cases.len() >= 8, "fixture lost cases");
    for case in fixture.cases {
        let mut memory = ConsumedOnsetMemory::new();
        for (step_index, step) in case.steps.iter().enumerate() {
            match step {
                FixtureStep::Remember {
                    consumed_onset_samples_by_node,
                    span_start_ns,
                    sample_rate_hz,
                    now_ns,
                    expected_consumed_onset_times_ns,
                } => {
                    memory.remember(
                        consumed_onset_samples_by_node,
                        i128::from(*span_start_ns),
                        *sample_rate_hz,
                        i128::from(*now_ns),
                        case.dedupe_ttl_seconds,
                    );
                    assert_eq!(
                        memory.consumed_onset_times_ns(),
                        widen(expected_consumed_onset_times_ns),
                        "case {} step {step_index}",
                        case.name
                    );
                }
                FixtureStep::ConsumedSamples {
                    span_start_ns,
                    sample_rate_hz,
                    expected_consumed_onset_samples_by_node,
                } => {
                    assert_eq!(
                        &memory.consumed_samples_relative_to(
                            i128::from(*span_start_ns),
                            *sample_rate_hz
                        ),
                        expected_consumed_onset_samples_by_node,
                        "case {} step {step_index}",
                        case.name
                    );
                }
            }
        }
    }
}

#[test]
fn empty_memory_is_empty_after_expiry() {
    let mut memory = ConsumedOnsetMemory::new();
    let consumed = BTreeMap::from([("node-a".to_string(), vec![0_usize])]);
    memory.remember(&consumed, 0, 48_000, 0, 1.0);
    assert!(!memory.is_empty());
    memory.remember(&BTreeMap::new(), 0, 48_000, 1_000_000_001, 1.0);
    assert!(memory.is_empty());
}
