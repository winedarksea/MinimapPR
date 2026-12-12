//! Funnel counter semantics plus the shared reason vocabulary
//! (`tests/fixtures/detection_funnel_reason_vocabulary.json`, also read by
//! `tests/test_detection_funnel_counters.py`).

use super::*;

const VOCABULARY_JSON: &str =
    include_str!("../../tests/fixtures/detection_funnel_reason_vocabulary.json");
const CORE_SRP_PHAT_SOURCE: &str = include_str!("../../minimappr-core/src/srp_phat.rs");

fn rust_strings_in(section: &str) -> Vec<String> {
    let vocabulary: serde_json::Value = serde_json::from_str(VOCABULARY_JSON).unwrap();
    let mut names: Vec<String> = vocabulary[section]
        .as_object()
        .unwrap_or_else(|| panic!("fixture section {section} missing"))
        .iter()
        .filter(|(_, backends)| {
            backends
                .as_array()
                .unwrap()
                .iter()
                .any(|backend| backend == "rust")
        })
        .map(|(name, _)| name.clone())
        .collect();
    names.sort();
    names
}

fn sorted(names: impl IntoIterator<Item = &'static str>) -> Vec<String> {
    let mut names: Vec<String> = names.into_iter().map(str::to_string).collect();
    names.sort();
    names
}

#[test]
fn every_rust_reason_string_is_the_shared_vocabulary() {
    assert_eq!(
        sorted(TriggerRejectionReason::ALL.map(TriggerRejectionReason::as_str)),
        rust_strings_in("trigger_rejection_reasons")
    );
    assert_eq!(
        sorted(LocalizationDropReason::ALL.map(LocalizationDropReason::as_str)),
        rust_strings_in("sidecar_localization_drop_reasons")
    );
    assert_eq!(
        sorted(ClassificationDropReason::ALL.map(ClassificationDropReason::as_str)),
        rust_strings_in("sidecar_classification_drop_reasons")
    );
    assert_eq!(
        sorted(TRIGGER_OPENED_KINDS.map(trigger_opened_kind_str)),
        rust_strings_in("trigger_opened_kinds")
    );
    assert_eq!(
        sorted(ClassifierClipDropReason::ALL.map(ClassifierClipDropReason::as_str)),
        rust_strings_in("sidecar_classifier_clip_drop_reasons")
    );
}

#[test]
fn opened_kind_strings_are_the_manifest_attempt_kind_strings() {
    for kind in TRIGGER_OPENED_KINDS {
        let serialized = serde_json::to_value(kind).unwrap();
        assert_eq!(serialized.as_str(), Some(trigger_opened_kind_str(kind)));
    }
}

#[test]
fn enum_discriminants_index_their_all_arrays() {
    for (index, reason) in TriggerRejectionReason::ALL.into_iter().enumerate() {
        assert_eq!(reason as usize, index);
    }
    for (index, reason) in LocalizationDropReason::ALL.into_iter().enumerate() {
        assert_eq!(reason as usize, index);
    }
    for (index, reason) in ClassificationDropReason::ALL.into_iter().enumerate() {
        assert_eq!(reason as usize, index);
    }
    for (index, reason) in ClassifierClipDropReason::ALL.into_iter().enumerate() {
        assert_eq!(reason as usize, index);
    }
}

#[test]
fn every_degraded_string_the_core_solver_emits_has_its_own_reason() {
    let mut degraded_strings: Vec<&str> = CORE_SRP_PHAT_SOURCE
        .split('"')
        .filter(|literal| literal.starts_with("srp_phat_degraded_"))
        .collect();
    degraded_strings.sort();
    degraded_strings.dedup();
    assert!(degraded_strings.contains(&"srp_phat_degraded_low_energy"));
    for degraded in degraded_strings {
        let reason = LocalizationDropReason::of_solve_outcome(degraded, 0.0, 0.0).unwrap();
        assert_eq!(reason.as_str(), degraded, "no funnel reason for {degraded}");
    }
}

#[test]
fn solve_outcome_mirrors_the_render_fallback_reason() {
    let min_confidence = 0.3;
    assert_eq!(
        LocalizationDropReason::of_solve_outcome("srp_phat", 0.5, min_confidence),
        None
    );
    assert_eq!(
        LocalizationDropReason::of_solve_outcome("srp_phat", 0.1, min_confidence),
        Some(LocalizationDropReason::LowLocalizationConfidence)
    );
    assert_eq!(
        LocalizationDropReason::of_solve_outcome("insufficient_channels", 0.0, min_confidence),
        Some(LocalizationDropReason::InsufficientChannels)
    );
    assert_eq!(
        LocalizationDropReason::of_solve_outcome(
            "srp_phat_degraded_new_reason",
            0.0,
            min_confidence
        ),
        Some(LocalizationDropReason::UnmappedSolveOutcome)
    );
}

#[test]
fn three_point_node_fix_is_usable_and_heard_is_its_own_drop() {
    let min_confidence = 0.3;
    assert_eq!(
        LocalizationDropReason::of_solve_outcome("height_constrained_tdoa", 0.5, min_confidence),
        None
    );
    assert_eq!(
        LocalizationDropReason::of_solve_outcome("height_constrained_tdoa", 0.1, min_confidence),
        Some(LocalizationDropReason::LowLocalizationConfidence)
    );
    assert_eq!(
        LocalizationDropReason::of_solve_outcome("height_constrained_tdoa_heard", 0.0, min_confidence),
        Some(LocalizationDropReason::HeightConstrainedTdoaHeard)
    );
}

#[test]
fn snapshot_counts_each_stage_and_omits_zero_reasons() {
    let counters = DspDetectionFunnelCounters::default();
    assert_eq!(counters.snapshot(), DspDetectionFunnelSnapshot::default());

    counters.record_trigger_opened(SolveAttemptKind::EventTriggerNoiseFloorRelative);
    counters.record_trigger_opened(SolveAttemptKind::EventTriggerNoiseFloorRelative);
    // Not a trigger kind: no trigger stage to count it in.
    counters.record_trigger_opened(SolveAttemptKind::ScheduledClassifierRender);
    counters.record_trigger_rejected(TriggerRejectionReason::SameEvent);
    counters.record_solve_outcome("srp_phat", 0.9, 0.3);
    counters.record_solve_outcome("srp_phat_degraded_low_energy", 0.0, 0.3);
    counters.record_localization_drop(LocalizationDropReason::NoWindow);
    counters.record_classification_drop(ClassificationDropReason::BacklogShed);

    let snapshot = counters.snapshot();
    assert_eq!(
        snapshot.triggers_opened_by_kind,
        BTreeMap::from([("event_trigger_noise_floor_relative".to_string(), 2)])
    );
    assert_eq!(
        snapshot.trigger_rejections_by_reason,
        BTreeMap::from([("same_event".to_string(), 1)])
    );
    assert_eq!(snapshot.localization_solves_attempted, 2);
    assert_eq!(snapshot.localization_solves_usable, 1);
    assert_eq!(
        snapshot.localization_drops_by_reason,
        BTreeMap::from([
            ("no_window".to_string(), 1),
            ("srp_phat_degraded_low_energy".to_string(), 1),
        ])
    );
    assert_eq!(
        snapshot.classification_drops_by_reason,
        BTreeMap::from([("backlog_shed".to_string(), 1)])
    );
}

#[test]
fn snapshot_serializes_with_python_field_names() {
    let counters = DspDetectionFunnelCounters::default();
    counters.record_classification_drop(ClassificationDropReason::QueueFull);
    let json = serde_json::to_value(counters.snapshot()).unwrap();
    for field in [
        "triggers_opened_by_kind",
        "trigger_rejections_by_reason",
        "localization_solves_attempted",
        "localization_solves_usable",
        "localization_drops_by_reason",
        "classification_drops_by_reason",
    ] {
        assert!(json.get(field).is_some(), "missing {field}");
    }
    assert_eq!(json["classification_drops_by_reason"]["queue_full"], 1);
}

#[test]
fn untrusted_clock_pair_exclusions_accumulate_in_the_snapshot() {
    let counters = DspDetectionFunnelCounters::default();
    assert_eq!(counters.snapshot().localization_cross_node_pairs_untrusted_clock_excluded, 0);
    counters.record_cross_node_pairs_untrusted_clock_excluded(4);
    counters.record_cross_node_pairs_untrusted_clock_excluded(0);
    counters.record_cross_node_pairs_untrusted_clock_excluded(16);
    assert_eq!(counters.snapshot().localization_cross_node_pairs_untrusted_clock_excluded, 20);
}
