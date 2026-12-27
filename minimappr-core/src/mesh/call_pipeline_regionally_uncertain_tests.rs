//! A regionally uncertain detection is listed, and changes nothing else:
//! the likely species' calls, clips and names are what they are without it.

use crate::mesh::config::{MeshConfig, DEVICE_SAMPLE_RATE_HZ};
use crate::mesh::host_membership::SessionMembership;
use crate::mesh::island_sync_engine::IslandSyncEngine;
use crate::protocol::detection_messages::DetectionEvent;
use crate::protocol::wire_codes::SpeciesScore;
use crate::protocol::NodeId;

use super::super::regionally_uncertain_labels::tests::{shared_region, REGION};
use super::clock_model_tests::{context, engine_after_one_round};
use super::*;

const ROBIN: u32 = 1;
const VAGRANT: u32 = 2;
const UNUSUAL_SCORE: f32 = 0.7;
const NODES: [NodeId; 3] = [NodeId(0), NodeId(1), NodeId(2)];
const NOW_MS: u64 = 180_000;
const ONSET_S: f64 = 180.0;
const FAINT_CONTRAST_DB: f32 = 0.5;
const LOUD_CONTRAST_DB: f32 = 40.0;

fn labels() -> RegionallyUncertainLabels {
    RegionallyUncertainLabels::new([VAGRANT], UNUSUAL_SCORE, None)
}

fn score(label_id: u32, score: f32) -> SpeciesScore {
    SpeciesScore { label_id, score }
}

fn detection(engine: &IslandSyncEngine, node_id: NodeId, local_sequence: u64, species_scores: Vec<SpeciesScore>, stage1_contrast_db: f32) -> DetectionEvent {
    let anchor = engine.clock_mapping(node_id).expect("clock").node_sample_index_from_reference_seconds(ONSET_S);
    DetectionEvent {
        node_id,
        local_sequence,
        window_first_device_sample_index: anchor - (0.5 * DEVICE_SAMPLE_RATE_HZ) as u64,
        window_sample_count: (3.0 * DEVICE_SAMPLE_RATE_HZ) as u32,
        classifier_model_id: 3,
        species_scores,
        stage1_contrast_db,
        stage1_active_band: None,
        anchor_onset_device_sample_index: Some(anchor),
        onset_device_sample_indices: Some(vec![anchor]),
        regionally_unlikely_in: None,
    }
}

/// Feeds `reports` (node, label, score, contrast) in order into one pipeline.
fn intakes(reports: &[(NodeId, u32, f32, f32)]) -> (CallPipeline, Vec<DetectionIntake>) {
    let config = MeshConfig::default();
    let engine = engine_after_one_round(&config);
    let membership = SessionMembership::default();
    let ctx = CallContext { present: &NODES, ..context(&engine, &membership, &config) };
    let mut pipeline = CallPipeline { regionally_uncertain_labels: labels(), ..CallPipeline::default() };
    let taken = reports
        .iter()
        .enumerate()
        .map(|(index, (node, label, value, contrast))| pipeline.on_detection(&detection(&engine, *node, index as u64, vec![score(*label, *value)], *contrast), &ctx, NOW_MS))
        .collect();
    (pipeline, taken)
}

#[test]
fn probability_and_place_decide_and_the_report_score_itself_is_sure() {
    let labels = labels();
    assert!(labels.is_uncertain(&[score(VAGRANT, 0.69)]));
    assert!(!labels.is_uncertain(&[score(VAGRANT, UNUSUAL_SCORE)]));
    assert!(!labels.is_uncertain(&[score(ROBIN, 0.26)]), "a likely species is never uncertain");
    assert!(!labels.is_uncertain(&[]));
    assert!(!RegionallyUncertainLabels::default().is_uncertain(&[score(VAGRANT, 0.3)]), "no region: nothing is uncertain");
}

#[test]
fn a_loud_uncertain_call_is_listed_and_a_faint_sure_one_is_localized() {
    // 0.6 is above the localize-to-track score, so without the mark it would be.
    let (_, loud) = intakes(&[(NODES[0], VAGRANT, 0.6, LOUD_CONTRAST_DB)]);
    assert!(!loud[0].membership.localizable && loud[0].messages.is_empty());
    assert!(loud[0].membership.anchor_reference_time_ns.is_some(), "listed with its own time");
    let (_, faint) = intakes(&[(NODES[0], VAGRANT, 0.9, FAINT_CONTRAST_DB)]);
    assert!(faint[0].membership.localizable && !faint[0].messages.is_empty());
}

#[test]
fn the_likely_species_call_is_the_same_with_and_without_uncertain_reports() {
    let robin_only = [(NODES[0], ROBIN, 0.3, 6.0), (NODES[1], ROBIN, 0.55, 6.0), (NODES[2], ROBIN, 0.4, 6.0)];
    let mixed = [
        (NODES[1], VAGRANT, 0.6, 6.0),
        robin_only[0],
        (NODES[0], VAGRANT, 0.69, 6.0),
        robin_only[1],
        (NODES[2], VAGRANT, 0.65, 6.0),
        robin_only[2],
    ];
    let (plain, plain_intakes) = intakes(&robin_only);
    let (with_uncertain, mixed_intakes) = intakes(&mixed);
    let robin_calls = |taken: &[DetectionIntake]| -> Vec<(bool, usize)> {
        taken.iter().filter(|intake| intake.membership.top_label_id == Some(ROBIN)).map(|intake| (intake.membership.localizable, intake.messages.len())).collect()
    };
    assert_eq!(robin_calls(&mixed_intakes), robin_calls(&plain_intakes));
    let beliefs = |pipeline: &CallPipeline| pipeline.pending.iter().map(|call| call.species_belief.clone()).collect::<Vec<_>>();
    assert_eq!(beliefs(&with_uncertain), beliefs(&plain), "a clip fetch starts from the same species");
    // Three phones' uncertain reports of one sound are one call, apart from the robin's.
    let call_ids = |label: u32| -> std::collections::BTreeSet<u64> {
        mixed_intakes.iter().filter(|intake| intake.membership.top_label_id == Some(label)).map(|intake| intake.membership.call_id).collect()
    };
    assert_eq!((call_ids(ROBIN).len(), call_ids(VAGRANT).len()), (1, 1));
    assert!(call_ids(ROBIN).is_disjoint(&call_ids(VAGRANT)));
}

#[test]
fn three_agreeing_phones_do_not_promote_an_uncertain_call() {
    let (pipeline, taken) = intakes(&[(NODES[0], VAGRANT, 0.45, 6.0), (NODES[1], VAGRANT, 0.45, 6.0), (NODES[2], VAGRANT, 0.45, 6.0)]);
    assert!(taken.iter().all(|intake| !intake.membership.localizable && intake.messages.is_empty()));
    assert_eq!(pipeline.counters.weak_calls_promoted_by_agreement, 0);
}

#[test]
fn uncertain_calls_do_not_age_a_trackable_call_out_of_the_matcher() {
    use crate::mesh::event_matcher::{DetectionToMatch, EventMatcher, MatchDecision, MatcherConfig};
    let config = MatcherConfig::default();
    let mut matcher = EventMatcher::default();
    let mut decide = |node_id: NodeId, onset_s: f64, label: u32, listed_only: bool| {
        let detection = DetectionToMatch {
            island_id: 1,
            node_id,
            classifier_model_id: 3,
            centre_reference_s: onset_s + 1.0,
            half_window_s: 0.852,
            species_scores: &[score(label, 0.6)],
            anchor_reference_s: Some(onset_s),
            onset_reference_s: &[onset_s],
            island_delay_s: 0.01,
            listed_only,
        };
        matcher.decide(&detection, &config)
    };
    let MatchDecision::NewCall { call_id } = decide(NODES[0], 10.0, ROBIN, false) else { panic!("the robin opens a call") };
    for index in 0..2 * MatcherConfig::default().remembered_window_count {
        decide(NODES[0], 20.0 + 5.0 * index as f64, VAGRANT, true);
    }
    assert_eq!(decide(NODES[1], 10.0, ROBIN, false), MatchDecision::MergedInto { call_id });
}

/// A host without the range model, told by a report's mark.
fn intakes_by_mark(reports: &[(NodeId, u32, f32, bool)]) -> Vec<DetectionIntake> {
    let config = MeshConfig::default();
    let engine = engine_after_one_round(&config);
    let membership = SessionMembership::default();
    let ctx = CallContext { present: &NODES, ..context(&engine, &membership, &config) };
    let mut pipeline = CallPipeline::default();
    pipeline.regionally_uncertain_labels.observe_logged_record(&shared_region());
    let mut take_in = |(index, (node, label, value, is_marked)): (usize, &(NodeId, u32, f32, bool))| {
        let report = DetectionEvent { regionally_unlikely_in: is_marked.then_some(REGION), ..detection(&engine, *node, index as u64, vec![score(*label, *value)], 6.0) };
        pipeline.observe_mark(&report);
        pipeline.on_detection(&report, &ctx, NOW_MS)
    };
    reports.iter().enumerate().map(&mut take_in).collect()
}

#[test]
fn one_window_with_a_marked_species_leaves_the_likely_ones_call_alone() {
    let taken = intakes_by_mark(&[(NODES[0], ROBIN, 0.3, false), (NODES[0], VAGRANT, 0.6, true)]);
    assert_ne!(taken[0].membership.call_id, taken[1].membership.call_id);
    assert!(taken.iter().all(|intake| !intake.membership.localizable && intake.messages.is_empty()));
}

#[test]
fn a_mark_on_either_of_two_reports_keeps_them_one_call() {
    for marks in [(true, false), (false, true)] {
        let taken = intakes_by_mark(&[(NODES[0], VAGRANT, 0.45, marks.0), (NODES[1], VAGRANT, 0.6, marks.1)]);
        assert_eq!(taken[0].membership.call_id, taken[1].membership.call_id, "{marks:?}");
        assert!(!taken[1].membership.localizable && taken[1].messages.is_empty(), "{marks:?}");
    }
}
