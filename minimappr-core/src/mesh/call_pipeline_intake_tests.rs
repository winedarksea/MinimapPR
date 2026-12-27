//! Faint-call agreement through the intake: three faint phones start a
//! clip fetch without raising the call's scores, one phone's repeats do
//! not, and the route's own clip budget bounds it (even below the cap).

use crate::mesh::config::MeshConfig;
use crate::mesh::host_membership::SessionMembership;
use crate::mesh::island_sync_engine::IslandSyncEngine;
use crate::protocol::detection_messages::DetectionEvent;
use crate::protocol::wire_codes::SpeciesScore;
use crate::protocol::{FieldMessage, NodeId};

use super::super::clock_model_tests::{context, engine_after_one_round};
use crate::mesh::config::DEVICE_SAMPLE_RATE_HZ;
use super::*;

const ROBIN: u32 = 1;
/// A window opens 0.5 s before its trigger and is 3 s long (scheduler).
const WINDOW_PRE_ROLL_S: f64 = 0.5;
const WINDOW_LENGTH_S: f64 = 3.0;
const NOW_MS: MeshMilliseconds = 180_000;

fn node(id: u32) -> NodeId {
    NodeId(id)
}

/// `node`'s window on a call whose onset reaches it at `onset_reference_s`.
fn faint_detection(engine: &IslandSyncEngine, node_id: NodeId, local_sequence: u64, onset_reference_s: f64, score: f32) -> DetectionEvent {
    let mapping = engine.clock_mapping(node_id).expect("node on the island clock");
    let anchor_sample = mapping.node_sample_index_from_reference_seconds(onset_reference_s);
    DetectionEvent {
        node_id,
        local_sequence,
        window_first_device_sample_index: anchor_sample - (WINDOW_PRE_ROLL_S * DEVICE_SAMPLE_RATE_HZ) as u64,
        window_sample_count: (WINDOW_LENGTH_S * DEVICE_SAMPLE_RATE_HZ) as u32,
        classifier_model_id: 0,
        species_scores: vec![SpeciesScore { label_id: ROBIN, score }],
        stage1_contrast_db: 6.0,
        stage1_active_band: None,
        anchor_onset_device_sample_index: Some(anchor_sample),
        onset_device_sample_indices: Some(vec![anchor_sample]),
        regionally_unlikely_in: None,
    }
}

fn readiness_query_count(intake: &DetectionIntake) -> usize {
    intake.messages.iter().filter(|message| matches!(message.message, FieldMessage::ReadinessQuery(_))).count()
}

#[test]
fn three_faint_phones_start_a_clip_fetch_without_raising_the_call_score() {
    let config = MeshConfig::default();
    let engine = engine_after_one_round(&config);
    let membership = SessionMembership::default();
    let present = [node(0), node(1), node(2)];
    let ctx = CallContext { present: &present, ..context(&engine, &membership, &config) };
    let mut pipeline = CallPipeline::default();
    // The strongest report comes first, so the promoter (the third) is not
    // the call's best score: the belief must merge the agreeing reports.
    let reports = [(node(0), 0.45), (node(1), 0.40), (node(2), 0.41)];
    let intakes: Vec<DetectionIntake> =
        reports.iter().map(|(node_id, score)| pipeline.on_detection(&faint_detection(&engine, *node_id, 1, 180.0, *score), &ctx, NOW_MS)).collect();
    assert!(!intakes[0].membership.localizable && !intakes[1].membership.localizable);
    assert!(intakes[2].membership.localizable, "the third agreeing phone makes the call localizable");
    assert_eq!(readiness_query_count(&intakes[2]), 2, "readiness goes to the two other phones");
    assert_eq!(pipeline.counters.weak_calls_promoted_by_agreement, 1);
    let pending = pipeline.pending.front().expect("the agreed call is pending");
    let top_belief = pending.species_belief.iter().map(|score| score.score).fold(0.0, f32::max);
    assert_eq!(top_belief, 0.45, "the agreeing reports' max, neither raised nor only the promoter's 0.41");
    assert_eq!(pending.call_onset_reference_s.map(|onset| (onset * 1e3).round()), Some(180_000.0));
}

#[test]
fn three_faint_reports_from_one_phone_start_no_clip_fetch() {
    let config = MeshConfig::default();
    let engine = engine_after_one_round(&config);
    let membership = SessionMembership::default();
    let present = [node(0), node(1), node(2)];
    let ctx = CallContext { present: &present, ..context(&engine, &membership, &config) };
    let mut pipeline = CallPipeline::default();
    for sequence in 1..=3 {
        let intake = pipeline.on_detection(&faint_detection(&engine, node(0), sequence, 180.0, 0.45), &ctx, NOW_MS);
        assert!(!intake.membership.localizable && intake.messages.is_empty());
    }
    assert_eq!(pipeline.pending_call_count(), 0);
}

#[test]
fn agreed_calls_beyond_the_route_clip_budget_stay_listed() {
    let mut config = MeshConfig::default();
    // Room for one three-clip call and no refill within the test.
    config.matcher.faint_call_agreement.clip_budget_burst = 3.0;
    config.matcher.faint_call_agreement.clip_budget_refill_per_s = 0.0;
    let engine = engine_after_one_round(&config);
    let membership = SessionMembership::default();
    let present = [node(0), node(1), node(2)];
    let ctx = CallContext { present: &present, ..context(&engine, &membership, &config) };
    let mut pipeline = CallPipeline::default();
    for (sequence, onset_s) in [(1, 180.0), (2, 190.0)] {
        for id in 0..3 {
            pipeline.on_detection(&faint_detection(&engine, node(id), sequence, onset_s, 0.45), &ctx, NOW_MS);
        }
    }
    assert_eq!(pipeline.counters.weak_calls_promoted_by_agreement, 1);
    assert_eq!(pipeline.counters.agreed_calls_skipped_for_clip_budget, 1);
    assert_eq!(pipeline.pending_call_count(), 1);
    let second_call = pipeline.matcher.call(2).expect("remembered");
    assert!(!second_call.localizable, "a call the route could not pay for is listed, not localized");
}

#[test]
fn a_readiness_cap_above_the_route_burst_still_lets_agreed_calls_through() {
    let mut config = MeshConfig::default();
    config.clip_fetch.readiness_clip_cap = 6;
    config.matcher.faint_call_agreement.clip_budget_burst = 2.0;
    let engine = engine_after_one_round(&config);
    let membership = SessionMembership::default();
    let present = [node(0), node(1), node(2)];
    let ctx = CallContext { present: &present, ..context(&engine, &membership, &config) };
    let mut pipeline = CallPipeline::default();
    for id in 0..3 {
        pipeline.on_detection(&faint_detection(&engine, node(id), 1, 180.0, 0.45), &ctx, NOW_MS);
    }
    assert_eq!(pipeline.counters.weak_calls_promoted_by_agreement, 1, "charged at most the burst");
}
