//! Node-side duty: slot ownership, the slot-boundary overlap (the reviewer's
//! 4.501 s / 4.499 s case), per-model duty, and the matcher folding the two
//! boundary reports into one call.

use super::*;
use crate::mesh::event_matcher::{DetectionToMatch, EventMatcher, MatchDecision, MatcherConfig};
use crate::protocol::wire_codes::SpeciesScore;

const BIRDNET: u16 = 3;
const YAMNET: u16 = 4;
const DRONE_HEAD: u16 = 5;
const NODE_A: NodeId = NodeId(1);
const NODE_B: NodeId = NodeId(2);
const SLOT_MS: u32 = 1_500;
const MARGIN_MS: u32 = 200;
/// 4.5 s is the boundary between slots 2 and 3 of a 1.5 s rota.
const JUST_AFTER_BOUNDARY_S: f64 = 4.501;
const JUST_BEFORE_BOUNDARY_S: f64 = 4.499;

fn two_phone_rota(classifier_model_id: u16, margin_ms: u32) -> ClassificationRota {
    ClassificationRota {
        island_id: 1,
        rota_epoch: 1,
        slot_duration_milliseconds: SLOT_MS,
        slot_boundary_margin_milliseconds: margin_ms,
        clumps: vec![ClassificationClump { classifier_model_id, member_node_ids: vec![NODE_A, NODE_B] }],
    }
}

fn identity_clock() -> NodeClockMapping {
    NodeClockMapping::identity(0, 0.0)
}

fn duty(rota: &ClassificationRota, node: NodeId, window_start_s: f64, runnable: &[u16]) -> ClassificationDuty {
    let off_duty = off_duty_classifier_model_ids(Some(rota), node, Some(&identity_clock()), window_start_s);
    classification_duty(false, runnable, off_duty)
}

#[test]
fn exactly_one_clump_member_has_duty_away_from_slot_boundaries() {
    let positions: BTreeMap<NodeId, [f64; 3]> = [(1, [0.0, 0.0]), (2, [1.5, 0.5]), (3, [2.5, 2.0]), (4, [20.0, 0.0])]
        .into_iter()
        .map(|(id, [x, y])| (NodeId(id), [x, y, 1.4]))
        .collect();
    let classifiers: BTreeSet<NodeId> = positions.keys().copied().collect();
    let clumps = clumps_from_layout(&positions, &classifiers, 3.0, BIRDNET);
    assert_eq!(clumps.len(), 1);
    assert_eq!(clumps[0].member_node_ids, vec![NodeId(1), NodeId(2), NodeId(3)]);
    let rota = ClassificationRota { island_id: 1, rota_epoch: 1, slot_duration_milliseconds: SLOT_MS, slot_boundary_margin_milliseconds: MARGIN_MS, clumps };
    for slot in 0..9 {
        let mid_slot_s = slot as f64 * 1.5 + 0.75;
        let on_duty = (1..=3).filter(|id| duty(&rota, NodeId(*id), mid_slot_s, &[BIRDNET]).on_duty).count();
        assert_eq!(on_duty, 1, "slot {slot}");
        assert!(duty(&rota, NodeId(4), mid_slot_s, &[BIRDNET]).on_duty, "a node in no clump always classifies");
    }
}

#[test]
fn without_the_boundary_margin_both_phones_skip_the_reviewers_call() {
    // A (rank 0) starts at 4.501 s, in B's slot 3; B starts at 4.499 s, in A's slot 2.
    let rota = two_phone_rota(BIRDNET, 0);
    assert!(!duty(&rota, NODE_A, JUST_AFTER_BOUNDARY_S, &[BIRDNET]).on_duty);
    assert!(!duty(&rota, NODE_B, JUST_BEFORE_BOUNDARY_S, &[BIRDNET]).on_duty);
}

#[test]
fn a_window_at_a_slot_boundary_is_classified_in_both_orders() {
    let rota = two_phone_rota(BIRDNET, MARGIN_MS);
    for (a_start_s, b_start_s) in [(JUST_AFTER_BOUNDARY_S, JUST_BEFORE_BOUNDARY_S), (JUST_BEFORE_BOUNDARY_S, JUST_AFTER_BOUNDARY_S)] {
        let a = duty(&rota, NODE_A, a_start_s, &[BIRDNET]);
        let b = duty(&rota, NODE_B, b_start_s, &[BIRDNET]);
        assert!(a.on_duty && b.on_duty, "A at {a_start_s} s, B at {b_start_s} s: both neighbours classify near the boundary");
    }
}

#[test]
fn off_duty_covers_the_clump_model_and_its_chain_stage_only() {
    let rota = two_phone_rota(YAMNET, MARGIN_MS);
    // Mid slot 1: B's slot, so A is off duty for YAMNet and the drone head on it.
    let a = duty(&rota, NODE_A, 2.25, &[BIRDNET, YAMNET]);
    assert_eq!(a.off_duty_classifier_model_ids, vec![YAMNET, DRONE_HEAD]);
    assert!(a.on_duty, "BirdNET has no clump, so A still runs it");
    let yamnet_only = duty(&rota, NODE_A, 2.25, &[YAMNET]);
    assert!(!yamnet_only.on_duty, "nothing left to run on this window");
}

#[test]
fn no_rota_or_no_clock_means_full_duty() {
    let rota = two_phone_rota(BIRDNET, MARGIN_MS);
    assert!(off_duty_classifier_model_ids(None, NODE_A, Some(&identity_clock()), 2.25).is_empty());
    assert!(off_duty_classifier_model_ids(Some(&rota), NODE_A, None, 2.25).is_empty());
    assert!(!classification_duty(true, &[BIRDNET], Vec::new()).on_duty, "Mic-only never classifies");
    assert!(classification_duty(false, &[BIRDNET], Vec::new()).on_duty, "no rota: every runnable model runs");
    assert!(!classification_duty(false, &[], Vec::new()).on_duty, "no runnable model: nothing to run, off duty");
}

#[test]
fn matcher_folds_the_two_boundary_reports_into_one_call() {
    // Both neighbours classified the boundary window; their reports must
    // be one call, not two. Window start + 0.5 s pre-roll is the anchor.
    const PRE_ROLL_S: f64 = 0.5;
    const ANCHOR_TO_CENTRE_S: f64 = 1.0;
    const HALF_WINDOW_S: f64 = 0.852;
    const CLUMP_RADIUS_M: f64 = 3.0;
    const SPEED_OF_SOUND_MPS: f64 = 343.0;
    let scores = vec![SpeciesScore { label_id: 7, score: 0.8 }];
    for (a_start_s, b_start_s) in [(JUST_AFTER_BOUNDARY_S, JUST_BEFORE_BOUNDARY_S), (JUST_BEFORE_BOUNDARY_S, JUST_AFTER_BOUNDARY_S)] {
        let mut matcher = EventMatcher::default();
        let mut decide = |node_id: NodeId, window_start_s: f64| {
            let anchor_s = window_start_s + PRE_ROLL_S;
            matcher.decide(
                &DetectionToMatch {
                    island_id: 1,
                    node_id,
                    classifier_model_id: 3,
                    centre_reference_s: anchor_s + ANCHOR_TO_CENTRE_S,
                    half_window_s: HALF_WINDOW_S,
                    species_scores: &scores,
                    anchor_reference_s: Some(anchor_s),
                    onset_reference_s: &[anchor_s],
                    island_delay_s: CLUMP_RADIUS_M / SPEED_OF_SOUND_MPS,
                    listed_only: false,
                },
                &MatcherConfig::default(),
            )
        };
        let MatchDecision::NewCall { call_id } = decide(NODE_A, a_start_s) else { panic!("A opens the call") };
        assert_eq!(decide(NODE_B, b_start_s), MatchDecision::MergedInto { call_id });
    }
}
