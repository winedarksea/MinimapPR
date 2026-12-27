use super::*;

const ROBIN: u32 = 1;
const WREN: u32 = 2;
const NODE_A: NodeId = NodeId(10);
const NODE_B: NodeId = NodeId(20);
const NODE_C: NodeId = NodeId(30);
/// 0.75 s clip half-span + 0.1 s margin + a 0.6 m couple's delay.
const HALF_WINDOW_S: f64 = 0.852;
/// A 0.6 m couple: aperture / c.
const COUPLE_DELAY_S: f64 = 0.6 / 343.0;
/// Scheduler geometry: a window starts 0.5 s before its trigger and is 3 s
/// long, so its centre sits 1.0 s after the anchor.
const ANCHOR_TO_CENTRE_S: f64 = 1.0;
const BIRDNET_MODEL_ID: u16 = 3;
const YAMNET_MODEL_ID: u16 = 4;
const DRONE_HEAD_MODEL_ID: u16 = 5;
/// Session label ids: (label space << 24) | row.
const DRONE_HEAD_DRONE_LABEL: u32 = (2 << 24) | 1;
const YAMNET_BIRD_LABEL: u32 = (1 << 24) | 106;

fn scores(label_id: u32, value: f32) -> Vec<SpeciesScore> {
    vec![SpeciesScore { label_id, score: value }]
}

struct Detection<'a> {
    island_id: u32,
    node_id: NodeId,
    classifier_model_id: u16,
    centre_s: f64,
    anchor_s: Option<f64>,
    onsets_s: &'a [f64],
    scores: &'a [SpeciesScore],
}

impl<'a> Detection<'a> {
    /// A window cut by the scheduler for a call whose trigger opened at `anchor_s`.
    fn anchored(node_id: NodeId, anchor_s: f64, scores: &'a [SpeciesScore]) -> Self {
        Self { island_id: 1, node_id, classifier_model_id: BIRDNET_MODEL_ID, centre_s: anchor_s + ANCHOR_TO_CENTRE_S, anchor_s: Some(anchor_s), onsets_s: &[], scores }
    }

    /// A window with no onset in it (a silent hop window).
    fn anchorless(node_id: NodeId, centre_s: f64, scores: &'a [SpeciesScore]) -> Self {
        Self { island_id: 1, node_id, classifier_model_id: BIRDNET_MODEL_ID, centre_s, anchor_s: None, onsets_s: &[], scores }
    }

    fn from_model(self, classifier_model_id: u16) -> Self {
        Self { classifier_model_id, ..self }
    }

    fn decide(&self, matcher: &mut EventMatcher) -> MatchDecision {
        let detection = DetectionToMatch {
            island_id: self.island_id,
            node_id: self.node_id,
            classifier_model_id: self.classifier_model_id,
            centre_reference_s: self.centre_s,
            half_window_s: HALF_WINDOW_S,
            species_scores: self.scores,
            anchor_reference_s: self.anchor_s,
            onset_reference_s: self.onsets_s,
            island_delay_s: COUPLE_DELAY_S,
            listed_only: false,
        };
        matcher.decide(&detection, &MatcherConfig::default())
    }
}

fn new_call(decision: MatchDecision) -> u64 {
    let MatchDecision::NewCall { call_id } = decision else { panic!("expected a new call, got {decision:?}") };
    call_id
}

#[test]
fn weak_detections_list_a_call_that_a_strong_one_promotes() {
    let mut matcher = EventMatcher::default();
    let robin_weak = scores(ROBIN, 0.2);
    let robin_strong = scores(ROBIN, 0.8);
    let MatchDecision::NewUnlocalizableCall { call_id } = Detection::anchored(NODE_A, 10.0, &robin_weak).decide(&mut matcher) else {
        panic!("a weak detection opens a listed, unlocalized call")
    };
    assert!(!matcher.call(call_id).expect("remembered").localizable);
    assert_eq!(Detection::anchored(NODE_B, 10.001, &robin_strong).decide(&mut matcher), MatchDecision::PromotedToLocalizable { call_id });
    assert!(matcher.call(call_id).expect("remembered").localizable);
    // Cross-node rules come first: B's anchor places A's second window too.
    assert_eq!(Detection::anchored(NODE_A, 10.0, &robin_strong).decide(&mut matcher), MatchDecision::MergedInto { call_id });
}

/// The case the time-only fold got wrong: one phone, one species, a real
/// second call 1.6 s later (mesh-sim `countersinging_pair` answers).
#[test]
fn a_same_phone_second_call_one_point_six_seconds_later_is_its_own_call() {
    let mut matcher = EventMatcher::default();
    let robin = scores(ROBIN, 0.82);
    let first = new_call(Detection::anchored(NODE_A, 26.0, &robin).decide(&mut matcher));
    let second = new_call(Detection::anchored(NODE_A, 27.6, &robin).decide(&mut matcher));
    assert_ne!(first, second);
}

/// Two robins 1.6 s apart, both heard by both phones. B's window lists
/// both onsets, so rule 2 folds B into the first call; A's own answer must
/// still open a second call rather than chain in through B's anchor.
#[test]
fn a_same_species_answer_does_not_chain_into_the_first_call_through_the_other_phone() {
    let mut matcher = EventMatcher::default();
    let robin = scores(ROBIN, 0.82);
    let both_calls = [26.0, 27.6];
    let first = new_call(Detection { onsets_s: &both_calls, ..Detection::anchored(NODE_A, 26.0, &robin) }.decide(&mut matcher));
    let phone_b = Detection { onsets_s: &both_calls, ..Detection::anchored(NODE_B, 27.6, &robin) };
    assert_eq!(phone_b.decide(&mut matcher), MatchDecision::MergedInto { call_id: first }, "rule 2: B's anchor is one of A's onsets");
    let answer = Detection { onsets_s: &both_calls, ..Detection::anchored(NODE_A, 27.6, &robin) };
    let second = new_call(answer.decide(&mut matcher));
    assert_ne!(first, second, "A already holds the first call at 26.0, so 27.6 is another call");
    assert_eq!(matcher.remembered.len(), 2);
}

/// One call, two overlapping windows from one phone (the earlier window
/// holds it near its end, the trigger's own window holds it whole): both
/// anchor on the same trigger, so one call.
#[test]
fn overlapping_windows_on_one_call_fold_into_one() {
    let mut matcher = EventMatcher::default();
    let robin = scores(ROBIN, 0.82);
    let call_id = new_call(Detection { centre_s: 26.42, ..Detection::anchored(NODE_A, 28.04 - ANCHOR_TO_CENTRE_S, &robin) }.decide(&mut matcher));
    assert_eq!(Detection::anchored(NODE_A, 27.04, &robin).decide(&mut matcher), MatchDecision::SameNodeDuplicateOf { call_id });
    assert_eq!(matcher.call(call_id).expect("remembered").members.len(), 2);
}

/// Two phones' windows on one call 1.2 s apart (beyond the 0.85 s shared
/// window): their anchors agree to the couple's delay, so one call.
#[test]
fn cross_phone_windows_one_point_two_seconds_apart_on_one_call_are_one_call() {
    let mut matcher = EventMatcher::default();
    let robin = scores(ROBIN, 0.82);
    let call_id = new_call(Detection { centre_s: 31.0, ..Detection::anchored(NODE_A, 30.0, &robin) }.decide(&mut matcher));
    let other = Detection { centre_s: 32.2, ..Detection::anchored(NODE_B, 30.0 + COUPLE_DELAY_S, &robin) };
    assert_eq!(other.decide(&mut matcher), MatchDecision::MergedInto { call_id });
    assert_eq!(matcher.call(call_id).and_then(CallWindow::onset_reference_s), Some(30.0), "the call onset is the earliest anchor");
}

#[test]
fn cross_phone_anchors_beyond_the_tolerance_are_two_calls_even_when_windows_overlap() {
    let mut matcher = EventMatcher::default();
    let robin = scores(ROBIN, 0.82);
    new_call(Detection::anchored(NODE_A, 30.0, &robin).decide(&mut matcher));
    new_call(Detection::anchored(NODE_B, 30.5, &robin).decide(&mut matcher));
    new_call(Detection { island_id: 2, ..Detection::anchored(NODE_B, 30.0, &robin) }.decide(&mut matcher));
}

/// A song: each phone's strongest note differs, but each phone's anchor is
/// one of the other's onsets. Matches only on the same top label.
#[test]
fn a_song_matches_anchor_to_onset_list_on_the_same_label() {
    let mut matcher = EventMatcher::default();
    let robin = scores(ROBIN, 0.82);
    let wren = scores(WREN, 0.82);
    let notes_a = [40.0, 40.4, 40.8];
    let call_id = new_call(Detection { onsets_s: &notes_a, ..Detection::anchored(NODE_A, 40.0, &robin) }.decide(&mut matcher));
    let notes_b = [40.001, 40.401, 40.801];
    let sung_back = Detection { onsets_s: &notes_b, ..Detection::anchored(NODE_B, 40.801, &robin) };
    assert_eq!(sung_back.decide(&mut matcher), MatchDecision::MergedInto { call_id });
    let other_species = Detection { onsets_s: &notes_b, ..Detection::anchored(NODE_B, 40.401, &wren) };
    new_call(other_species.decide(&mut matcher));
}

/// Either side without an anchor falls back to the shared-window rule.
#[test]
fn without_an_anchor_the_shared_window_rule_applies() {
    let mut matcher = EventMatcher::default();
    let robin = scores(ROBIN, 0.8);
    let wren = scores(WREN, 0.7);
    let call_id = new_call(Detection::anchorless(NODE_A, 10.0, &robin).decide(&mut matcher));
    assert_eq!(Detection::anchorless(NODE_B, 10.4, &wren).decide(&mut matcher), MatchDecision::MergedInto { call_id });
    assert_eq!(Detection::anchored(NODE_B, 9.6, &robin).decide(&mut matcher), MatchDecision::MergedInto { call_id }, "anchored detection, anchorless call");
    new_call(Detection::anchorless(NODE_B, 13.0, &robin).decide(&mut matcher));
    let anchored_call = new_call(Detection::anchored(NODE_A, 50.0, &robin).decide(&mut matcher));
    assert_eq!(Detection::anchorless(NODE_B, 50.9, &robin).decide(&mut matcher), MatchDecision::MergedInto { call_id: anchored_call });
}

/// Review finding 4: 0.40 / 0.41 / 0.45 from three phones on one onset.
/// The third makes the call localizable; the scores stay as reported.
#[test]
fn three_faint_phones_agreeing_on_one_onset_make_the_call_localizable() {
    let mut matcher = EventMatcher::default();
    let (robin_a, robin_b, robin_c) = (scores(ROBIN, 0.40), scores(ROBIN, 0.41), scores(ROBIN, 0.45));
    let MatchDecision::NewUnlocalizableCall { call_id } = Detection::anchored(NODE_A, 30.0, &robin_a).decide(&mut matcher) else {
        panic!("a faint report alone is listed only")
    };
    assert_eq!(Detection::anchored(NODE_B, 30.001, &robin_b).decide(&mut matcher), MatchDecision::MergedInto { call_id }, "two phones are not enough");
    assert_eq!(Detection::anchored(NODE_C, 30.0015, &robin_c).decide(&mut matcher), MatchDecision::PromotedByAgreement { call_id });
    let call = matcher.call(call_id).expect("remembered");
    assert!(call.localizable && call.localizable_by_agreement);
    let member_scores: Vec<f32> = call.members.iter().map(|member| member.top_score).collect();
    assert_eq!(member_scores, vec![0.40, 0.41, 0.45], "agreement leaves every reported score as it was");
    assert_eq!(call.agreed_species_belief, scores(ROBIN, 0.45), "the belief is the agreeing reports' max, no higher");
}

/// One phone's overlapping windows on one call count as one phone.
#[test]
fn three_faint_reports_from_one_phone_do_not_agree() {
    let mut matcher = EventMatcher::default();
    let robin = scores(ROBIN, 0.45);
    let MatchDecision::NewUnlocalizableCall { call_id } = Detection::anchored(NODE_A, 30.0, &robin).decide(&mut matcher) else { panic!("listed only") };
    for centre_s in [30.5, 31.5] {
        let decision = Detection { centre_s, ..Detection::anchored(NODE_A, 30.0, &robin) }.decide(&mut matcher);
        assert_eq!(decision, MatchDecision::SameNodeDuplicateOf { call_id });
    }
    assert!(!matcher.call(call_id).expect("remembered").localizable);
}

#[test]
fn faint_agreement_needs_the_floor_one_label_and_compatible_onsets() {
    let config = MatcherConfig::default();
    let floor = config.faint_call_agreement.faint_report_floor_score;
    let (robin, robin_below_floor, wren) = (scores(ROBIN, 0.45), scores(ROBIN, floor - 0.05), scores(WREN, 0.45));
    let mut matcher = EventMatcher::default();
    let call_id = Detection::anchored(NODE_A, 30.0, &robin).decide(&mut matcher).call_id();
    Detection::anchored(NODE_B, 30.001, &robin).decide(&mut matcher);
    assert_eq!(Detection::anchored(NODE_C, 30.001, &robin_below_floor).decide(&mut matcher), MatchDecision::MergedInto { call_id }, "below the floor");

    let mut matcher = EventMatcher::default();
    let call_id = Detection::anchored(NODE_A, 40.0, &robin).decide(&mut matcher).call_id();
    Detection::anchored(NODE_B, 40.001, &robin).decide(&mut matcher);
    assert_eq!(Detection::anchored(NODE_C, 40.001, &wren).decide(&mut matcher), MatchDecision::MergedInto { call_id }, "a different label");

    // Each anchor is within the matching tolerance of the last, so all three
    // join one call, but together they span far more than the island delay.
    let mut matcher = EventMatcher::default();
    let call_id = Detection::anchored(NODE_A, 50.0, &robin).decide(&mut matcher).call_id();
    assert_eq!(Detection::anchored(NODE_B, 50.12, &robin).decide(&mut matcher), MatchDecision::MergedInto { call_id });
    assert_eq!(Detection::anchored(NODE_C, 50.24, &robin).decide(&mut matcher), MatchDecision::MergedInto { call_id }, "onsets spread too far to agree");
}

#[test]
fn a_withdrawn_agreement_leaves_the_call_listed_and_a_later_member_can_promote_it() {
    let mut matcher = EventMatcher::default();
    let robin = scores(ROBIN, 0.45);
    let call_id = Detection::anchored(NODE_A, 30.0, &robin).decide(&mut matcher).call_id();
    Detection::anchored(NODE_B, 30.001, &robin).decide(&mut matcher);
    assert_eq!(Detection::anchored(NODE_C, 30.001, &robin).decide(&mut matcher), MatchDecision::PromotedByAgreement { call_id });
    matcher.withdraw_agreement(call_id);
    assert!(!matcher.call(call_id).expect("remembered").localizable);
    // A joiner that is not itself an agreeing report never promotes, even
    // though the members already in the call still agree.
    let (robin_below_floor, wren) = (scores(ROBIN, 0.2), scores(WREN, 0.45));
    assert_eq!(Detection::anchored(NodeId(40), 30.001, &robin_below_floor).decide(&mut matcher), MatchDecision::MergedInto { call_id });
    assert_eq!(Detection::anchored(NodeId(50), 30.001, &wren).decide(&mut matcher), MatchDecision::MergedInto { call_id });
    assert!(!matcher.call(call_id).expect("remembered").localizable);
    assert_eq!(Detection::anchored(NodeId(60), 30.001, &robin).decide(&mut matcher), MatchDecision::PromotedByAgreement { call_id });
}

#[test]
fn a_bird_and_a_drone_in_one_window_keep_both_labels() {
    let mut matcher = EventMatcher::default();
    let (robin, drone, generic_bird) = (scores(ROBIN, 0.55), scores(DRONE_HEAD_DRONE_LABEL, 0.9), scores(YAMNET_BIRD_LABEL, 0.95));
    let call_id = Detection::anchored(NODE_A, 30.0, &robin).decide(&mut matcher).call_id();
    // The same window's other models fold into the call as duplicates.
    let drone_decision = Detection::anchored(NODE_A, 30.0, &drone).from_model(DRONE_HEAD_MODEL_ID).decide(&mut matcher);
    assert_eq!(drone_decision, MatchDecision::SameNodeDuplicateOf { call_id });
    Detection::anchored(NODE_A, 30.0, &generic_bird).from_model(YAMNET_MODEL_ID).decide(&mut matcher);
    Detection::anchored(NODE_B, 30.001, &scores(WREN, 0.7)).decide(&mut matcher);
    let families = matcher.call(call_id).expect("remembered").best_label_per_model_family();
    assert_eq!(
        families,
        vec![
            ModelFamilyBestLabel { classifier_model_id: BIRDNET_MODEL_ID, label_id: WREN, score: 0.7 },
            ModelFamilyBestLabel { classifier_model_id: DRONE_HEAD_MODEL_ID, label_id: DRONE_HEAD_DRONE_LABEL, score: 0.9 },
            ModelFamilyBestLabel { classifier_model_id: YAMNET_MODEL_ID, label_id: YAMNET_BIRD_LABEL, score: 0.95 },
        ],
        "the higher raw scores of the drone head and YAMNet displace no BirdNET label"
    );
}
