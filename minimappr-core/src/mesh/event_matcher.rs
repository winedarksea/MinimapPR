//! Event matcher: turns detections into calls to localize.
//!
//! One detection above the localize-to-track score starts a call unless an
//! already pending or pulled window of the same island covers its time
//! (plan: the host does not re-trigger while a pulled window covers it);
//! then it merges into that call. The shared window serves every species
//! active in it, so that match is by time and island, not by species.
//!
//! A node's classification windows overlap (3 s windows cut ≥ 1.5 s apart),
//! so one call can be classified twice by one node: in an earlier window
//! that holds it whole and in the trigger's own window. Their centres are
//! too far apart for the coverage rule, so a second, narrower rule folds a
//! same-node, same-top-label detection into the call it duplicates
//! (`MatcherConfig::same_node_duplicate_centre_separation_s`). The call
//! keeps the first window, which is the earlier one (it is cut first), and
//! its clip fetch; the duplicate only adds its species to the belief.
//!
//! The fold applies only where the call can end as a couple bearing (the
//! caller sets `DetectionToMatch::fold_same_node_duplicates`). With three or
//! more nodes each call gets a fix, and duplicate fixes bind to one entity
//! by position; folding there only loses a second bird answering within the
//! separation (mesh-sim `countersinging_pair`: 1.6 s answers). A couple has
//! no position to dedupe by, so a duplicate would be a second cone.

use std::collections::VecDeque;

use crate::protocol::wire_codes::SpeciesScore;
use crate::protocol::NodeId;

/// Event matcher: which detections start a localization.
#[derive(Debug, Clone, PartialEq)]
pub struct MatcherConfig {
    /// Plan's "localize-to-track" threshold on the top species score.
    pub localize_to_track_score: f32,
    /// Pending calls beyond this drop the oldest (counted, never silent).
    pub pending_call_capacity: usize,
    /// Completed call windows remembered so a covered detection merges.
    pub remembered_window_count: usize,
    /// A detection from a node already in a remembered call, with the same
    /// top label and a window centre within this of that node's earlier
    /// report, is the same call seen through an overlapping window. The
    /// node's scheduler cuts windows ≥ window − pre-roll − post-trigger
    /// coverage (1.5 s) apart, and a call held whole by both windows puts
    /// their centres < window − pre-roll − call length apart (2.1 s for a
    /// 0.4 s call). 2 s matches the field app's display dedupe
    /// (`CoupleBearingSelection.kt`). Cost (couple islands only): a second
    /// call of one species within 2 s on one node is not localized on its own.
    pub same_node_duplicate_centre_separation_s: f64,
}

impl Default for MatcherConfig {
    fn default() -> Self {
        Self {
            localize_to_track_score: 0.5,
            pending_call_capacity: 8,
            remembered_window_count: 32,
            same_node_duplicate_centre_separation_s: 2.0,
        }
    }
}

/// One detection the matcher placed in a call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchedDetection {
    pub node_id: NodeId,
    pub centre_reference_s: f64,
    pub top_label_id: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CallWindow {
    pub call_id: u64,
    pub island_id: u32,
    pub centre_reference_s: f64,
    pub half_window_s: f64,
    /// Every detection placed in the call, the opening one first.
    pub members: Vec<MatchedDetection>,
}

/// A detection as the matcher sees it: window centre on the island clock.
#[derive(Debug, Clone, Copy)]
pub struct DetectionToMatch<'scores> {
    pub island_id: u32,
    pub node_id: NodeId,
    pub centre_reference_s: f64,
    pub half_window_s: f64,
    pub species_scores: &'scores [SpeciesScore],
    /// True when the node's clock domain holds at most a couple, so the call
    /// can only end as a couple bearing (see the module notes).
    pub fold_same_node_duplicates: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchDecision {
    NewCall { call_id: u64 },
    /// Covered by the call's shared window (any node, any species).
    MergedInto { call_id: u64 },
    /// The same node's overlapping window classified the same call again.
    SameNodeDuplicateOf { call_id: u64 },
    BelowThreshold,
}

#[derive(Debug, Clone, Default)]
pub struct EventMatcher {
    remembered: VecDeque<CallWindow>,
    next_call_id: u64,
}

pub fn top_score(scores: &[SpeciesScore]) -> f32 {
    scores.iter().map(|score| score.score).fold(0.0, f32::max)
}

pub fn top_label_id(scores: &[SpeciesScore]) -> Option<u32> {
    scores.iter().max_by(|a, b| a.score.total_cmp(&b.score)).map(|score| score.label_id)
}

/// Max-merge species beliefs from several detections of one call.
pub fn merge_species(belief: &mut Vec<SpeciesScore>, scores: &[SpeciesScore]) {
    for score in scores {
        match belief.iter_mut().find(|existing| existing.label_id == score.label_id) {
            Some(existing) => existing.score = existing.score.max(score.score),
            None => belief.push(score.clone()),
        }
    }
}

impl CallWindow {
    fn covers(&self, detection: &DetectionToMatch<'_>) -> bool {
        self.island_id == detection.island_id && (self.centre_reference_s - detection.centre_reference_s).abs() <= self.half_window_s
    }

    fn duplicated_by(&self, detection: &MatchedDetection, island_id: u32, config: &MatcherConfig) -> bool {
        self.island_id == island_id
            && detection.top_label_id.is_some()
            && self.members.iter().any(|member| {
                member.node_id == detection.node_id
                    && member.top_label_id == detection.top_label_id
                    && (member.centre_reference_s - detection.centre_reference_s).abs() <= config.same_node_duplicate_centre_separation_s
            })
    }
}

impl EventMatcher {
    pub fn decide(&mut self, detection: &DetectionToMatch<'_>, config: &MatcherConfig) -> MatchDecision {
        if top_score(detection.species_scores) < config.localize_to_track_score {
            return MatchDecision::BelowThreshold;
        }
        let matched = MatchedDetection {
            node_id: detection.node_id,
            centre_reference_s: detection.centre_reference_s,
            top_label_id: top_label_id(detection.species_scores),
        };
        // Members are recorded on every merge so a chain of overlapping
        // windows from one node keeps folding into the call it started.
        if let Some(window) = self.remembered.iter_mut().find(|window| window.covers(detection)) {
            window.members.push(matched);
            return MatchDecision::MergedInto { call_id: window.call_id };
        }
        let duplicate_of = if detection.fold_same_node_duplicates {
            self.remembered.iter_mut().find(|window| window.duplicated_by(&matched, detection.island_id, config))
        } else {
            None
        };
        if let Some(window) = duplicate_of {
            window.members.push(matched);
            return MatchDecision::SameNodeDuplicateOf { call_id: window.call_id };
        }
        self.next_call_id += 1;
        let call_id = self.next_call_id;
        self.remembered.push_back(CallWindow {
            call_id,
            island_id: detection.island_id,
            centre_reference_s: detection.centre_reference_s,
            half_window_s: detection.half_window_s,
            members: vec![matched],
        });
        while self.remembered.len() > config.remembered_window_count {
            self.remembered.pop_front();
        }
        MatchDecision::NewCall { call_id }
    }

    /// A successor host keeps numbering above every call it restored.
    pub fn reserve_call_ids_through(&mut self, highest_call_id: u64) {
        self.next_call_id = self.next_call_id.max(highest_call_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROBIN: u32 = 1;
    const WREN: u32 = 2;
    const NODE_A: NodeId = NodeId(10);
    const NODE_B: NodeId = NodeId(20);
    const HALF_WINDOW_S: f64 = 0.9;

    fn scores(label_id: u32, value: f32) -> Vec<SpeciesScore> {
        vec![SpeciesScore { label_id, score: value }]
    }

    fn decide_in(matcher: &mut EventMatcher, couple_island: bool, island_id: u32, node_id: NodeId, centre_s: f64, scores: &[SpeciesScore]) -> MatchDecision {
        let detection = DetectionToMatch {
            island_id,
            node_id,
            centre_reference_s: centre_s,
            half_window_s: HALF_WINDOW_S,
            species_scores: scores,
            fold_same_node_duplicates: couple_island,
        };
        matcher.decide(&detection, &MatcherConfig::default())
    }

    fn decide(matcher: &mut EventMatcher, island_id: u32, node_id: NodeId, centre_s: f64, scores: &[SpeciesScore]) -> MatchDecision {
        decide_in(matcher, true, island_id, node_id, centre_s, scores)
    }

    fn new_call(decision: MatchDecision) -> u64 {
        let MatchDecision::NewCall { call_id } = decision else { panic!("expected a new call, got {decision:?}") };
        call_id
    }

    #[test]
    fn covered_detections_merge_and_weak_ones_do_not_start_calls() {
        let mut matcher = EventMatcher::default();
        assert_eq!(decide(&mut matcher, 1, NODE_A, 10.0, &scores(ROBIN, 0.2)), MatchDecision::BelowThreshold);
        let call_id = new_call(decide(&mut matcher, 1, NODE_A, 10.0, &scores(ROBIN, 0.8)));
        assert_eq!(decide(&mut matcher, 1, NODE_B, 10.4, &scores(WREN, 0.7)), MatchDecision::MergedInto { call_id });
        new_call(decide(&mut matcher, 2, NODE_A, 10.4, &scores(ROBIN, 0.7)));
        new_call(decide(&mut matcher, 1, NODE_B, 13.0, &scores(ROBIN, 0.7)));
    }

    /// The FFI two-phone case: one node's earlier window (centre 26.42 s)
    /// holds the call whole, its trigger window (centre 28.04 s) holds it
    /// too. One call, not two.
    #[test]
    fn same_node_overlapping_window_with_same_label_folds_into_the_call() {
        let mut matcher = EventMatcher::default();
        let call_id = new_call(decide(&mut matcher, 1, NODE_A, 26.42, &scores(ROBIN, 0.82)));
        assert_eq!(decide(&mut matcher, 1, NODE_A, 28.04, &scores(ROBIN, 0.82)), MatchDecision::SameNodeDuplicateOf { call_id });
        // A third overlapping window chains off the folded one.
        assert_eq!(decide(&mut matcher, 1, NODE_A, 29.9, &scores(ROBIN, 0.7)), MatchDecision::SameNodeDuplicateOf { call_id });
    }

    #[test]
    fn duplicate_rule_needs_the_same_node_label_and_island_within_the_separation() {
        let mut matcher = EventMatcher::default();
        let separation_s = MatcherConfig::default().same_node_duplicate_centre_separation_s;
        new_call(decide(&mut matcher, 1, NODE_A, 26.42, &scores(ROBIN, 0.82)));
        new_call(decide(&mut matcher, 1, NODE_B, 28.04, &scores(ROBIN, 0.82)));
        new_call(decide(&mut matcher, 1, NODE_A, 50.0, &scores(ROBIN, 0.82)));
        new_call(decide(&mut matcher, 1, NODE_A, 51.6, &scores(WREN, 0.82)));
        new_call(decide(&mut matcher, 2, NODE_A, 51.6, &scores(ROBIN, 0.82)));
        new_call(decide(&mut matcher, 1, NODE_A, 70.0, &scores(ROBIN, 0.82)));
        new_call(decide(&mut matcher, 1, NODE_A, 70.0 + separation_s + 0.1, &scores(ROBIN, 0.82)));
    }

    /// Three or more nodes: each call gets its own fix, so a same-node
    /// window 1.6 s later stays its own call (a second bird answering).
    #[test]
    fn duplicate_rule_is_off_where_calls_get_fixes() {
        let mut matcher = EventMatcher::default();
        new_call(decide_in(&mut matcher, false, 1, NODE_A, 26.42, &scores(ROBIN, 0.82)));
        new_call(decide_in(&mut matcher, false, 1, NODE_A, 28.04, &scores(ROBIN, 0.82)));
    }
}
