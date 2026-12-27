//! Event matcher: turns detections into calls.
//!
//! Every detection lands in a call. One at or above the localize-to-track
//! score makes its call localizable; a call whose members are all weaker is
//! listed (the host logs its `CallMembership`) but never localized, until a
//! strong detection joins and promotes it, or enough distinct phones agree
//! on it (`FaintCallAgreementConfig`: the faint, long-range call no single
//! phone is sure of). Agreement only makes the call eligible for a fix; it
//! never changes the scores the call carries.
//!
//! A detection carries its window's call onset (the anchor: the strongest
//! Stage-1 trigger) and the window's onset list, both on the island clock.
//! Matching runs in this order:
//!
//! 1. cross-node, anchor to anchor: within the island's largest delay
//!    (aperture / c) plus `onset_match_margin_s` → the same call;
//! 2. cross-node, anchor to onset list, same top label, same tolerance: a
//!    song whose loudest note differs per phone;
//! 3. same node, anchors within `same_node_anchor_tolerance_s`: one call cut
//!    into two overlapping windows (3 s windows ≥ 1.5 s apart), folded as a
//!    duplicate. A different anchor is a new call, however close in time:
//!    a second bird answering 1.6 s later stays its own call. This holds
//!    for any island size (no special case for two-phone islands: simulated
//!    and rendered-audio scenes matched with and without one);
//!
//! Rules 1 and 2 skip a call in which the detecting phone already has a
//! member with a different anchor (beyond `same_node_anchor_tolerance_s`):
//! one phone cannot hear one call at two onsets. Without this, a same-
//! species answer chains through the other phone: B's window lists both
//! calls' onsets, rule 2 folds B into the first call, and A's answer then
//! matches B's anchor by rule 1 (event_matcher_tests.rs reproduces it).
//! 4. when either side has no anchor (a hop window with no onset): the
//!    shared-window rule, i.e. a window centre within the call's half-window.
//!    The shared window serves every species active in it, so that match is
//!    by time and island, not by species.
//!
//! Known limit: a song longer than the node's window spacing gives one
//! anchor per window, so one long song can still list as several calls.
//!
//! Model families: each detection is one model's report (BirdNET, YAMNet,
//! the drone head) and its label ids live in that model's label space.
//! Reports of one window fold into one call whatever their model, and the
//! call keeps a best label per family (`best_label_per_model_family`): raw
//! scores of different models are never ranked against each other, so a
//! drone in a bird's window adds a label and displaces none.

use std::collections::VecDeque;

use crate::protocol::wire_codes::SpeciesScore;
use crate::protocol::NodeId;

use super::config::FaintCallAgreementConfig;

/// Event matcher: which detections form one call, and which localize.
#[derive(Debug, Clone, PartialEq)]
pub struct MatcherConfig {
    /// Plan's "localize-to-track" threshold on the top species score.
    pub localize_to_track_score: f32,
    /// Pending calls beyond this drop the oldest (counted, never silent).
    pub pending_call_capacity: usize,
    /// Calls remembered so a later detection of one can join it.
    pub remembered_window_count: usize,
    /// Cross-node anchors (or an anchor and an onset) of one call differ by
    /// at most the island's propagation delay; this margin on top absorbs
    /// Stage-1 onset timing (one 20 ms hop, plus trigger smoothing) and an
    /// echo picked as the strongest trigger on one phone.
    pub onset_match_margin_s: f64,
    /// Same node: a call cut into two windows has one trigger, so both
    /// anchors are the same device sample; this only absorbs the clock
    /// model moving between the two detections.
    pub same_node_anchor_tolerance_s: f64,
    /// Second route to localization for calls with no strong report.
    pub faint_call_agreement: FaintCallAgreementConfig,
}

impl Default for MatcherConfig {
    fn default() -> Self {
        Self {
            localize_to_track_score: 0.5,
            pending_call_capacity: 8,
            remembered_window_count: 32,
            onset_match_margin_s: 0.15,
            same_node_anchor_tolerance_s: 0.03,
            faint_call_agreement: FaintCallAgreementConfig::default(),
        }
    }
}

/// One detection the matcher placed in a call.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchedDetection {
    pub node_id: NodeId,
    /// The reporting model (its family's label space).
    pub classifier_model_id: u16,
    pub centre_reference_s: f64,
    pub top_label_id: Option<u32>,
    pub top_score: f32,
    /// The detection's own scores, so an agreed call's belief is the
    /// max-merge over its agreeing members.
    pub species_scores: Vec<SpeciesScore>,
    pub anchor_reference_s: Option<f64>,
    pub onset_reference_s: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CallWindow {
    pub call_id: u64,
    pub island_id: u32,
    pub centre_reference_s: f64,
    pub half_window_s: f64,
    /// Every detection placed in the call, the opening one first.
    pub members: Vec<MatchedDetection>,
    /// Some member reached the localize-to-track score, or the members
    /// agreed (`localizable_by_agreement`).
    pub localizable: bool,
    /// Localizable only through faint-call agreement (no strong member when
    /// it was promoted): the host fetches its clips from the route's budget.
    pub localizable_by_agreement: bool,
    /// Max-merge of the agreeing members' scores at promotion (empty
    /// unless `localizable_by_agreement`): never above their own max.
    pub agreed_species_belief: Vec<SpeciesScore>,
    /// Holds only listed-only detections (`DetectionToMatch::listed_only`).
    pub listed_only: bool,
}

/// One model family's strongest label on a call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelFamilyBestLabel {
    pub classifier_model_id: u16,
    pub label_id: u32,
    pub score: f32,
}

/// Each family's strongest member top label, in order of the family's first
/// report; a score competes only within its own family.
pub fn best_label_per_model_family(members: impl IntoIterator<Item = (u16, Option<u32>, f32)>) -> Vec<ModelFamilyBestLabel> {
    let mut best: Vec<ModelFamilyBestLabel> = Vec::new();
    for (classifier_model_id, label_id, score) in members {
        let Some(label_id) = label_id else { continue };
        match best.iter_mut().find(|family| family.classifier_model_id == classifier_model_id) {
            Some(family) if score > family.score => *family = ModelFamilyBestLabel { classifier_model_id, label_id, score },
            Some(_) => {}
            None => best.push(ModelFamilyBestLabel { classifier_model_id, label_id, score }),
        }
    }
    best
}

impl CallWindow {
    /// Each model family's best label among the call's members.
    pub fn best_label_per_model_family(&self) -> Vec<ModelFamilyBestLabel> {
        best_label_per_model_family(self.members.iter().map(|member| (member.classifier_model_id, member.top_label_id, member.top_score)))
    }

    /// The call onset: the earliest member anchor (the nearest phone hears
    /// the call first). None when no member carried one.
    pub fn onset_reference_s(&self) -> Option<f64> {
        self.members.iter().filter_map(|member| member.anchor_reference_s).reduce(f64::min)
    }
}

/// A detection as the matcher sees it, on the island reference clock.
#[derive(Debug, Clone, Copy)]
pub struct DetectionToMatch<'detection> {
    pub island_id: u32,
    pub node_id: NodeId,
    pub classifier_model_id: u16,
    pub centre_reference_s: f64,
    pub half_window_s: f64,
    pub species_scores: &'detection [SpeciesScore],
    pub anchor_reference_s: Option<f64>,
    pub onset_reference_s: &'detection [f64],
    /// The island's largest propagation delay (aperture / c).
    pub island_delay_s: f64,
    /// Fold it with its own kind only and never localize it
    /// (`regionally_uncertain_labels`).
    pub listed_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatchDecision {
    /// A strong detection opened a call: localize it.
    NewCall { call_id: u64 },
    /// A weak detection opened a call that is listed, not localized.
    NewUnlocalizableCall { call_id: u64 },
    /// Joined a call another node opened (rules 1, 2 or 4).
    MergedInto { call_id: u64 },
    /// The same node's overlapping window classified the call again (rule 3).
    SameNodeDuplicateOf { call_id: u64 },
    /// The first strong detection of a call that was only weak: localize now.
    PromotedToLocalizable { call_id: u64 },
    /// Weak members from enough distinct phones agree on one call: localize
    /// now, from the agreement route's clip budget.
    PromotedByAgreement { call_id: u64 },
}

impl MatchDecision {
    pub fn call_id(self) -> u64 {
        match self {
            Self::NewCall { call_id }
            | Self::NewUnlocalizableCall { call_id }
            | Self::MergedInto { call_id }
            | Self::SameNodeDuplicateOf { call_id }
            | Self::PromotedToLocalizable { call_id }
            | Self::PromotedByAgreement { call_id } => call_id,
        }
    }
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

/// Which rule placed a detection (rule order in the module notes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchRule {
    CrossNodeAnchor,
    CrossNodeOnsetList,
    SameNodeAnchor,
    SharedWindowCoverage,
}

const RULES_IN_ORDER: [MatchRule; 4] = [MatchRule::CrossNodeAnchor, MatchRule::CrossNodeOnsetList, MatchRule::SameNodeAnchor, MatchRule::SharedWindowCoverage];

/// The smallest of `distances` within `limit_s`.
fn closest_within(distances: impl Iterator<Item = f64>, limit_s: f64) -> Option<f64> {
    distances.filter(|distance| *distance <= limit_s).reduce(f64::min)
}

/// The detecting phone already holds a member of `window` anchored on a
/// different trigger, so the window cannot be the detection's call.
fn detecting_node_has_a_different_anchor(window: &CallWindow, detection: &DetectionToMatch<'_>, config: &MatcherConfig) -> bool {
    let Some(anchor) = detection.anchor_reference_s else { return false };
    window
        .members
        .iter()
        .filter(|member| member.node_id == detection.node_id)
        .filter_map(|member| member.anchor_reference_s)
        .any(|other| (other - anchor).abs() > config.same_node_anchor_tolerance_s)
}

/// How far (anchor distance) `rule` places `detection` in `window`; None
/// when the rule does not apply.
fn rule_distance(window: &CallWindow, detection: &DetectionToMatch<'_>, rule: MatchRule, config: &MatcherConfig) -> Option<f64> {
    if window.island_id != detection.island_id || window.listed_only != detection.listed_only {
        return None;
    }
    let cross_node_tolerance_s = detection.island_delay_s + config.onset_match_margin_s;
    let anchor = detection.anchor_reference_s;
    let other_nodes = window.members.iter().filter(|member| member.node_id != detection.node_id);
    let cross_node_rule = matches!(rule, MatchRule::CrossNodeAnchor | MatchRule::CrossNodeOnsetList);
    if cross_node_rule && detecting_node_has_a_different_anchor(window, detection, config) {
        return None;
    }
    match rule {
        MatchRule::CrossNodeAnchor => {
            let anchor = anchor?;
            closest_within(other_nodes.filter_map(|member| member.anchor_reference_s.map(|other| (other - anchor).abs())), cross_node_tolerance_s)
        }
        MatchRule::CrossNodeOnsetList => {
            let anchor = anchor?;
            let label = top_label_id(detection.species_scores)?;
            let distances = other_nodes.filter(|member| member.top_label_id == Some(label)).flat_map(|member| {
                let our_anchor_on_their_onsets = member.onset_reference_s.iter().map(move |onset| (onset - anchor).abs());
                let their_anchor_on_our_onsets =
                    member.anchor_reference_s.into_iter().flat_map(|other| detection.onset_reference_s.iter().map(move |onset| (onset - other).abs()));
                our_anchor_on_their_onsets.chain(their_anchor_on_our_onsets)
            });
            closest_within(distances, cross_node_tolerance_s)
        }
        MatchRule::SameNodeAnchor => {
            let anchor = anchor?;
            let same_node = window.members.iter().filter(|member| member.node_id == detection.node_id);
            closest_within(same_node.filter_map(|member| member.anchor_reference_s.map(|other| (other - anchor).abs())), config.same_node_anchor_tolerance_s)
        }
        MatchRule::SharedWindowCoverage => {
            let either_anchorless = anchor.is_none() || window.onset_reference_s().is_none();
            let covered = (window.centre_reference_s - detection.centre_reference_s).abs() <= window.half_window_s;
            (either_anchorless && covered).then_some(0.0)
        }
    }
}

/// Faint-call agreement, decided by the member that just joined (the last
/// one): it must itself report at or above the floor with an anchor, and,
/// with the other members of its top label at or above the floor, make up
/// enough distinct phones whose anchors fit in one span of the island delay
/// plus the margin and include its own. Anchorless members never count:
/// without an onset there is nothing to agree on. A phone's overlapping
/// windows count once. Returns the agreeing members' indices.
fn faint_agreement_with_joiner(window: &CallWindow, island_delay_s: f64, config: &FaintCallAgreementConfig) -> Option<Vec<usize>> {
    if !config.enabled || config.minimum_distinct_reporting_nodes == 0 {
        return None;
    }
    let qualifies = |member: &MatchedDetection| member.top_score >= config.faint_report_floor_score && member.anchor_reference_s.is_some();
    let joiner = window.members.last().filter(|joiner| qualifies(joiner))?;
    let (joiner_label, joiner_anchor_s) = (joiner.top_label_id?, joiner.anchor_reference_s?);
    let anchor_span_s = island_delay_s + config.onset_compatibility_margin_s;
    let mut same_label: Vec<(usize, f64, NodeId)> = window
        .members
        .iter()
        .enumerate()
        .filter(|(_, member)| qualifies(member) && member.top_label_id == Some(joiner_label))
        .filter_map(|(index, member)| Some((index, member.anchor_reference_s?, member.node_id)))
        .collect();
    same_label.sort_by(|a, b| a.1.total_cmp(&b.1));
    // Every span [start, start + span] that holds the joiner's anchor.
    same_label.iter().filter(|(_, start_s, _)| *start_s <= joiner_anchor_s && joiner_anchor_s - start_s <= anchor_span_s).find_map(|(_, start_s, _)| {
        let in_span: Vec<&(usize, f64, NodeId)> = same_label.iter().filter(|(_, anchor_s, _)| anchor_s >= start_s && anchor_s - start_s <= anchor_span_s).collect();
        let mut nodes: Vec<NodeId> = in_span.iter().map(|(_, _, node)| *node).collect();
        nodes.sort();
        nodes.dedup();
        (nodes.len() >= config.minimum_distinct_reporting_nodes).then(|| in_span.iter().map(|(index, _, _)| *index).collect())
    })
}

impl EventMatcher {
    /// The first rule that places the detection, and the closest call it
    /// places it in.
    fn find_call(&self, detection: &DetectionToMatch<'_>, config: &MatcherConfig) -> Option<(usize, MatchRule)> {
        RULES_IN_ORDER.into_iter().find_map(|rule| {
            self.remembered
                .iter()
                .enumerate()
                .filter_map(|(index, window)| rule_distance(window, detection, rule, config).map(|distance| (index, distance)))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(index, _)| (index, rule))
        })
    }

    pub fn decide(&mut self, detection: &DetectionToMatch<'_>, config: &MatcherConfig) -> MatchDecision {
        let strong = !detection.listed_only && top_score(detection.species_scores) >= config.localize_to_track_score;
        let matched = MatchedDetection {
            node_id: detection.node_id,
            classifier_model_id: detection.classifier_model_id,
            centre_reference_s: detection.centre_reference_s,
            top_label_id: top_label_id(detection.species_scores),
            top_score: top_score(detection.species_scores),
            species_scores: detection.species_scores.to_vec(),
            anchor_reference_s: detection.anchor_reference_s,
            onset_reference_s: detection.onset_reference_s.to_vec(),
        };
        if let Some((index, rule)) = self.find_call(detection, config) {
            // Members are recorded on every join so a chain of overlapping
            // windows keeps folding into the call it started.
            let window = &mut self.remembered[index];
            window.members.push(matched);
            let call_id = window.call_id;
            if strong && !window.localizable {
                window.localizable = true;
                // The strong detection's window, not a weak opener's, is
                // the call's shared window from here on.
                window.centre_reference_s = detection.centre_reference_s;
                window.half_window_s = detection.half_window_s;
                return MatchDecision::PromotedToLocalizable { call_id };
            }
            let agreeing = if window.localizable || window.listed_only { None } else { faint_agreement_with_joiner(window, detection.island_delay_s, &config.faint_call_agreement) };
            if let Some(agreeing_member_indices) = agreeing {
                // The call's shared window stays where it opened: an agreed
                // call has anchors, so its clip is onset-centred anyway.
                let mut belief = Vec::new();
                for member_index in agreeing_member_indices {
                    merge_species(&mut belief, &window.members[member_index].species_scores);
                }
                window.localizable = true;
                window.localizable_by_agreement = true;
                window.agreed_species_belief = belief;
                return MatchDecision::PromotedByAgreement { call_id };
            }
            return match rule {
                MatchRule::SameNodeAnchor => MatchDecision::SameNodeDuplicateOf { call_id },
                _ => MatchDecision::MergedInto { call_id },
            };
        }
        let call_id = self.allocate_call_id();
        self.remembered.push_back(CallWindow {
            call_id,
            island_id: detection.island_id,
            centre_reference_s: detection.centre_reference_s,
            half_window_s: detection.half_window_s,
            members: vec![matched],
            localizable: strong,
            localizable_by_agreement: false,
            agreed_species_belief: Vec::new(),
            listed_only: detection.listed_only,
        });
        // Per kind, so listed-only calls never age out one that can be tracked.
        // At least the call just opened stays remembered: callers read it back.
        let is_same_kind = |window: &CallWindow| window.listed_only == detection.listed_only;
        if self.remembered.iter().filter(|window| is_same_kind(window)).count() > config.remembered_window_count.max(1) {
            if let Some(oldest) = self.remembered.iter().position(is_same_kind) {
                self.remembered.remove(oldest);
            }
        }
        if strong {
            MatchDecision::NewCall { call_id }
        } else {
            MatchDecision::NewUnlocalizableCall { call_id }
        }
    }

    /// A call id for a detection that cannot be matched (its node has no
    /// island or clock yet): it is listed alone and never localized.
    pub fn allocate_call_id(&mut self) -> u64 {
        self.next_call_id += 1;
        self.next_call_id
    }

    /// Turns remembered calls of nothing but such members into listed-only
    /// ones. One already sent to localization stays localizable.
    pub fn list_only_calls_where_every_member(&mut self, is_listed_only: impl Fn(&MatchedDetection) -> bool) {
        for window in &mut self.remembered {
            window.listed_only |= window.members.iter().all(&is_listed_only);
        }
    }

    /// The host had no clip budget for an agreed call: it goes back to
    /// listed-only, and a later agreeing member may promote it again.
    pub fn withdraw_agreement(&mut self, call_id: u64) {
        if let Some(window) = self.remembered.iter_mut().find(|window| window.call_id == call_id && window.localizable_by_agreement) {
            window.localizable = false;
            window.localizable_by_agreement = false;
            window.agreed_species_belief.clear();
        }
    }

    /// A remembered call (None once it has aged out).
    pub fn call(&self, call_id: u64) -> Option<&CallWindow> {
        self.remembered.iter().find(|window| window.call_id == call_id)
    }

    /// A successor host keeps numbering above every call it restored.
    pub fn reserve_call_ids_through(&mut self, highest_call_id: u64) {
        self.next_call_id = self.next_call_id.max(highest_call_id);
    }
}

#[cfg(test)]
#[path = "event_matcher_tests.rs"]
mod tests;
