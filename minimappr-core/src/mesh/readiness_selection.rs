//! Which ready nodes contribute a clip when more answer yes than the cap
//! allows. Geometry decides; measured level only breaks near-ties.
//!
//! The classifying node is always in. The rest are picked greedily, one at
//! a time (max-min spacing): each remaining candidate is put in a tier,
//!
//! 1. known position at least `redundant_node_spacing_m` from every chosen
//!    node (adds baseline),
//! 2. unknown position (may or may not add baseline),
//! 3. known position beside a chosen node (repeats its arrival times),
//!
//! and within the best tier the pick is the candidate farthest from its
//! nearest chosen node. Contrast (`in_band_level_over_floor_db`, unmeasured
//! = 0 dB) decides only among candidates whose spacing is within
//! `readiness_spacing_tie_tolerance_fraction` of the best, where pick timing
//! sharpening with SNR is the only difference left. So a level never drops
//! a well-separated phone: a faint phone 60 m out is kept over six loud
//! phones beside the classifier. No level ever excludes a node; only a
//! verified contamination (`Detected`) does.
//!
//! When no chosen node has a known position (the classifier's own is
//! unknown), spacing is measured among the candidates themselves: the most
//! isolated known phone is picked first, and later picks measure from it.

use crate::protocol::detection_messages::{ReadinessAnswer, WindowContaminationCheck};
use crate::protocol::NodeId;

use super::config::ClipFetchConfig;

/// A readiness answer that may contribute a clip: in sync, still buffered,
/// and no contamination the node verified. `NotMeasured` keeps the node.
pub fn readiness_answer_is_usable(answer: &ReadinessAnswer) -> bool {
    answer.clock_in_sync
        && answer.audio_still_buffered
        && answer.speech != WindowContaminationCheck::Detected
        && answer.handling_noise != WindowContaminationCheck::Detected
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReadinessCandidate {
    pub node_id: NodeId,
    /// `None` when the node could not measure its window.
    pub in_band_level_over_floor_db: Option<f32>,
    pub position_m: Option<[f64; 3]>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ReadinessSelection {
    pub selected: Vec<NodeId>,
    pub excluded_by_cap: Vec<NodeId>,
}

fn horizontal_distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// Higher ranks first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PlacementTier {
    KnownBesideChosenNode,
    UnknownPosition,
    KnownAddsBaseline,
}

/// Where a candidate sits relative to the nodes chosen so far: its tier
/// and, when known, its spacing (∞ when nothing known to measure from).
fn placement(
    candidate: &ReadinessCandidate,
    chosen_positions: &[[f64; 3]],
    remaining: &[ReadinessCandidate],
    config: &ClipFetchConfig,
) -> (PlacementTier, Option<f64>) {
    let Some(position) = candidate.position_m else {
        return (PlacementTier::UnknownPosition, None);
    };
    let nearest_m = |others: &mut dyn Iterator<Item = [f64; 3]>| {
        others.map(|other| horizontal_distance(other, position)).fold(f64::INFINITY, f64::min)
    };
    if chosen_positions.is_empty() {
        let isolation_m = nearest_m(&mut remaining.iter().filter(|other| other.node_id != candidate.node_id).filter_map(|other| other.position_m));
        return (PlacementTier::KnownAddsBaseline, Some(isolation_m));
    }
    let spacing_m = nearest_m(&mut chosen_positions.iter().copied());
    let tier = if spacing_m >= config.redundant_node_spacing_m {
        PlacementTier::KnownAddsBaseline
    } else {
        PlacementTier::KnownBesideChosenNode
    };
    (tier, Some(spacing_m))
}

fn contrast_db(candidate: &ReadinessCandidate) -> f64 {
    candidate.in_band_level_over_floor_db.map_or(0.0, f64::from)
}

/// Index of the next pick in `remaining` (non-empty).
fn next_pick(chosen_positions: &[[f64; 3]], remaining: &[ReadinessCandidate], config: &ClipFetchConfig) -> usize {
    let placements: Vec<(PlacementTier, Option<f64>)> =
        remaining.iter().map(|candidate| placement(candidate, chosen_positions, remaining, config)).collect();
    let best_tier = placements.iter().map(|(tier, _)| *tier).max().expect("non-empty");
    let best_spacing_m = placements
        .iter()
        .filter(|(tier, _)| *tier == best_tier)
        .filter_map(|(_, spacing_m)| *spacing_m)
        .fold(f64::NEG_INFINITY, f64::max);
    let spacing_floor_m = if best_spacing_m.is_finite() {
        best_spacing_m * (1.0 - config.readiness_spacing_tie_tolerance_fraction)
    } else {
        best_spacing_m
    };
    (0..remaining.len())
        .filter(|&index| {
            let (tier, spacing_m) = placements[index];
            tier == best_tier && spacing_m.is_none_or(|metres| metres >= spacing_floor_m)
        })
        .max_by(|&a, &b| {
            contrast_db(&remaining[a])
                .total_cmp(&contrast_db(&remaining[b]))
                .then(remaining[b].node_id.cmp(&remaining[a].node_id))
        })
        .expect("the best tier has a member")
}

/// `cap` counts the classifying node.
pub fn select_clip_nodes(
    classifier: &ReadinessCandidate,
    ready_others: &[ReadinessCandidate],
    cap: usize,
    config: &ClipFetchConfig,
) -> ReadinessSelection {
    let mut selected = vec![classifier.node_id];
    let mut chosen_positions: Vec<[f64; 3]> = classifier.position_m.into_iter().collect();
    let mut remaining: Vec<ReadinessCandidate> = ready_others
        .iter()
        .filter(|candidate| candidate.node_id != classifier.node_id)
        .cloned()
        .collect();
    while selected.len() < cap && !remaining.is_empty() {
        let picked = remaining.remove(next_pick(&chosen_positions, &remaining, config));
        selected.push(picked.node_id);
        chosen_positions.extend(picked.position_m);
    }
    ReadinessSelection {
        selected,
        excluded_by_cap: remaining.iter().map(|candidate| candidate.node_id).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: u32, level: f32, x: f64) -> ReadinessCandidate {
        candidate_at(id, level, x, 0.0)
    }

    fn candidate_at(id: u32, level: f32, x: f64, y: f64) -> ReadinessCandidate {
        ReadinessCandidate {
            node_id: NodeId(id),
            in_band_level_over_floor_db: Some(level),
            position_m: Some([x, y, 1.4]),
        }
    }

    fn unplaced(id: u32, level: f32) -> ReadinessCandidate {
        ReadinessCandidate { position_m: None, ..candidate(id, level, 0.0) }
    }

    fn answer(handling_noise: WindowContaminationCheck, speech: WindowContaminationCheck) -> ReadinessAnswer {
        ReadinessAnswer {
            query_id: 1,
            node_id: NodeId(1),
            clock_in_sync: true,
            audio_still_buffered: true,
            speech,
            handling_noise,
            in_band_level_over_floor_db: None,
        }
    }

    #[test]
    fn only_detected_contamination_excludes_and_unmeasured_level_is_kept() {
        use WindowContaminationCheck::{Clear, Detected, NotMeasured};
        assert!(readiness_answer_is_usable(&answer(NotMeasured, NotMeasured)));
        assert!(readiness_answer_is_usable(&answer(Clear, NotMeasured)));
        assert!(!readiness_answer_is_usable(&answer(Detected, Clear)));
        assert!(!readiness_answer_is_usable(&answer(Clear, Detected)));
    }

    #[test]
    fn quiet_well_placed_phone_beats_loud_phone_beside_the_classifier() {
        let classifier = candidate(0, 30.0, 0.0);
        let loud_beside_classifier = candidate(1, 30.0, 0.5);
        let faint_far = candidate(2, 3.0, 40.0);
        let selection = select_clip_nodes(&classifier, &[loud_beside_classifier, faint_far], 2, &ClipFetchConfig::default());
        assert_eq!(selection.selected, vec![NodeId(0), NodeId(2)]);
        assert_eq!(selection.excluded_by_cap, vec![NodeId(1)]);
    }

    #[test]
    fn unmeasured_level_ranks_as_no_contrast_not_as_clean() {
        let classifier = candidate(0, 30.0, 0.0);
        let measured = candidate(1, 4.0, 5.0);
        let unmeasured = ReadinessCandidate { in_band_level_over_floor_db: None, ..candidate(2, 0.0, 5.0) };
        let selection = select_clip_nodes(&classifier, &[unmeasured, measured], 2, &ClipFetchConfig::default());
        assert_eq!(selection.selected, vec![NodeId(0), NodeId(1)]);
    }

    #[test]
    fn cap_keeps_classifier_loudest_and_spread() {
        let classifier = candidate(0, 20.0, 0.0);
        let others: Vec<_> = (1..8).map(|id| candidate(id, 10.0 + id as f32, id as f64)).collect();
        let selection = select_clip_nodes(&classifier, &others, 6, &ClipFetchConfig::default());
        assert_eq!(selection.selected.len(), 6);
        assert_eq!(selection.selected[0], NodeId(0));
        assert_eq!(selection.excluded_by_cap.len(), 2);
        assert!(selection.selected.contains(&NodeId(7)));
    }

    /// Seven answers for a cap of 6: six loud phones within 8 m of the
    /// classifier and one faint phone 60 m out. Geometry keeps the far one.
    #[test]
    fn faint_far_phone_is_kept_over_loud_near_phones_when_over_the_cap() {
        let classifier = candidate(0, 30.0, 0.0);
        let mut others: Vec<_> = (1..=6)
            .map(|id| {
                let angle = id as f64 * std::f64::consts::TAU / 6.0;
                candidate_at(id, 30.0, 6.0 * angle.cos(), 6.0 * angle.sin())
            })
            .collect();
        others.push(candidate(7, 3.0, 60.0));
        let selection = select_clip_nodes(&classifier, &others, 6, &ClipFetchConfig::default());
        assert_eq!(selection.selected[1], NodeId(7), "{selection:?}");
        assert_eq!(selection.excluded_by_cap.len(), 2);
    }

    #[test]
    fn contrast_decides_only_within_the_spacing_tolerance() {
        let classifier = candidate(0, 30.0, 0.0);
        let config = ClipFetchConfig::default();
        let near_tie = select_clip_nodes(&classifier, &[candidate(1, 3.0, 20.0), candidate(2, 25.0, 19.0)], 2, &config);
        assert_eq!(near_tie.selected, vec![NodeId(0), NodeId(2)]);
        let clearly_farther = select_clip_nodes(&classifier, &[candidate(1, 3.0, 20.0), candidate(2, 25.0, 10.0)], 2, &config);
        assert_eq!(clearly_farther.selected, vec![NodeId(0), NodeId(1)]);
    }

    #[test]
    fn unknown_position_ranks_after_known_baseline_and_before_a_redundant_phone() {
        let classifier = candidate(0, 30.0, 0.0);
        let others = [unplaced(1, 40.0), candidate(2, 3.0, 10.0), candidate(3, 40.0, 0.5)];
        let selection = select_clip_nodes(&classifier, &others, 4, &ClipFetchConfig::default());
        assert_eq!(selection.selected, vec![NodeId(0), NodeId(2), NodeId(1), NodeId(3)]);
    }

    #[test]
    fn unknown_classifier_position_falls_back_to_spacing_among_candidates() {
        let classifier = unplaced(0, 30.0);
        let others = [candidate(1, 40.0, 0.0), candidate(2, 40.0, 0.5), candidate(3, 3.0, 50.0), candidate(4, 35.0, 1.0)];
        let selection = select_clip_nodes(&classifier, &others, 3, &ClipFetchConfig::default());
        // The isolated faint phone first; then the loudest phone of the
        // cluster (all ~50 m from it, a spacing tie).
        assert_eq!(selection.selected, vec![NodeId(0), NodeId(3), NodeId(1)]);
    }
}
