//! Which ready nodes contribute a clip when more answer yes than the cap
//! allows (plan: "best in-band SNR and spread kept; the rest counted").
//!
//! The classifying node is always in. The rest are picked greedily, one at
//! a time, by the pair
//!
//! `(spread_m ≥ redundant_node_spacing_m,
//!   contrast_db + min(spread_m × spread_bonus_db_per_m, spread_bonus_cap_db))`
//!
//! compared lexicographically. `spread_m` is the horizontal distance to the
//! nearest node already chosen (no position: counts as new baseline, no
//! bonus). `contrast_db` is the node's measured in-band level over its own
//! noise floor; an unmeasured level counts 0 dB (no evidence, not a guess
//! of clean). A phone beside a chosen one repeats that phone's arrival
//! times and adds almost no geometry however loud it is, so a quiet but
//! well-placed phone outranks it. Among phones that each add baseline,
//! contrast still leads, since pick timing keeps sharpening with SNR. Level
//! only ranks; it never excludes a node. Only a verified contamination
//! (`Detected`) excludes a node.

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

/// `cap` counts the classifying node.
pub fn select_clip_nodes(
    classifier: &ReadinessCandidate,
    ready_others: &[ReadinessCandidate],
    cap: usize,
    config: &ClipFetchConfig,
) -> ReadinessSelection {
    let mut chosen = vec![classifier.clone()];
    let mut remaining: Vec<ReadinessCandidate> = ready_others
        .iter()
        .filter(|candidate| candidate.node_id != classifier.node_id)
        .cloned()
        .collect();
    while chosen.len() < cap && !remaining.is_empty() {
        // (adds new baseline, level + spread bonus): lexicographic, so a
        // phone beside a chosen one ranks after every phone that is not.
        let score = |candidate: &ReadinessCandidate| {
            let spread_m = candidate.position_m.and_then(|position| {
                chosen
                    .iter()
                    .filter_map(|picked| picked.position_m.map(|p| horizontal_distance(p, position)))
                    .min_by(f64::total_cmp)
            });
            let adds_new_baseline = spread_m.is_none_or(|metres| metres >= config.redundant_node_spacing_m);
            let bonus = spread_m.map_or(0.0, |metres| (metres * config.spread_bonus_db_per_m).min(config.spread_bonus_cap_db));
            let contrast_db = candidate.in_band_level_over_floor_db.map_or(0.0, f64::from);
            (adds_new_baseline, contrast_db + bonus)
        };
        let best = (0..remaining.len())
            .max_by(|&a, &b| {
                let (a_new, a_db) = score(&remaining[a]);
                let (b_new, b_db) = score(&remaining[b]);
                a_new
                    .cmp(&b_new)
                    .then(a_db.total_cmp(&b_db))
                    .then(remaining[b].node_id.cmp(&remaining[a].node_id))
            })
            .expect("non-empty");
        chosen.push(remaining.remove(best));
    }
    ReadinessSelection {
        selected: chosen.iter().map(|candidate| candidate.node_id).collect(),
        excluded_by_cap: remaining.iter().map(|candidate| candidate.node_id).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: u32, level: f32, x: f64) -> ReadinessCandidate {
        ReadinessCandidate {
            node_id: NodeId(id),
            in_band_level_over_floor_db: Some(level),
            position_m: Some([x, 0.0, 1.4]),
        }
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
}
