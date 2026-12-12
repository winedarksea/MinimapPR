//! The two classifier stand-ins remote attribution runs the unchanged
//! cascade (`attribute_window_clusters`) with (package 10). The host has no
//! audio, so it runs the cascade twice: once with [`PlanningLocalizer`] to
//! learn which windows the cascade would classify (and with which onsets
//! masked), then, when the phones have answered, with
//! [`AnsweredRescoreLocalizer`] replaying their scores. The SNR-gradient
//! tier never reads the answer, so planning and replay take the same path.

use std::cell::RefCell;
use std::collections::BTreeMap;

use crate::onset_clustering::attribution_decision::{ClassifierAnswer, InterfererOnset};
use crate::protocol::detection_messages::LocoRescoredSpecies;
use crate::protocol::wire_codes::{RescoreOutcomeCode, SpeciesScore};

use super::call_pipeline_types::{CallFix, CallLocalizationRequest, ClipSetLocalizer, LocalizedCluster};

/// Label the planning pass hands the cascade; nothing reads it (the
/// gradient tier decides on levels, and planned masked reruns abstain).
const PLANNING_PLACEHOLDER_LABEL: &str = "planning";
/// Label of an empty answer: a non-species label, which LOCO never settles on.
const ABSTAINED_LABEL: &str = "unknown";

/// A cluster as the cascade passes it around: its classifying node and the
/// exact bits of its fix position (the clusters are copies of one list).
pub(super) type RescoreClusterKey = (u32, [u64; 3]);

pub(super) fn rescore_cluster_key(cluster: &LocalizedCluster) -> RescoreClusterKey {
    (cluster.classifying_node.0, cluster.fix.position_m.map(f64::to_bits))
}

/// Records what the cascade asks for; answers nothing it would trust.
#[derive(Default)]
pub(super) struct PlanningLocalizer {
    /// Clusters whose unmasked window the cascade classified.
    pub unmasked_asked: RefCell<Vec<RescoreClusterKey>>,
    /// Clusters the cascade reran with interferers masked, and those onsets.
    pub masked_asked: RefCell<BTreeMap<RescoreClusterKey, Vec<InterfererOnset>>>,
}

impl ClipSetLocalizer for PlanningLocalizer {
    fn localize(&self, _request: &CallLocalizationRequest) -> Result<CallFix, String> {
        Err("the planning localizer only classifies".to_string())
    }

    fn classify_cluster_window(
        &self,
        _request: &CallLocalizationRequest,
        cluster: &LocalizedCluster,
        masked: &[InterfererOnset],
    ) -> Option<(ClassifierAnswer, f64)> {
        let key = rescore_cluster_key(cluster);
        if masked.is_empty() {
            self.unmasked_asked.borrow_mut().push(key);
            let placeholder = ClassifierAnswer { label: PLANNING_PLACEHOLDER_LABEL.to_string(), confidence: 1.0, scores: Vec::new() };
            return Some((placeholder, 0.0));
        }
        self.masked_asked.borrow_mut().insert(key, masked.to_vec());
        None
    }

    /// Something is always masked while planning: the cascade goes on to
    /// its rerun, which is what records the onsets.
    fn masked_cell_fraction(&self, _request: &CallLocalizationRequest, _cluster: &LocalizedCluster, _masked: &[InterfererOnset]) -> f64 {
        1.0
    }
}

/// One phone's rescore of one cluster's window, as planned.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct PlannedRescore {
    pub key: RescoreClusterKey,
    pub masked_onsets: Vec<InterfererOnset>,
    pub answer: Option<LocoRescoredSpecies>,
}

/// Classifier answer from wire scores (inverse of `call_attribution::species_scores`).
fn classifier_answer(scores: &[SpeciesScore]) -> ClassifierAnswer {
    let mut ranked: Vec<(String, f64)> = scores.iter().map(|score| (score.label_id.to_string(), f64::from(score.score))).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    match ranked.first().cloned() {
        Some((label, confidence)) => ClassifierAnswer { label, confidence, scores: ranked },
        None => ClassifierAnswer { label: ABSTAINED_LABEL.to_string(), confidence: 0.0, scores: Vec::new() },
    }
}

/// Replays the phones' answers. A missing or failed answer classifies
/// nothing: the cluster stays unnamed, never given another's species.
pub(super) struct AnsweredRescoreLocalizer<'call> {
    pub rescores: Vec<&'call PlannedRescore>,
}

impl AnsweredRescoreLocalizer<'_> {
    fn scored(&self, cluster: &LocalizedCluster) -> Option<(&PlannedRescore, &LocoRescoredSpecies)> {
        let key = rescore_cluster_key(cluster);
        let rescore = self.rescores.iter().find(|rescore| rescore.key == key)?;
        let answer = rescore.answer.as_ref().filter(|answer| answer.outcome == RescoreOutcomeCode::Scored)?;
        Some((rescore, answer))
    }
}

impl ClipSetLocalizer for AnsweredRescoreLocalizer<'_> {
    fn localize(&self, _request: &CallLocalizationRequest) -> Result<CallFix, String> {
        Err("the replay localizer only classifies".to_string())
    }

    fn classify_cluster_window(
        &self,
        _request: &CallLocalizationRequest,
        cluster: &LocalizedCluster,
        masked: &[InterfererOnset],
    ) -> Option<(ClassifierAnswer, f64)> {
        let (rescore, answer) = self.scored(cluster)?;
        if masked.is_empty() {
            return (!answer.unmasked_scores.is_empty()).then(|| (classifier_answer(&answer.unmasked_scores), 0.0));
        }
        // Only the masking the phone actually ran answers a masked rerun.
        let as_planned = !rescore.masked_onsets.is_empty() && rescore.masked_onsets == masked;
        as_planned.then(|| (classifier_answer(&answer.masked_scores), f64::from(answer.masked_fraction)))
    }

    /// Without a matching masked answer the rerun must still run (and
    /// abstain): a zero here would keep the unmasked label as if the
    /// interferers were silent.
    fn masked_cell_fraction(&self, request: &CallLocalizationRequest, cluster: &LocalizedCluster, masked: &[InterfererOnset]) -> f64 {
        self.classify_cluster_window(request, cluster, masked).map_or(1.0, |(_, fraction)| fraction)
    }
}
