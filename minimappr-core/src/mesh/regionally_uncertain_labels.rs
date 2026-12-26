//! Labels the range model calls unlikely where the session is. A detection
//! led by one of them below the unusual-species score is listed as a call of
//! its own kind and kept out of everything else the host does with a
//! detection: it never joins, names or localizes another call, asks for a
//! clip, feeds a bird entity or brings a chirp round forward.
//!
//! Every phone's shell sets the labels from the region the session shares,
//! so no wire field carries the verdict: the host sorts calls with them, and
//! each phone's session picture counts the uncertain calls apart.

use std::collections::HashSet;

use crate::protocol::wire_codes::SpeciesScore;

use super::event_matcher::{top_label_id, top_score};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RegionallyUncertainLabels {
    unlikely_label_ids: HashSet<u32>,
    /// From this score an unlikely species is an ordinary detection.
    unusual_species_report_score: f32,
}

impl RegionallyUncertainLabels {
    pub fn new(unlikely_label_ids: impl IntoIterator<Item = u32>, unusual_species_report_score: f32) -> Self {
        Self { unlikely_label_ids: unlikely_label_ids.into_iter().collect(), unusual_species_report_score }
    }

    /// Probability and place decide, never the detection's level or contrast.
    pub fn is_uncertain(&self, species_scores: &[SpeciesScore]) -> bool {
        top_label_id(species_scores).is_some_and(|label| self.is_uncertain_label(label, top_score(species_scores)))
    }

    pub fn is_uncertain_label(&self, label_id: u32, score: f32) -> bool {
        score < self.unusual_species_report_score && self.unlikely_label_ids.contains(&label_id)
    }
}
