//! Labels the range model calls unlikely where the session is. A detection
//! led by one of them below the unusual-species score is listed as a call of
//! its own kind and kept out of everything else the host does with a
//! detection: it never joins, names or localizes another call, asks for a
//! clip, feeds a bird entity or brings a chirp round forward.
//!
//! A phone knows them from its own range model, set by its shell for the
//! region the session shares, or from another phone: a detection carries the
//! mark `DetectionEvent::regionally_unlikely_in`, so a phone without the
//! model treats the species like every other. A mark speaks for its label in
//! the whole session, because the region is shared, and only for the region it
//! names: a new region ends the marks of the old one, and a report that comes
//! in after the change, still marked for the old region, marks nothing.

use std::collections::HashSet;

use crate::protocol::detection_messages::DetectionEvent;
use crate::protocol::session_settings_messages::SessionRegion;
use crate::protocol::wire_codes::SpeciesScore;
use crate::protocol::FieldMessage;

use super::event_matcher::{top_label_id, top_score};

/// For a phone whose shell set none; the Field app's own default.
pub const DEFAULT_UNUSUAL_SPECIES_REPORT_SCORE: f32 = 0.7;

#[derive(Debug, Clone, PartialEq)]
pub struct RegionallyUncertainLabels {
    unlikely_label_ids: HashSet<u32>,
    /// Where this phone's range model ran for them.
    own_region: Option<SessionRegion>,
    /// From this score an unlikely species is an ordinary detection.
    unusual_species_report_score: f32,
    /// Labels some phone's report was marked with for `session_region`.
    marked_label_ids: HashSet<u32>,
    /// As last logged.
    session_region: Option<SessionRegion>,
}

impl Default for RegionallyUncertainLabels {
    fn default() -> Self {
        Self::new([], DEFAULT_UNUSUAL_SPECIES_REPORT_SCORE, None)
    }
}

impl RegionallyUncertainLabels {
    /// `own_region`: as the session's settings name it; None marks no report.
    pub fn new(unlikely_label_ids: impl IntoIterator<Item = u32>, unusual_species_report_score: f32, own_region: Option<SessionRegion>) -> Self {
        Self {
            unlikely_label_ids: unlikely_label_ids.into_iter().collect(),
            own_region,
            unusual_species_report_score,
            marked_label_ids: HashSet::new(),
            session_region: None,
        }
    }

    /// This phone's own list; what other phones marked stays.
    #[must_use]
    pub fn with_own_labels_of(&self, own: Self) -> Self {
        Self { marked_label_ids: self.marked_label_ids.clone(), session_region: self.session_region, ..own }
    }

    /// Takes in one record of the session log; true when a label became
    /// unlikely or stopped being it.
    pub fn observe_logged_record(&mut self, record: &FieldMessage) -> bool {
        match record {
            FieldMessage::SessionSettings(settings) => {
                if settings.region == self.session_region {
                    return false;
                }
                self.session_region = settings.region;
                let ends_marks = !self.marked_label_ids.is_empty();
                self.marked_label_ids.clear();
                ends_marks
            }
            FieldMessage::DetectionEvent(detection) => self.observe_mark(detection),
            _ => false,
        }
    }

    pub fn observe_mark(&mut self, detection: &DetectionEvent) -> bool {
        if detection.regionally_unlikely_in.is_none() || detection.regionally_unlikely_in != self.session_region {
            return false;
        }
        top_label_id(&detection.species_scores).is_some_and(|label| self.marked_label_ids.insert(label))
    }

    /// Place alone, whatever the score.
    pub fn is_unlikely_label(&self, label_id: u32) -> bool {
        self.unlikely_label_ids.contains(&label_id) || self.marked_label_ids.contains(&label_id)
    }

    /// The mark a report with these scores carries: the region its leading
    /// label is unlikely in. An own list names the region it was made for, so
    /// one that is out of date marks nothing for the session's new region.
    pub fn mark_for(&self, species_scores: &[SpeciesScore]) -> Option<SessionRegion> {
        let label = top_label_id(species_scores)?;
        if self.marked_label_ids.contains(&label) {
            return self.session_region;
        }
        self.own_region.filter(|_| self.unlikely_label_ids.contains(&label))
    }

    /// Probability and place decide, never the detection's level or contrast.
    pub fn is_uncertain(&self, species_scores: &[SpeciesScore]) -> bool {
        top_label_id(species_scores).is_some_and(|label| self.is_uncertain_label(label, top_score(species_scores)))
    }

    pub fn is_uncertain_label(&self, label_id: u32, score: f32) -> bool {
        score < self.unusual_species_report_score && self.is_unlikely_label(label_id)
    }
}

#[cfg(test)]
#[path = "regionally_uncertain_labels_tests.rs"]
pub(super) mod tests;
