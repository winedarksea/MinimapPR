//! What a person typed into the review of each detection, until it is saved.
//!
//! One draft per detection id. A detection without a loaded record has no draft
//! at all: nothing can be typed or saved then, so a save can never replace notes
//! that were not loaded yet. All forms of one detection share its draft.

use super::ReviewState;
use serde::Deserialize;
use std::collections::HashMap;

const NOT_STORED_REASON: &str = "the server does not have this review";
const UNKNOWN_LABEL_CATEGORY: &str = "unknown";

/// The review part of `GET /api/v1/detections/{id}` and of the answer to a save.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct SavedReview {
    pub label: Option<String>,
    pub label_category: Option<String>,
    #[serde(default)]
    pub review_state: ReviewState,
    pub review_label: Option<String>,
    pub review_label_category: Option<String>,
    pub review_notes: Option<String>,
    #[serde(default)]
    pub promote_to_training: bool,
    pub training_example_kind: Option<String>,
    /// When the review was last saved; `None` when it never was.
    pub review_updated_ns: Option<i64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrainingUse {
    #[default]
    NotIncluded,
    PositiveExample,
    NegativeExample,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReviewDraft {
    pub label: String,
    pub category: String,
    pub notes: String,
    pub training_use: TrainingUse,
}

impl ReviewDraft {
    pub fn from_saved(saved: &SavedReview) -> Self {
        let first_present = |first: &Option<String>, second: &Option<String>| first.clone().or_else(|| second.clone());
        Self {
            label: first_present(&saved.review_label, &saved.label).unwrap_or_default(),
            category: first_present(&saved.review_label_category, &saved.label_category)
                .unwrap_or_else(|| UNKNOWN_LABEL_CATEGORY.to_string()),
            notes: saved.review_notes.clone().unwrap_or_default(),
            training_use: match (saved.promote_to_training, saved.training_example_kind.as_deref()) {
                // Also without a promotion: a review that is not confirmed keeps the kind as a mark.
                (_, Some("negative")) => TrainingUse::NegativeExample,
                (_, Some("positive")) => TrainingUse::PositiveExample,
                (false, _) => TrainingUse::NotIncluded,
                // The server stores a promotion without a kind as positive.
                (true, _) => TrainingUse::PositiveExample,
            },
        }
    }
}

/// The parts of a draft that are merged separately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewField {
    /// With its category: one says what the other is, so they always move together.
    Label,
    Notes,
    TrainingUse,
}

impl ReviewField {
    const ALL: [Self; 3] = [Self::Label, Self::Notes, Self::TrainingUse];

    /// Space around a text is not stored, so it is no difference.
    fn differs_between(self, one: &ReviewDraft, other: &ReviewDraft) -> bool {
        match self {
            Self::Label => one.label.trim() != other.label.trim() || one.category.trim() != other.category.trim(),
            Self::Notes => one.notes.trim() != other.notes.trim(),
            Self::TrainingUse => one.training_use != other.training_use,
        }
    }

    fn copy(self, from: &ReviewDraft, to: &mut ReviewDraft) {
        match self {
            Self::Label => {
                to.label.clone_from(&from.label);
                to.category.clone_from(&from.category);
            }
            Self::Notes => to.notes.clone_from(&from.notes),
            Self::TrainingUse => to.training_use = from.training_use,
        }
    }
}

/// A draft as it was sent, with the decision made on it.
#[derive(Clone, Debug, PartialEq)]
struct SentReview {
    draft: ReviewDraft,
    decision: ReviewState,
}

impl SentReview {
    /// Whether `saved` is what this request asked for.
    fn is_stored_in(&self, saved: &SavedReview) -> bool {
        let on_server = ReviewDraft::from_saved(saved);
        let is_rejection = self.decision == ReviewState::Rejected;
        let has_no_label = is_rejection || self.draft.label.trim().is_empty();
        saved.review_state == self.decision
            && ReviewField::ALL.into_iter().all(|field| match field {
                ReviewField::Label if has_no_label => saved.review_label.is_none(),
                // A rejected call is not kept as a positive example.
                ReviewField::TrainingUse if is_rejection && self.draft.training_use == TrainingUse::PositiveExample => {
                    on_server.training_use == TrainingUse::NotIncluded
                }
                _ => !field.differs_between(&self.draft, &on_server),
            })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReviewDraftStatus {
    /// No record yet, so there is no draft. Why is known to whoever loads it.
    NotLoaded,
    /// The draft equals what the server has.
    Loaded,
    /// It holds unsaved changes.
    Dirty,
    Saving,
    /// The server holds a newer review than the one this draft was based on.
    SaveRefused,
    /// The last save failed; the draft is unchanged and can be sent again.
    SaveFailed { reason: String },
    /// Nobody knows whether the last save was stored. Loading the record again tells.
    SaveUnanswered { reason: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnfinishedReview {
    pub detection_id: String,
    /// The model's label.
    pub label: String,
    pub status: ReviewDraftStatus,
}

#[derive(Clone, Debug, PartialEq)]
enum SaveProgress {
    Idle,
    InFlight { sent: SentReview },
    ChangedElsewhere,
    Failed { reason: String },
    Unanswered { reason: String },
}

/// Whose review a refused save found on the server.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OtherReview {
    /// Its answer was lost. The save is still running: send the same draft again.
    OwnEarlierSave,
    /// Merged into the draft, for the person to look at before saving again.
    SomebodyElses,
}

#[derive(Clone, Debug, PartialEq)]
struct DraftEntry {
    saved: SavedReview,
    draft: ReviewDraft,
    save: SaveProgress,
    /// The last save without a success. It may have been stored all the same.
    unanswered: Option<SentReview>,
    /// Edited here while the server's value changed too.
    changed_elsewhere: Vec<ReviewField>,
}

impl DraftEntry {
    /// Takes over a newer record: fields not edited here follow it, edited ones stay.
    fn merge(&mut self, saved: SavedReview) {
        let known_before = ReviewDraft::from_saved(&self.saved);
        let on_server = ReviewDraft::from_saved(&saved);
        for field in ReviewField::ALL {
            if !field.differs_between(&known_before, &on_server) {
                continue;
            }
            if !field.differs_between(&self.draft, &known_before) {
                field.copy(&on_server, &mut self.draft);
            } else if !self.was_sent_from_here(field, &on_server) && !self.changed_elsewhere.contains(&field) {
                self.changed_elsewhere.push(field);
            }
        }
        self.saved = saved;
    }

    fn was_sent_from_here(&self, field: ReviewField, on_server: &ReviewDraft) -> bool {
        let in_flight = match &self.save {
            SaveProgress::InFlight { sent } => Some(sent),
            SaveProgress::Idle
            | SaveProgress::ChangedElsewhere
            | SaveProgress::Failed { .. }
            | SaveProgress::Unanswered { .. } => None,
        };
        in_flight.into_iter().chain(&self.unanswered).any(|sent| !field.differs_between(&sent.draft, on_server))
    }

    /// `saved` is what became of `sent`. Whatever was typed since then stays.
    fn accept(&mut self, sent: &SentReview, saved: SavedReview) {
        let on_server = ReviewDraft::from_saved(&saved);
        for field in ReviewField::ALL {
            // The server stores no label with a rejection. Falling back to the model's label would
            // make a following Confirm send that one instead of what the person typed.
            if field == ReviewField::Label && sent.decision == ReviewState::Rejected {
                continue;
            }
            // Exactly as sent, so that a space typed since is not taken away again.
            let mut as_sent = self.draft.clone();
            field.copy(&sent.draft, &mut as_sent);
            if as_sent == self.draft {
                field.copy(&on_server, &mut self.draft);
            }
        }
        self.saved = saved;
        self.save = SaveProgress::Idle;
        self.unanswered = None;
        self.changed_elsewhere.clear();
    }

    fn unsaved_fields(&self) -> Vec<ReviewField> {
        let on_server = ReviewDraft::from_saved(&self.saved);
        ReviewField::ALL.into_iter().filter(|field| field.differs_between(&self.draft, &on_server)).collect()
    }

    fn is_unchanged(&self) -> bool {
        self.unsaved_fields().is_empty()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReviewDrafts {
    entries: HashMap<String, DraftEntry>,
}

impl ReviewDrafts {
    /// A record arrived. Fields the person has not edited follow the server, edited ones are
    /// kept; see `fields_changed_elsewhere`. A record read before the last save, but arriving
    /// after it, is ignored: it would show the old review.
    pub fn load_succeeded(&mut self, detection_id: &str, saved: SavedReview) {
        match self.entries.get_mut(detection_id) {
            Some(entry) if saved.review_updated_ns < entry.saved.review_updated_ns => {}
            Some(entry) => {
                let is_saving = matches!(entry.save, SaveProgress::InFlight { .. });
                match entry.unanswered.clone().filter(|sent| !is_saving && sent.is_stored_in(&saved)) {
                    Some(sent) => entry.accept(&sent, saved),
                    None => {
                        let is_same_review = saved.review_updated_ns == entry.saved.review_updated_ns;
                        entry.merge(saved);
                        match entry.save {
                            SaveProgress::Failed { .. } | SaveProgress::Unanswered { .. } if !is_same_review => {
                                entry.save = SaveProgress::ChangedElsewhere;
                                // Based on the older review, so the server cannot store it any more.
                                entry.unanswered = None;
                            }
                            SaveProgress::Unanswered { .. } => {
                                entry.save = SaveProgress::Failed { reason: NOT_STORED_REASON.to_string() };
                            }
                            SaveProgress::Idle
                            | SaveProgress::InFlight { .. }
                            | SaveProgress::ChangedElsewhere
                            | SaveProgress::Failed { .. } => {}
                        }
                    }
                }
            }
            None => {
                let entry = DraftEntry {
                    draft: ReviewDraft::from_saved(&saved),
                    saved,
                    save: SaveProgress::Idle,
                    unanswered: None,
                    changed_elsewhere: Vec::new(),
                };
                self.entries.insert(detection_id.to_string(), entry);
            }
        }
    }

    /// The review of a call of which a record is at hand too, say from the live list. The
    /// newer one counts: a review made here is in the store before the next poll, one made
    /// by somebody else is in the list and not in the store.
    pub fn newest_review_state(
        &self,
        detection_id: &str,
        in_record: ReviewState,
        record_updated_ns: Option<i64>,
    ) -> ReviewState {
        match self.saved(detection_id) {
            // `None`, never reviewed, is older than any review.
            Some(saved) if saved.review_updated_ns >= record_updated_ns => saved.review_state,
            _ => in_record,
        }
    }

    /// Edited here, changed on the server since, and still different.
    pub fn fields_changed_elsewhere(&self, detection_id: &str) -> Vec<ReviewField> {
        self.entries.get(detection_id).map_or_else(Vec::new, |entry| {
            entry.unsaved_fields().into_iter().filter(|field| entry.changed_elsewhere.contains(field)).collect()
        })
    }

    /// Where the draft differs from what the server has.
    pub fn unsaved_fields(&self, detection_id: &str) -> Vec<ReviewField> {
        self.entries.get(detection_id).map_or_else(Vec::new, DraftEntry::unsaved_fields)
    }

    pub fn status(&self, detection_id: &str) -> ReviewDraftStatus {
        let Some(entry) = self.entries.get(detection_id) else {
            return ReviewDraftStatus::NotLoaded;
        };
        match &entry.save {
            SaveProgress::InFlight { .. } => ReviewDraftStatus::Saving,
            SaveProgress::ChangedElsewhere => ReviewDraftStatus::SaveRefused,
            SaveProgress::Failed { reason } => ReviewDraftStatus::SaveFailed { reason: reason.clone() },
            SaveProgress::Unanswered { reason } => ReviewDraftStatus::SaveUnanswered { reason: reason.clone() },
            SaveProgress::Idle if entry.is_unchanged() => ReviewDraftStatus::Loaded,
            SaveProgress::Idle => ReviewDraftStatus::Dirty,
        }
    }

    /// The label typed before a rejection is always left over: the server stores none with it.
    pub fn has_changes_a_save_would_keep(&self, detection_id: &str) -> bool {
        let is_rejected = self.saved(detection_id).is_some_and(|saved| saved.review_state == ReviewState::Rejected);
        self.unsaved_fields(detection_id).iter().any(|field| !is_rejected || *field != ReviewField::Label)
    }

    /// Closing the browser page now would lose something a person entered.
    pub fn would_lose_entries(&self) -> bool {
        self.entries.iter().any(|(id, entry)| match self.status(id) {
            // The refused decision itself is no loss: a newer one is stored.
            ReviewDraftStatus::SaveRefused => !entry.is_unchanged(),
            ReviewDraftStatus::Saving
            | ReviewDraftStatus::SaveFailed { .. }
            | ReviewDraftStatus::SaveUnanswered { .. } => true,
            ReviewDraftStatus::Dirty => self.has_changes_a_save_would_keep(id),
            ReviewDraftStatus::NotLoaded | ReviewDraftStatus::Loaded => false,
        })
    }

    /// Every review with something that did not reach the server, or perhaps did not.
    pub fn unfinished(&self) -> Vec<UnfinishedReview> {
        let mut unfinished: Vec<UnfinishedReview> = self
            .entries
            .iter()
            .map(|(id, entry)| UnfinishedReview {
                detection_id: id.clone(),
                label: entry.saved.label.clone().unwrap_or_else(|| "a call without a label".to_string()),
                status: self.status(id),
            })
            .filter(|review| match review.status {
                ReviewDraftStatus::SaveRefused
                | ReviewDraftStatus::SaveFailed { .. }
                | ReviewDraftStatus::SaveUnanswered { .. } => true,
                ReviewDraftStatus::Dirty => self.has_changes_a_save_would_keep(&review.detection_id),
                ReviewDraftStatus::NotLoaded | ReviewDraftStatus::Loaded | ReviewDraftStatus::Saving => false,
            })
            .collect();
        unfinished.sort_by(|one, other| (&one.label, &one.detection_id).cmp(&(&other.label, &other.detection_id)));
        unfinished
    }

    /// The person saw that the decision was refused, and leaves the call. What they typed stays.
    pub fn leave_refused_decision(&mut self, detection_id: &str) {
        let has_entries = self.entries.get(detection_id).is_some_and(|entry| !entry.is_unchanged());
        if self.status(detection_id) == ReviewDraftStatus::SaveRefused && !has_entries {
            self.discard(detection_id);
        }
    }

    /// Back to what the server has.
    pub fn discard(&mut self, detection_id: &str) {
        if let Some(entry) = self.entries.get_mut(detection_id) {
            entry.draft = ReviewDraft::from_saved(&entry.saved);
            entry.save = SaveProgress::Idle;
            entry.unanswered = None;
            entry.changed_elsewhere.clear();
        }
    }

    /// `None` when not loaded, which is not the same as an empty draft.
    pub fn draft(&self, detection_id: &str) -> Option<&ReviewDraft> {
        self.entries.get(detection_id).map(|entry| &entry.draft)
    }

    /// The record as last answered by the server, for the model label and the
    /// stored decision.
    pub fn saved(&self, detection_id: &str) -> Option<&SavedReview> {
        self.entries.get(detection_id).map(|entry| &entry.saved)
    }

    /// Returns false, changing nothing, when the detection is not loaded.
    pub fn edit(&mut self, detection_id: &str, change: impl FnOnce(&mut ReviewDraft)) -> bool {
        match self.entries.get_mut(detection_id) {
            Some(entry) => {
                change(&mut entry.draft);
                true
            }
            None => false,
        }
    }

    pub fn can_submit(&self, detection_id: &str) -> bool {
        self.entries
            .get(detection_id)
            .is_some_and(|entry| !matches!(entry.save, SaveProgress::InFlight { .. }))
    }

    /// The draft to send. `None`, so nothing may be sent, when the detection is
    /// not loaded or a save is already running. `decision` is the state it asks for.
    pub fn begin_save(&mut self, detection_id: &str, decision: ReviewState) -> Option<ReviewDraft> {
        if !self.can_submit(detection_id) {
            return None;
        }
        let entry = self.entries.get_mut(detection_id)?;
        entry.save = SaveProgress::InFlight { sent: SentReview { draft: entry.draft.clone(), decision } };
        Some(entry.draft.clone())
    }

    /// `saved` is the server's answer. What was typed while saving stays.
    pub fn save_succeeded(&mut self, detection_id: &str, saved: SavedReview) {
        let Some(entry) = self.entries.get_mut(detection_id) else {
            return;
        };
        let sent = match &entry.save {
            SaveProgress::InFlight { sent } => sent.clone(),
            SaveProgress::Idle
            | SaveProgress::ChangedElsewhere
            | SaveProgress::Failed { .. }
            | SaveProgress::Unanswered { .. } => {
                SentReview { draft: entry.draft.clone(), decision: saved.review_state }
            }
        };
        entry.accept(&sent, saved);
    }

    pub fn save_failed(&mut self, detection_id: &str, reason: impl Into<String>) {
        self.end_without_success(detection_id, SaveProgress::Failed { reason: reason.into() });
    }

    /// No answer came. The draft can be sent again: the server refuses it if the first was stored.
    pub fn save_unanswered(&mut self, detection_id: &str, reason: impl Into<String>) {
        self.end_without_success(detection_id, SaveProgress::Unanswered { reason: reason.into() });
    }

    fn end_without_success(&mut self, detection_id: &str, outcome: SaveProgress) {
        if let Some(entry) = self.entries.get_mut(detection_id) {
            let progress = std::mem::replace(&mut entry.save, outcome);
            if let SaveProgress::InFlight { sent } = progress {
                entry.unanswered = Some(sent);
            }
        }
    }

    /// The server holds another review, `current`, than the one the draft was based on.
    pub fn save_met_other_review(&mut self, detection_id: &str, current: SavedReview) -> OtherReview {
        let Some(entry) = self.entries.get_mut(detection_id) else {
            return OtherReview::SomebodyElses;
        };
        // Once only: a second refusal is then somebody else's change.
        let earlier_save = entry.unanswered.take();
        if earlier_save.is_some_and(|sent| sent.is_stored_in(&current)) {
            entry.saved = current;
            return OtherReview::OwnEarlierSave;
        }
        entry.merge(current);
        entry.save = SaveProgress::ChangedElsewhere;
        OtherReview::SomebodyElses
    }
}

#[cfg(test)]
#[path = "review_drafts_tests.rs"]
mod tests;
