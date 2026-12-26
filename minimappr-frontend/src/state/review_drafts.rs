//! What a person typed into the review of each detection, until it is saved.
//!
//! One draft per detection id. A detection without a loaded record has no draft
//! at all: nothing can be typed or saved then, so a save can never replace notes
//! that were not loaded yet. All forms of one detection share its draft.

use super::ReviewState;
use serde::Deserialize;
use std::collections::HashMap;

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

/// The separately edited parts of a draft.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewField {
    Label,
    Category,
    Notes,
    TrainingUse,
}

impl ReviewField {
    const ALL: [Self; 4] = [Self::Label, Self::Category, Self::Notes, Self::TrainingUse];

    fn differs_between(self, one: &ReviewDraft, other: &ReviewDraft) -> bool {
        match self {
            Self::Label => one.label != other.label,
            Self::Category => one.category != other.category,
            Self::Notes => one.notes != other.notes,
            Self::TrainingUse => one.training_use != other.training_use,
        }
    }

    fn copy(self, from: &ReviewDraft, to: &mut ReviewDraft) {
        match self {
            Self::Label => to.label.clone_from(&from.label),
            Self::Category => to.category.clone_from(&from.category),
            Self::Notes => to.notes.clone_from(&from.notes),
            Self::TrainingUse => to.training_use = from.training_use,
        }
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
    /// The last save failed; the draft is unchanged and can be sent again.
    SaveFailed { reason: String },
}

#[derive(Clone, Debug, PartialEq)]
enum SaveProgress {
    Idle,
    InFlight { sent: ReviewDraft },
    Failed { reason: String },
}

#[derive(Clone, Debug, PartialEq)]
struct DraftEntry {
    saved: SavedReview,
    draft: ReviewDraft,
    save: SaveProgress,
    /// Edited here while the server's value changed too.
    changed_elsewhere: Vec<ReviewField>,
}

impl DraftEntry {
    /// Fields still equal to `reference` follow the server's new value; the others are the person's.
    fn update_untouched_fields(&mut self, reference: &ReviewDraft, on_server: &ReviewDraft) {
        for field in ReviewField::ALL {
            if !field.differs_between(&self.draft, reference) {
                field.copy(on_server, &mut self.draft);
            }
        }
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
        let on_server = ReviewDraft::from_saved(&saved);
        match self.entries.get_mut(detection_id) {
            Some(entry) if saved.review_updated_ns < entry.saved.review_updated_ns => {}
            Some(entry) => {
                let known_before = ReviewDraft::from_saved(&entry.saved);
                for field in ReviewField::ALL {
                    let is_clash = field.differs_between(&entry.draft, &known_before)
                        && field.differs_between(&known_before, &on_server);
                    if is_clash && !entry.changed_elsewhere.contains(&field) {
                        entry.changed_elsewhere.push(field);
                    }
                }
                entry.update_untouched_fields(&known_before, &on_server);
                entry.saved = saved;
            }
            None => {
                let entry =
                    DraftEntry { saved, draft: on_server, save: SaveProgress::Idle, changed_elsewhere: Vec::new() };
                self.entries.insert(detection_id.to_string(), entry);
            }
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
            SaveProgress::Failed { reason } => ReviewDraftStatus::SaveFailed { reason: reason.clone() },
            SaveProgress::Idle if entry.is_unchanged() => ReviewDraftStatus::Loaded,
            SaveProgress::Idle => ReviewDraftStatus::Dirty,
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
    /// not loaded or a save is already running.
    pub fn begin_save(&mut self, detection_id: &str) -> Option<ReviewDraft> {
        if !self.can_submit(detection_id) {
            return None;
        }
        let entry = self.entries.get_mut(detection_id)?;
        entry.save = SaveProgress::InFlight { sent: entry.draft.clone() };
        Some(entry.draft.clone())
    }

    /// `saved` is the server's answer. What was typed while saving stays.
    pub fn save_succeeded(&mut self, detection_id: &str, saved: SavedReview) {
        let Some(entry) = self.entries.get_mut(detection_id) else {
            return;
        };
        let sent = match std::mem::replace(&mut entry.save, SaveProgress::Idle) {
            SaveProgress::InFlight { sent } => sent,
            SaveProgress::Idle | SaveProgress::Failed { .. } => entry.draft.clone(),
        };
        entry.update_untouched_fields(&sent, &ReviewDraft::from_saved(&saved));
        entry.saved = saved;
        entry.changed_elsewhere.clear();
    }

    pub fn save_failed(&mut self, detection_id: &str, reason: impl Into<String>) {
        if let Some(entry) = self.entries.get_mut(detection_id) {
            entry.save = SaveProgress::Failed { reason: reason.into() };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn saved(label: &str, notes: Option<&str>) -> SavedReview {
        SavedReview {
            label: Some(label.to_string()),
            review_state: ReviewState::Unreviewed,
            review_notes: notes.map(str::to_string),
            ..SavedReview::default()
        }
    }

    #[test]
    fn nothing_can_be_typed_or_sent_before_the_record_is_loaded() {
        let mut drafts = ReviewDrafts::default();
        assert_eq!(drafts.status("a"), ReviewDraftStatus::NotLoaded);
        assert!(!drafts.edit("a", |draft| draft.notes = "lost".to_string()));
        assert_eq!(drafts.begin_save("a"), None);
        assert_eq!(drafts.draft("a"), None);

        assert!(!drafts.can_submit("a"));

        drafts.load_succeeded("a", SavedReview::default());
        assert_eq!(drafts.status("a"), ReviewDraftStatus::Loaded);
        assert_eq!(drafts.draft("a").unwrap().label, "");
    }

    #[test]
    fn two_detections_never_share_a_draft() {
        let mut drafts = ReviewDrafts::default();
        drafts.load_succeeded("a", saved("American Robin", None));
        drafts.load_succeeded("b", saved("American Robin", None));
        drafts.edit("a", |draft| draft.label = "Song Sparrow".to_string());
        assert_eq!(drafts.status("a"), ReviewDraftStatus::Dirty);
        assert_eq!(drafts.status("b"), ReviewDraftStatus::Loaded);
        assert_eq!(drafts.draft("b").unwrap().label, "American Robin");
        assert_eq!(drafts.begin_save("a").unwrap().label, "Song Sparrow");
        assert!(drafts.can_submit("b"));
    }

    #[test]
    fn a_failed_save_keeps_the_draft_and_sends_the_same_one_again() {
        let mut drafts = ReviewDrafts::default();
        drafts.load_succeeded("a", saved("American Robin", None));
        drafts.edit("a", |draft| draft.notes = "irregular chirr".to_string());
        let first = drafts.begin_save("a").unwrap();
        assert_eq!(drafts.status("a"), ReviewDraftStatus::Saving);
        assert_eq!(drafts.begin_save("a"), None);
        drafts.save_failed("a", "HTTP 503");
        assert_eq!(drafts.status("a"), ReviewDraftStatus::SaveFailed { reason: "HTTP 503".to_string() });
        assert_eq!(drafts.begin_save("a"), Some(first));
    }

    #[test]
    fn a_reload_updates_an_untouched_draft_and_keeps_a_changed_one() {
        let mut drafts = ReviewDrafts::default();
        drafts.load_succeeded("a", saved("American Robin", None));
        drafts.load_succeeded("a", saved("American Robin", Some("from another device")));
        assert_eq!(drafts.draft("a").unwrap().notes, "from another device");
        drafts.edit("a", |draft| draft.notes = "mine".to_string());
        drafts.load_succeeded("a", saved("American Robin", Some("later")));
        assert_eq!(drafts.draft("a").unwrap().notes, "mine");
        assert_eq!(drafts.saved("a").unwrap().review_notes.as_deref(), Some("later"));
    }

    #[test]
    fn a_newer_record_updates_what_was_not_edited_and_reports_a_clash() {
        let mut drafts = ReviewDrafts::default();
        drafts.load_succeeded("a", saved("American Robin", None));
        drafts.edit("a", |draft| draft.label = "Song Sparrow".to_string());
        let elsewhere = SavedReview {
            review_label: Some("Veery".to_string()),
            review_updated_ns: Some(5),
            ..saved("American Robin", Some("from the phone"))
        };
        drafts.load_succeeded("a", elsewhere.clone());
        let draft = drafts.draft("a").unwrap();
        assert_eq!((draft.label.as_str(), draft.notes.as_str()), ("Song Sparrow", "from the phone"));
        assert_eq!(drafts.fields_changed_elsewhere("a"), [ReviewField::Label]);
        // The same record again keeps the notice; taking over the other value ends it.
        drafts.load_succeeded("a", elsewhere);
        assert_eq!(drafts.fields_changed_elsewhere("a"), [ReviewField::Label]);
        drafts.edit("a", |draft| draft.label = "Veery".to_string());
        assert!(drafts.fields_changed_elsewhere("a").is_empty());
    }

    #[test]
    fn after_a_failed_save_a_newer_record_still_reaches_untouched_fields() {
        let mut drafts = ReviewDrafts::default();
        drafts.load_succeeded("a", saved("American Robin", None));
        drafts.edit("a", |draft| draft.label = "Song Sparrow".to_string());
        drafts.begin_save("a");
        drafts.save_failed("a", "HTTP 503");
        drafts.load_succeeded("a", saved("American Robin", Some("from the phone")));
        assert_eq!(drafts.begin_save("a").unwrap().notes, "from the phone");
    }

    #[test]
    fn a_save_shows_the_servers_answer_but_not_over_what_was_typed_meanwhile() {
        let mut drafts = ReviewDrafts::default();
        drafts.load_succeeded("a", saved("American Robin", None));
        drafts.edit("a", |draft| draft.notes = " spaced ".to_string());
        drafts.begin_save("a");
        drafts.save_succeeded("a", saved("American Robin", Some("spaced")));
        assert_eq!(drafts.draft("a").unwrap().notes, "spaced");
        assert_eq!(drafts.status("a"), ReviewDraftStatus::Loaded);

        drafts.begin_save("a");
        drafts.edit("a", |draft| draft.notes = "more".to_string());
        drafts.save_succeeded("a", saved("American Robin", Some("spaced")));
        assert_eq!(drafts.draft("a").unwrap().notes, "more");
        assert_eq!(drafts.status("a"), ReviewDraftStatus::Dirty);
    }

    #[test]
    fn a_record_read_before_the_last_save_does_not_undo_it() {
        let mut drafts = ReviewDrafts::default();
        drafts.load_succeeded("a", saved("American Robin", None));
        drafts.edit("a", |draft| draft.notes = "mine".to_string());
        drafts.begin_save("a");
        drafts.save_succeeded(
            "a",
            SavedReview { review_updated_ns: Some(5), ..saved("American Robin", Some("mine")) },
        );
        drafts.load_succeeded("a", saved("American Robin", None));
        assert_eq!(drafts.draft("a").unwrap().notes, "mine");
        assert_eq!(drafts.saved("a").unwrap().review_notes.as_deref(), Some("mine"));
    }

    #[test]
    fn a_training_mark_without_a_stored_clip_stays_chosen() {
        let marked = SavedReview { training_example_kind: Some("negative".to_string()), ..saved("Veery", None) };
        assert_eq!(ReviewDraft::from_saved(&marked).training_use, TrainingUse::NegativeExample);
        assert_eq!(ReviewDraft::from_saved(&saved("Veery", None)).training_use, TrainingUse::NotIncluded);
    }

    #[test]
    fn a_saved_review_decodes_from_the_detection_record_and_fills_the_draft() {
        let record: SavedReview = serde_json::from_value(serde_json::json!({
            "id": "a", "label": "American Robin", "label_category": "wildlife",
            "review_state": "confirmed", "review_label": "Song Sparrow", "review_label_category": "bird",
            "review_notes": null, "promote_to_training": true, "training_example_kind": "negative",
        }))
        .unwrap();
        assert_eq!(record.review_state, ReviewState::Confirmed);
        let draft = ReviewDraft::from_saved(&record);
        assert_eq!((draft.label.as_str(), draft.category.as_str()), ("Song Sparrow", "bird"));
        assert_eq!(draft.training_use, TrainingUse::NegativeExample);
    }
}
