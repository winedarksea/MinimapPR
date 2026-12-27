//! What a review decision sends, and what the server keeps of it, in words.
//!
//! The server copies a clip into the training dataset only for a confirmed review: it
//! answers 400 to `promote_to_training` otherwise. `training_example_kind` without that field
//! is accepted for any review and stored as a mark without a clip.

use crate::state::review_drafts::{ReviewDraft, SavedReview, TrainingUse};
use crate::state::ReviewState;
use serde_json::{json, Value};

/// The server's limit (`DetectionReviewUpdateRequest.review_notes`).
pub(super) const NOTES_MAX_CHARACTERS: usize = 4000;
const CATEGORY_WHEN_LEFT_EMPTY: &str = "unknown";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReviewDecision {
    /// Keep label and notes, decide later.
    LeaveUnreviewed,
    /// The call is what the label says; a changed label makes it a correction.
    Confirm,
    Reject,
}

impl ReviewDecision {
    pub(super) fn stored_state(self) -> ReviewState {
        match self {
            Self::LeaveUnreviewed => ReviewState::Unreviewed,
            Self::Confirm => ReviewState::Confirmed,
            Self::Reject => ReviewState::Rejected,
        }
    }

    /// Confirming an empty label would store the model's label, which the form does not show.
    pub(super) fn is_possible_for(self, draft: &ReviewDraft) -> bool {
        self != Self::Confirm || !draft.label.trim().is_empty()
    }
}

/// `reviewed_ns` names the stored review the draft is based on. The whole form is sent, not only
/// what was edited: the server refuses it when another review is stored by then, so the fields
/// left alone cannot replace somebody else's.
pub(super) fn review_request_body(decision: ReviewDecision, draft: &ReviewDraft, reviewed_ns: Option<i64>) -> Value {
    let text_or_null = |text: &str| match text.trim() {
        "" => Value::Null,
        trimmed => json!(trimmed),
    };
    // The server refuses a label on a rejection.
    let label = if decision == ReviewDecision::Reject { Value::Null } else { text_or_null(&draft.label) };
    let category = match (label.is_null(), draft.category.trim()) {
        (true, _) => Value::Null,
        (false, "") => json!(CATEGORY_WHEN_LEFT_EMPTY),
        (false, category) => json!(category),
    };
    let mut body = json!({
        "review_state": decision.stored_state(),
        "review_label": label,
        "review_label_category": category,
        "review_notes": text_or_null(&draft.notes),
        "expected_review_updated_ns": reviewed_ns,
    });
    let example_kind = match draft.training_use {
        TrainingUse::NotIncluded => None,
        TrainingUse::NegativeExample => Some("negative"),
        // A rejected call is no example of its label.
        TrainingUse::PositiveExample if decision == ReviewDecision::Reject => None,
        TrainingUse::PositiveExample => Some("positive"),
    };
    match example_kind {
        None => body["promote_to_training"] = json!(false),
        Some(kind) => {
            body["training_example_kind"] = json!(kind);
            if decision == ReviewDecision::Confirm {
                body["promote_to_training"] = json!(true);
            }
        }
    }
    body
}

/// Shown under the training choice, before a decision is made.
pub(super) fn training_choice_explanation(chosen: TrainingUse, has_stored_clip: bool) -> Option<String> {
    let mut sentences = match chosen {
        TrainingUse::NotIncluded if has_stored_clip => {
            return Some("The next save removes the stored training clip.".to_string());
        }
        TrainingUse::NotIncluded => return None,
        TrainingUse::NegativeExample => "Only Confirm copies this clip into the training dataset, as a negative \
            example. Reject and Save unconfirmed keep the mark “negative example” but no training clip."
            .to_string(),
        TrainingUse::PositiveExample => "Only Confirm copies this clip into the training dataset, as a positive \
            example. Save unconfirmed keeps the mark but no training clip; Reject keeps neither."
            .to_string(),
    };
    if has_stored_clip {
        sentences.push_str(" They also remove the clip stored earlier.");
    }
    Some(sentences)
}

/// Instead of the explanation, for a call without a clip.
pub(super) fn missing_clip_text(chosen: TrainingUse) -> &'static str {
    match chosen {
        TrainingUse::NotIncluded => "This call has no clip, so it cannot be a training example.",
        TrainingUse::PositiveExample | TrainingUse::NegativeExample => {
            "This call has no clip, so it cannot be a training example. Choose “Do not include” to confirm it."
        }
    }
}

/// The review as the server last answered it.
pub(super) fn stored_review_text(saved: &SavedReview) -> String {
    let label = saved.review_label.as_ref().or(saved.label.as_ref()).map(|label| {
        match saved.review_label_category.as_ref().or(saved.label_category.as_ref()) {
            Some(category) => format!("{label} ({category})"),
            None => label.clone(),
        }
    });
    let decision = match (saved.review_state, label) {
        (ReviewState::Confirmed, Some(label)) => format!("confirmed as {label}"),
        (ReviewState::Confirmed, None) => "confirmed".to_string(),
        (ReviewState::Rejected, _) => "rejected".to_string(),
        (ReviewState::Unreviewed, Some(label)) if saved.review_label.is_some() => {
            format!("no decision, label {label}")
        }
        (ReviewState::Unreviewed, _) => "no decision".to_string(),
        (ReviewState::Unknown, _) => return "The server did not say what review is stored.".to_string(),
    };
    let training = match (saved.promote_to_training, saved.training_example_kind.as_deref()) {
        (true, kind) => {
            format!(". The clip is in the training dataset as a {} example.", kind.unwrap_or("positive"))
        }
        (false, Some(kind)) => format!(", marked as a {kind} example. No training clip is stored."),
        (false, None) => ".".to_string(),
    };
    format!("Stored: {decision}{training}")
}

/// The label a person confirmed, else the model's.
pub(super) fn name_of_reviewed_call(saved: &SavedReview) -> String {
    let confirmed_label = saved.review_label.as_ref().filter(|_| saved.review_state == ReviewState::Confirmed);
    confirmed_label.or(saved.label.as_ref()).cloned().unwrap_or_else(|| "Unnamed sound".to_string())
}

/// What a person decided, to be read beside the model's own label.
pub(super) fn person_decision_text(saved: &SavedReview) -> String {
    let person_label = saved.review_label.as_ref();
    match (saved.review_state, person_label, saved.label.as_ref()) {
        (ReviewState::Confirmed, Some(person), Some(model)) if person != model => format!("Corrected to {person}"),
        (ReviewState::Confirmed, Some(label), _) | (ReviewState::Confirmed, None, Some(label)) => {
            format!("Confirmed as {label}")
        }
        (ReviewState::Confirmed, None, None) => "Confirmed".to_string(),
        (ReviewState::Rejected, _, _) => "Rejected".to_string(),
        (ReviewState::Unreviewed, Some(label), _) => format!("Not decided; label noted: {label}"),
        (ReviewState::Unreviewed, None, _) => "Not reviewed".to_string(),
        (ReviewState::Unknown, _, _) => "The server did not say".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draft(label: &str, training_use: TrainingUse) -> ReviewDraft {
        ReviewDraft {
            label: label.to_string(),
            category: " bird ".to_string(),
            notes: "  ".to_string(),
            training_use,
        }
    }

    #[test]
    fn a_correction_reads_differently_from_a_confirmation() {
        let decision = |state: ReviewState, person: Option<&str>| {
            person_decision_text(&SavedReview {
                label: Some("Robin".to_string()),
                review_state: state,
                review_label: person.map(str::to_string),
                ..SavedReview::default()
            })
        };
        assert_eq!(decision(ReviewState::Confirmed, Some("Song Sparrow")), "Corrected to Song Sparrow");
        assert_eq!(decision(ReviewState::Confirmed, Some("Robin")), "Confirmed as Robin");
        assert_eq!(decision(ReviewState::Confirmed, None), "Confirmed as Robin");
        assert_eq!(decision(ReviewState::Rejected, None), "Rejected");
        assert_eq!(decision(ReviewState::Unreviewed, None), "Not reviewed");
        assert_eq!(decision(ReviewState::Unknown, None), "The server did not say");
    }

    #[test]
    fn a_call_is_named_by_a_confirmed_label_only() {
        let name = |state: ReviewState| {
            name_of_reviewed_call(&SavedReview {
                label: Some("Robin".to_string()),
                review_state: state,
                review_label: Some("Song Sparrow".to_string()),
                ..SavedReview::default()
            })
        };
        assert_eq!(name(ReviewState::Confirmed), "Song Sparrow");
        assert_eq!(name(ReviewState::Unreviewed), "Robin");
        assert_eq!(name_of_reviewed_call(&SavedReview::default()), "Unnamed sound");
    }

    #[test]
    fn confirm_sends_the_trimmed_draft_and_the_training_choice() {
        assert_eq!(
            review_request_body(ReviewDecision::Confirm, &draft(" Song Sparrow ", TrainingUse::NegativeExample), Some(7)),
            json!({
                "expected_review_updated_ns": 7,
                "review_state": "confirmed", "review_label": "Song Sparrow", "review_label_category": "bird",
                "review_notes": null, "promote_to_training": true, "training_example_kind": "negative",
            })
        );
    }

    #[test]
    fn only_confirm_asks_for_a_training_clip() {
        for training_use in [TrainingUse::NotIncluded, TrainingUse::PositiveExample, TrainingUse::NegativeExample] {
            for decision in [ReviewDecision::Reject, ReviewDecision::LeaveUnreviewed] {
                let body = review_request_body(decision, &draft("Veery", training_use), None);
                assert_ne!(body.get("promote_to_training"), Some(&json!(true)));
                // The server refuses a kind next to an explicit false.
                assert_ne!(
                    body.get("promote_to_training").is_some(),
                    body.get("training_example_kind").is_some()
                );
            }
        }
        let rejected_positive = review_request_body(ReviewDecision::Reject, &draft("Veery", TrainingUse::PositiveExample), None);
        assert_eq!(rejected_positive["promote_to_training"], json!(false));
    }

    #[test]
    fn a_label_is_never_sent_with_a_rejection_nor_a_category_without_a_label() {
        let rejected = review_request_body(ReviewDecision::Reject, &draft("Veery", TrainingUse::NotIncluded), None);
        assert_eq!((&rejected["review_label"], &rejected["review_label_category"]), (&Value::Null, &Value::Null));
        let unlabelled = draft(" ", TrainingUse::NotIncluded);
        let kept = review_request_body(ReviewDecision::LeaveUnreviewed, &unlabelled, None);
        assert_eq!(kept["review_label_category"], Value::Null);
        assert!(!ReviewDecision::Confirm.is_possible_for(&unlabelled));
        assert!(ReviewDecision::Reject.is_possible_for(&unlabelled));
    }

    #[test]
    fn the_stored_review_is_told_as_the_server_answered_it() {
        let mut saved = SavedReview {
            label: Some("American Robin".to_string()),
            review_state: ReviewState::Rejected,
            training_example_kind: Some("negative".to_string()),
            ..SavedReview::default()
        };
        assert_eq!(
            stored_review_text(&saved),
            "Stored: rejected, marked as a negative example. No training clip is stored."
        );
        saved.review_state = ReviewState::Confirmed;
        saved.promote_to_training = true;
        assert_eq!(
            stored_review_text(&saved),
            "Stored: confirmed as American Robin. The clip is in the training dataset as a negative example."
        );
        saved = SavedReview { review_state: ReviewState::Unreviewed, ..SavedReview::default() };
        assert_eq!(stored_review_text(&saved), "Stored: no decision.");
        saved.review_state = ReviewState::Unknown;
        assert!(!stored_review_text(&saved).contains("Stored"));
    }

    #[test]
    fn a_stored_clip_that_will_go_is_announced() {
        assert_eq!(training_choice_explanation(TrainingUse::NotIncluded, false), None);
        assert!(training_choice_explanation(TrainingUse::NotIncluded, true).unwrap().contains("removes"));
        assert!(training_choice_explanation(TrainingUse::NegativeExample, true).unwrap().contains("also remove"));
    }
}
