//! What the review form says about a draft: is it saved, and did somebody else change it.

use crate::state::review_drafts::{ReviewDraft, ReviewDraftStatus, ReviewField, TrainingUse};
use crate::state::ReviewState;

/// Enough to recognise a note; the rest can be read after reloading.
const QUOTED_VALUE_MAX_CHARACTERS: usize = 120;

pub(super) fn draft_status_text(
    status: &ReviewDraftStatus,
    stored_decision: ReviewState,
    unsaved_fields: &[ReviewField],
    draft_label: &str,
) -> Option<String> {
    match status {
        ReviewDraftStatus::Saving => Some("Saving…".to_string()),
        // The server keeps no label with a rejection, so a typed one is always left over.
        ReviewDraftStatus::Dirty
            if stored_decision == ReviewState::Rejected
                && unsaved_fields.iter().all(|field| *field == ReviewField::Label) =>
        {
            Some(format!(
                "The label “{}” is not part of the rejection. It stays here in case you confirm instead.",
                draft_label.trim()
            ))
        }
        ReviewDraftStatus::Dirty => Some("Unsaved changes.".to_string()),
        // As before the save, so that this line, and with it the end of the page, keeps its height.
        ReviewDraftStatus::SaveRefused | ReviewDraftStatus::SaveFailed { .. } if !unsaved_fields.is_empty() => {
            Some("Unsaved changes.".to_string())
        }
        ReviewDraftStatus::NotLoaded
        | ReviewDraftStatus::Loaded
        | ReviewDraftStatus::SaveRefused
        | ReviewDraftStatus::SaveFailed { .. }
        | ReviewDraftStatus::SaveUnanswered { .. } => None,
    }
}

/// What became of a save that did not end well; `None` for every other state.
pub(super) fn save_outcome_text(status: &ReviewDraftStatus, has_entries: bool) -> Option<String> {
    match status {
        ReviewDraftStatus::SaveRefused => Some(refused_save_text(has_entries)),
        ReviewDraftStatus::SaveFailed { reason } => {
            Some(format!("Not saved: {reason}. What you entered is kept; try again."))
        }
        ReviewDraftStatus::SaveUnanswered { reason } => Some(format!(
            "Not known if saved: {reason}. What you entered is kept. Check what the server has, or send it again; it \
             is not stored twice."
        )),
        _ => None,
    }
}

pub(super) fn has_decision_text(decision: ReviewState) -> String {
    format!("This call has a decision: {}.", decision.as_text().to_lowercase())
}

fn refused_save_text(has_entries: bool) -> String {
    let mut text = "Not saved: the review was changed elsewhere since it was opened here.".to_string();
    if has_entries {
        text.push_str(" What you entered is kept; the rest shows the newer review.");
    }
    text
}

/// One sentence per field that was edited here and also changed on the server.
pub(super) fn changed_elsewhere_text(fields: &[ReviewField], on_server: &ReviewDraft) -> Option<String> {
    let label_with_category = format!("{} ({})", on_server.label, on_server.category);
    let sentences: Vec<String> = fields
        .iter()
        .map(|field| {
            let (name, value) = match field {
                ReviewField::Label => ("Label", label_with_category.as_str()),
                ReviewField::Notes => ("Notes", on_server.notes.as_str()),
                ReviewField::TrainingUse => (
                    "Training dataset",
                    match on_server.training_use {
                        TrainingUse::NotIncluded => "Do not include",
                        TrainingUse::PositiveExample => "Positive example",
                        TrainingUse::NegativeExample => "Negative / background example",
                    },
                ),
            };
            if value.trim().is_empty() {
                format!("{name} was also cleared elsewhere.")
            } else {
                format!("{name} was also changed elsewhere, to “{}”.", shortened(value))
            }
        })
        .collect();
    (!sentences.is_empty()).then(|| format!("{} Saving replaces that with what you entered.", sentences.join(" ")))
}

fn shortened(value: &str) -> String {
    match value.char_indices().nth(QUOTED_VALUE_MAX_CHARACTERS) {
        Some((end, _)) => format!("{}…", &value[..end]),
        None => value.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_label_left_after_a_rejection_is_not_called_unsaved() {
        let text = |state, fields: &[ReviewField]| {
            draft_status_text(&ReviewDraftStatus::Dirty, state, fields, "Veery").unwrap()
        };
        assert!(text(ReviewState::Rejected, &[ReviewField::Label]).contains("“Veery” is not part of the rejection"));
        assert_eq!(text(ReviewState::Rejected, &[ReviewField::Label, ReviewField::Notes]), "Unsaved changes.");
        assert_eq!(text(ReviewState::Confirmed, &[ReviewField::Label]), "Unsaved changes.");
    }

    #[test]
    fn a_clash_names_the_other_value() {
        let on_server = ReviewDraft {
            label: "Veery".to_string(),
            category: "bird".to_string(),
            notes: "é".repeat(500),
            training_use: TrainingUse::NotIncluded,
        };
        assert_eq!(changed_elsewhere_text(&[], &on_server), None);
        let text = changed_elsewhere_text(&[ReviewField::Label, ReviewField::Notes], &on_server).unwrap();
        assert!(text.starts_with("Label was also changed elsewhere, to “Veery (bird)”. Notes was also changed"));
        assert!(text.chars().count() < 300);
    }
}
