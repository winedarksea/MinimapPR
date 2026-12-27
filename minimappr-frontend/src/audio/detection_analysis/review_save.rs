//! Sends the stored draft of a detection and records the outcome in the drafts store.

use super::review_request::{review_request_body, ReviewDecision};
use crate::api::ReviewNotSaved;
use crate::state::review_drafts::{OtherReview, ReviewDraft, SavedReview};
use crate::state::ReviewDrafts;
use leptos::prelude::*;
use leptos::task::spawn_local;

/// Told to whoever shows the form, such as a queue that moves on only after `Saved`.
#[derive(Clone, Debug, PartialEq)]
pub enum ReviewSaveOutcome {
    Saved { detection_id: String, decision: ReviewDecision },
    /// Failed, or without an answer. The drafts store says why.
    NotSaved,
}

/// Does nothing while the detection is not loaded or a save is running.
/// The outcome reaches the store even when the form is gone by then. `on_saved` runs once the
/// store holds the saved review.
pub(super) fn save_review(
    drafts: RwSignal<ReviewDrafts>,
    detection_id: String,
    decision: ReviewDecision,
    on_saved: Callback<()>,
    on_outcome: Option<Callback<ReviewSaveOutcome>>,
) {
    let draft_to_send = drafts.try_update(|drafts| {
        let is_sendable = drafts.draft(&detection_id).is_some_and(|draft| decision.is_possible_for(draft));
        // Read together with the draft: a record loaded a moment later was never shown with it.
        let reviewed_ns = drafts.saved(&detection_id).and_then(|saved| saved.review_updated_ns);
        let draft = is_sendable.then(|| drafts.begin_save(&detection_id, decision.stored_state())).flatten()?;
        Some((draft, reviewed_ns))
    });
    let Some((draft, reviewed_ns)) = draft_to_send.flatten() else {
        return;
    };
    spawn_local(async move {
        let outcome = if send_until_answered(drafts, &detection_id, decision, &draft, reviewed_ns).await {
            // The form may be gone.
            on_saved.try_run(());
            ReviewSaveOutcome::Saved { detection_id, decision }
        } else {
            ReviewSaveOutcome::NotSaved
        };
        if let Some(on_outcome) = on_outcome {
            // The page that asked may be gone.
            on_outcome.try_run(outcome);
        }
    });
}

/// Sends the draft and stores what became of it. Sends a second time only when the first met the
/// person's own earlier save, whose answer had been lost. True when it was saved.
async fn send_until_answered(
    drafts: RwSignal<ReviewDrafts>,
    detection_id: &str,
    decision: ReviewDecision,
    draft: &ReviewDraft,
    mut reviewed_ns: Option<i64>,
) -> bool {
    loop {
        let body = review_request_body(decision, draft, reviewed_ns);
        let reason = match crate::api::patch_detection_review(detection_id, body).await {
            Ok(answer) => match saved_review_in_answer(answer, decision) {
                Ok(saved) => {
                    drafts.update(|drafts| drafts.save_succeeded(detection_id, saved));
                    return true;
                }
                Err(reason) => reason,
            },
            Err(ReviewNotSaved::Failed(reason)) => reason,
            Err(ReviewNotSaved::Unanswered(reason)) => {
                drafts.update(|drafts| drafts.save_unanswered(detection_id, reason));
                return false;
            }
            Err(ReviewNotSaved::ChangedElsewhere(record)) => match decoded_review(record) {
                Ok(current) => {
                    reviewed_ns = current.review_updated_ns;
                    let found = drafts.try_update(|drafts| drafts.save_met_other_review(detection_id, current));
                    if found == Some(OtherReview::OwnEarlierSave) {
                        continue;
                    }
                    return false;
                }
                Err(reason) => reason,
            },
        };
        drafts.update(|drafts| drafts.save_failed(detection_id, reason));
        return false;
    }
}

fn decoded_review(record: serde_json::Value) -> Result<SavedReview, String> {
    serde_json::from_value(record).map_err(|error| format!("the server's answer could not be read: {error}"))
}

fn saved_review_in_answer(answer: serde_json::Value, decision: ReviewDecision) -> Result<SavedReview, String> {
    let saved = decoded_review(answer)?;
    if saved.review_state != decision.stored_state() {
        return Err("the server's answer does not contain this decision".to_string());
    }
    Ok(saved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::review_drafts::ReviewDraftStatus;
    use serde_json::json;

    #[test]
    fn a_rejection_keeps_the_typed_label_as_an_unsaved_change() {
        let mut drafts = ReviewDrafts::default();
        let record = json!({"label": "American Robin", "label_category": "wildlife", "review_state": "unreviewed"});
        drafts.load_succeeded("a", serde_json::from_value(record).unwrap());
        drafts.edit("a", |draft| draft.label = "Song Sparrow".to_string());
        drafts.begin_save("a", ReviewDecision::Reject.stored_state());
        let answer = json!({"label": "American Robin", "label_category": "wildlife", "review_state": "rejected"});
        let saved = saved_review_in_answer(answer, ReviewDecision::Reject).unwrap();
        drafts.save_succeeded("a", saved);
        assert_eq!(drafts.draft("a").unwrap().label, "Song Sparrow");
        assert_eq!(drafts.status("a"), ReviewDraftStatus::Dirty);
    }

    #[test]
    fn an_answer_without_the_decision_is_not_a_saved_review() {
        assert!(saved_review_in_answer(json!({}), ReviewDecision::Confirm).is_err());
        assert!(saved_review_in_answer(json!({"review_state": "unreviewed"}), ReviewDecision::Confirm).is_err());
    }
}
