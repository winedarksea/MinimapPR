//! Sends the stored draft of a detection and records the outcome in the drafts store.

use super::review_request::{review_request_body, ReviewDecision};
use crate::state::review_drafts::SavedReview;
use crate::state::ReviewDrafts;
use leptos::prelude::*;
use leptos::task::spawn_local;

/// Told to whoever shows the form, such as a queue that moves on only after `Saved`.
#[derive(Clone, Debug, PartialEq)]
#[allow(dead_code)] // The fields are first read by the Review page (2A).
pub enum ReviewSaveOutcome {
    Saved { detection_id: String, decision: ReviewDecision },
    Failed { detection_id: String, reason: String },
}

/// Does nothing while the detection is not loaded, its load failed or a save is running.
/// The outcome reaches the store even when the form is gone by then.
pub(super) fn save_review(
    drafts: RwSignal<ReviewDrafts>,
    detection_id: String,
    decision: ReviewDecision,
    was_just_saved: RwSignal<bool>,
    on_outcome: Option<Callback<ReviewSaveOutcome>>,
) {
    let draft_to_send = drafts.try_update(|drafts| {
        let is_sendable = drafts.load_error(&detection_id).is_none()
            && drafts.draft(&detection_id).is_some_and(|draft| decision.is_possible_for(draft));
        is_sendable.then(|| drafts.begin_save(&detection_id)).flatten()
    });
    let Some(draft) = draft_to_send.flatten() else {
        return;
    };
    was_just_saved.set(false);
    let body = review_request_body(decision, &draft);
    spawn_local(async move {
        let answer = crate::api::patch_detection_review(&detection_id, body)
            .await
            .and_then(|answer| saved_review_in_answer(answer, decision));
        let outcome = match answer {
            Ok(saved) => {
                drafts.update(|drafts| record_saved_review(drafts, &detection_id, decision, saved));
                // The form may be gone.
                was_just_saved.try_set(true);
                ReviewSaveOutcome::Saved { detection_id, decision }
            }
            Err(reason) => {
                drafts.update(|drafts| drafts.save_failed(&detection_id, reason.clone()));
                ReviewSaveOutcome::Failed { detection_id, reason }
            }
        };
        if let Some(on_outcome) = on_outcome {
            // The page that asked may be gone.
            on_outcome.try_run(outcome);
        }
    });
}

fn saved_review_in_answer(answer: serde_json::Value, decision: ReviewDecision) -> Result<SavedReview, String> {
    let saved = serde_json::from_value::<SavedReview>(answer)
        .map_err(|error| format!("the server's answer could not be read: {error}"))?;
    if saved.review_state != decision.stored_state() {
        return Err("the server's answer does not contain this decision".to_string());
    }
    Ok(saved)
}

fn record_saved_review(drafts: &mut ReviewDrafts, detection_id: &str, decision: ReviewDecision, saved: SavedReview) {
    let typed = drafts.draft(detection_id).cloned();
    drafts.save_succeeded(detection_id, saved);
    // The server stores no label with a rejection. Falling back to the model's label here would
    // make a following Confirm send that one instead of what the person typed.
    if let (ReviewDecision::Reject, Some(typed)) = (decision, typed) {
        drafts.edit(detection_id, |draft| {
            draft.label = typed.label;
            draft.category = typed.category;
        });
    }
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
        drafts.begin_save("a");
        let answer = json!({"label": "American Robin", "label_category": "wildlife", "review_state": "rejected"});
        let saved = saved_review_in_answer(answer, ReviewDecision::Reject).unwrap();
        record_saved_review(&mut drafts, "a", ReviewDecision::Reject, saved);
        assert_eq!(drafts.draft("a").unwrap().label, "Song Sparrow");
        assert_eq!(drafts.status("a"), ReviewDraftStatus::Dirty);
    }

    #[test]
    fn an_answer_without_the_decision_is_not_a_saved_review() {
        assert!(saved_review_in_answer(json!({}), ReviewDecision::Confirm).is_err());
        assert!(saved_review_in_answer(json!({"review_state": "unreviewed"}), ReviewDecision::Confirm).is_err());
    }
}
