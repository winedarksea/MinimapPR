//! The review queue of an open Review page: its loaded pages, the open call and the way on.
//!
//! The list changes only when the person asks for it, and the open call only by a decision
//! that was saved, by Skip or by a click. Arriving calls change neither.

use super::queue_order::{call_progress, next_step, CallProgress, NextStep};
use crate::api::{get_review_queue_page, ReviewQueueCall, ReviewQueuePage, ReviewQueueScope, ReviewQueueToggles};
use crate::audio::detection_analysis::{ReviewDecision, ReviewSaveOutcome};
use crate::state::review_drafts::{ReviewDraftStatus, ReviewField};
use crate::state::{ReviewDrafts, ReviewState};
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::collections::{HashMap, HashSet};
use std::time::Duration;

/// Longer than a double click, shorter than it takes to look at a call.
const PAUSE_AFTER_OPENING: Duration = Duration::from_millis(400);

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueueLoad {
    Loading,
    Failed { reason: String },
    Loaded,
}

#[derive(Clone, Copy)]
pub struct ReviewQueue {
    pub toggles: RwSignal<ReviewQueueToggles>,
    /// What the server said it applied; `None` before its first answer.
    pub scope: RwSignal<Option<ReviewQueueScope>>,
    pub calls: RwSignal<Vec<ReviewQueueCall>>,
    pub total: RwSignal<usize>,
    pub first_page: RwSignal<QueueLoad>,
    /// `Loaded` also when there is no further page.
    pub further_page: RwSignal<QueueLoad>,
    pub next_cursor: RwSignal<Option<String>>,
    pub open_call_id: RwSignal<Option<String>>,
    /// See `ReviewQueueHost::may_decide`.
    pub may_decide: RwSignal<bool>,
    /// Every call shown on this page, also after it left the list.
    known_calls: RwSignal<HashMap<String, ReviewQueueCall>>,
    skipped_ids: RwSignal<HashSet<String>>,
    /// Calls whose save failed after they were left, until they are opened again.
    failed_after_leaving_ids: RwSignal<HashSet<String>>,
    /// The open call is done, and the next one is still being loaded.
    is_waiting_to_move_on: RwSignal<bool>,
    /// Counts the lists asked for; an answer to an older one is dropped.
    list_number: RwSignal<u32>,
    opening_number: RwSignal<u32>,
    drafts: RwSignal<ReviewDrafts>,
}

impl ReviewQueue {
    pub fn new(open_call_id: Option<String>, toggles: ReviewQueueToggles, drafts: RwSignal<ReviewDrafts>) -> Self {
        let queue = Self {
            toggles: RwSignal::new(toggles),
            scope: RwSignal::new(None),
            calls: RwSignal::new(Vec::new()),
            total: RwSignal::new(0),
            first_page: RwSignal::new(QueueLoad::Loading),
            further_page: RwSignal::new(QueueLoad::Loaded),
            next_cursor: RwSignal::new(None),
            open_call_id: RwSignal::new(open_call_id),
            may_decide: RwSignal::new(true),
            known_calls: RwSignal::new(HashMap::new()),
            skipped_ids: RwSignal::new(HashSet::new()),
            failed_after_leaving_ids: RwSignal::new(HashSet::new()),
            is_waiting_to_move_on: RwSignal::new(false),
            list_number: RwSignal::new(0),
            opening_number: RwSignal::new(0),
            drafts,
        };
        queue.reload();
        queue
    }

    /// Asks for the first page again. The old list stays until the answer, for the same toggles.
    pub fn reload(self) {
        self.list_number.update(|number| *number = number.wrapping_add(1));
        self.first_page.set(QueueLoad::Loading);
        self.further_page.set(QueueLoad::Loaded);
        self.is_waiting_to_move_on.set(false);
        self.fetch(None);
    }

    pub fn change_toggles(self, change: impl FnOnce(&mut ReviewQueueToggles)) {
        self.toggles.update(change);
        // The old calls would stand under a scope they do not answer.
        self.calls.set(Vec::new());
        self.scope.set(None);
        self.next_cursor.set(None);
        self.reload();
    }

    pub fn load_further_page(self) {
        let cursor = self.next_cursor.get_untracked();
        if cursor.is_none() || self.further_page.get_untracked() == QueueLoad::Loading {
            return;
        }
        self.further_page.set(QueueLoad::Loading);
        self.fetch(cursor);
    }

    fn fetch(self, cursor: Option<String>) {
        let (list_number, toggles) = (self.list_number.get_untracked(), self.toggles.get_untracked());
        spawn_local(async move {
            let answer = get_review_queue_page(toggles, cursor.as_deref()).await;
            // `None`: the page was left meanwhile.
            if self.list_number.try_get_untracked() != Some(list_number) {
                return;
            }
            let load = if cursor.is_some() { self.further_page } else { self.first_page };
            match answer {
                Ok(page) => {
                    self.take_page(page, cursor.is_some());
                    load.set(QueueLoad::Loaded);
                    self.open_something_after_loading();
                }
                Err(reason) => load.set(QueueLoad::Failed { reason }),
            }
        });
    }

    fn take_page(self, page: ReviewQueuePage, is_further_page: bool) {
        self.known_calls.update(|known| known.extend(page.calls.iter().map(|call| (call.id.clone(), call.clone()))));
        self.scope.set(Some(page.scope));
        self.total.set(page.total);
        self.next_cursor.set(page.next_cursor);
        if is_further_page {
            self.calls.update(|calls| calls.extend(page.calls));
        } else {
            self.calls.set(page.calls);
        }
    }

    fn open_something_after_loading(self) {
        if self.is_waiting_to_move_on.get_untracked() || self.open_call_id.with_untracked(Option::is_none) {
            self.move_on();
        }
    }

    pub fn open(self, call_id: Option<String>) {
        self.is_waiting_to_move_on.set(false);
        if self.open_call_id.with_untracked(|open| *open == call_id) {
            return;
        }
        self.may_decide.set(false);
        if let Some(id) = &call_id {
            self.failed_after_leaving_ids.update(|failed| {
                failed.remove(id);
            });
        }
        self.open_call_id.set(call_id);
        let opening_number = self.opening_number.get_untracked().wrapping_add(1);
        self.opening_number.set(opening_number);
        set_timeout(
            move || {
                if self.opening_number.try_get_untracked() == Some(opening_number) {
                    self.may_decide.set(true);
                }
            },
            PAUSE_AFTER_OPENING,
        );
    }

    /// Leaves the open call for the next one that waits.
    fn move_on(self) {
        let progress: Vec<CallProgress> =
            self.calls.with_untracked(|calls| calls.iter().map(|call| untrack(|| self.progress(call))).collect());
        let open_id = self.open_call_id.get_untracked();
        let current = self.calls.with_untracked(|calls| calls.iter().position(|call| Some(&call.id) == open_id.as_ref()));
        match next_step(&progress, current, self.next_cursor.with_untracked(Option::is_some)) {
            NextStep::Open(index) => {
                let next_id = self.calls.with_untracked(|calls| calls[index].id.clone());
                self.open(Some(next_id));
            }
            NextStep::LoadMore => {
                self.is_waiting_to_move_on.set(true);
                self.load_further_page();
            }
            NextStep::Finished => self.open(None),
        }
    }

    pub fn skip_open_call(self) {
        let Some(id) = self.open_call_id.get_untracked() else { return };
        self.skipped_ids.update(|skipped| {
            skipped.insert(id);
        });
        self.move_on();
    }

    pub fn open_skipped_calls_again(self) {
        self.skipped_ids.update(HashSet::clear);
        self.move_on();
    }

    /// Moves on after a saved decision on the open call, unless something was typed since it was
    /// sent. True when it did.
    pub fn take_save_outcome(self, outcome: &ReviewSaveOutcome) -> bool {
        let (detection_id, decision) = match outcome {
            ReviewSaveOutcome::Saved { detection_id, decision } => (detection_id, decision),
            ReviewSaveOutcome::Failed { detection_id, .. } => {
                // The form of the open call tells it itself.
                if self.open_call_id.with_untracked(|open| open.as_ref() != Some(detection_id)) {
                    self.failed_after_leaving_ids.update(|failed| {
                        failed.insert(detection_id.clone());
                    });
                }
                return false;
            }
        };
        if *decision == ReviewDecision::LeaveUnreviewed {
            self.skipped_ids.update(|skipped| {
                skipped.insert(detection_id.clone());
            });
        }
        let is_open = self.open_call_id.with_untracked(|open| open.as_ref() == Some(detection_id));
        if !is_open || self.drafts.with_untracked(|drafts| has_changes_a_save_would_keep(drafts, detection_id)) {
            return false;
        }
        self.move_on();
        true
    }

    pub fn progress(self, call: &ReviewQueueCall) -> CallProgress {
        let stored = self
            .drafts
            .with(|drafts| drafts.saved(&call.id).map(|saved| (saved.review_state, saved.review_updated_ns)));
        call_progress(call.review_updated_ns, stored, self.skipped_ids.with(|skipped| skipped.contains(&call.id)))
    }

    pub fn known_call(self, call_id: &str) -> Option<ReviewQueueCall> {
        self.known_calls.with(|known| known.get(call_id).cloned())
    }

    /// A call opened by its address, which the list may not hold.
    pub fn remember_call(self, call: ReviewQueueCall) {
        self.known_calls.update(|known| {
            known.insert(call.id.clone(), call);
        });
    }

    /// Calls other than the open one whose review did not reach the server.
    pub fn calls_not_saved(self) -> Vec<ReviewQueueCall> {
        let open_id = self.open_call_id.get();
        let mut not_saved: Vec<ReviewQueueCall> = self.known_calls.with(|known| {
            self.drafts.with(|drafts| {
                self.failed_after_leaving_ids.with(|failed| {
                    known
                        .values()
                        .filter(|call| Some(&call.id) != open_id.as_ref())
                        // The store alone also knows failures from before this page was opened.
                        .filter(|call| {
                            failed.contains(&call.id)
                                || matches!(drafts.status(&call.id), ReviewDraftStatus::SaveFailed { .. })
                        })
                        .cloned()
                        .collect()
                })
            })
        });
        not_saved.sort_by_key(|call| std::cmp::Reverse(call.timestamp_ns));
        not_saved
    }

    /// Closing the browser page now would lose something a person entered.
    pub fn would_lose_entries(self) -> bool {
        self.known_calls.with_untracked(|known| {
            self.drafts.with_untracked(|drafts| {
                known.keys().any(|id| match drafts.status(id) {
                    ReviewDraftStatus::Saving | ReviewDraftStatus::SaveFailed { .. } => true,
                    ReviewDraftStatus::Dirty => has_changes_a_save_would_keep(drafts, id),
                    ReviewDraftStatus::NotLoaded | ReviewDraftStatus::Loaded => false,
                })
            })
        })
    }
}

/// The label typed before a rejection is always left over: the server stores none with it.
fn has_changes_a_save_would_keep(drafts: &ReviewDrafts, detection_id: &str) -> bool {
    let is_rejected = drafts.saved(detection_id).is_some_and(|saved| saved.review_state == ReviewState::Rejected);
    drafts
        .unsaved_fields(detection_id)
        .iter()
        .any(|field| !is_rejected || matches!(field, ReviewField::Notes | ReviewField::TrainingUse))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::review_drafts::SavedReview;

    #[test]
    fn only_a_label_left_over_from_a_rejection_is_no_loss() {
        let mut drafts = ReviewDrafts::default();
        let saved = |review_state| SavedReview { label: Some("Robin".into()), review_state, ..SavedReview::default() };
        drafts.load_succeeded("a", saved(ReviewState::Rejected));
        drafts.load_succeeded("b", saved(ReviewState::Confirmed));
        assert!(!has_changes_a_save_would_keep(&drafts, "a"));
        for id in ["a", "b"] {
            drafts.edit(id, |draft| draft.label = "Veery".to_string());
        }
        assert!(!has_changes_a_save_would_keep(&drafts, "a"));
        assert!(has_changes_a_save_would_keep(&drafts, "b"));
        drafts.edit("a", |draft| draft.notes = "typed later".to_string());
        assert!(has_changes_a_save_would_keep(&drafts, "a"));
    }
}
