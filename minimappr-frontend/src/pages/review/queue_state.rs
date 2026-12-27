//! The review queue of an open Review page: its loaded pages, the open call and the way on.
//!
//! The list changes only when the person asks for it, and the open call only by a decision
//! that was saved, by Skip or by a click. Arriving calls change neither.

use super::queue_order::{call_progress, next_step, CallProgress, NextStep};
use crate::api::{
    get_detection_record, get_review_queue_page, ReviewQueueCall, ReviewQueuePage, ReviewQueueScope, ReviewQueueToggles,
};
use crate::audio::detection_analysis::{ReviewDecision, ReviewSaveOutcome};
use crate::state::review_drafts::{ReviewDraftStatus, SavedReview, UnfinishedReview};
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
    /// The open call is done, and the next one is still being loaded.
    is_waiting_to_move_on: RwSignal<bool>,
    /// Counts the lists asked for; an answer to an older one is dropped.
    list_number: RwSignal<u32>,
    opening_number: RwSignal<u32>,
    /// Opened by the queue itself, and its latest record has not arrived yet.
    unread_next_id: RwSignal<Option<String>>,
    /// Already decided when the queue came to them, since the person's last action.
    pub passed_over: RwSignal<Vec<(String, ReviewState)>>,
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
            is_waiting_to_move_on: RwSignal::new(false),
            list_number: RwSignal::new(0),
            opening_number: RwSignal::new(0),
            unread_next_id: RwSignal::new(None),
            passed_over: RwSignal::new(Vec::new()),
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
        self.passed_over.set(Vec::new());
        self.fetch(None);
        self.read_unfinished_again();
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

    /// As a person asked. Such a call is shown also when it has a decision.
    pub fn open(self, call_id: String) {
        self.passed_over.set(Vec::new());
        self.unread_next_id.set(None);
        self.show(Some(call_id));
    }

    fn show(self, call_id: Option<String>) {
        self.is_waiting_to_move_on.set(false);
        if self.open_call_id.with_untracked(|open| *open == call_id) {
            return;
        }
        self.may_decide.set(false);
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
                self.unread_next_id.set(Some(next_id.clone()));
                self.show(Some(next_id));
            }
            NextStep::LoadMore => {
                self.is_waiting_to_move_on.set(true);
                self.load_further_page();
            }
            NextStep::Finished => self.show(None),
        }
    }

    pub fn skip_open_call(self) {
        let Some(id) = self.open_call_id.get_untracked() else { return };
        self.skipped_ids.update(|skipped| {
            skipped.insert(id);
        });
        self.go_to_next_call();
    }

    /// Leaves the open call as a person asked.
    pub fn go_to_next_call(self) {
        self.passed_over.set(Vec::new());
        self.move_on();
    }

    /// The latest record of `call_id` is in the drafts store. The list may be older: a call that
    /// somebody decided since is passed over, so that no decision is replaced unseen.
    pub fn take_loaded_record(self, call_id: &str) {
        if self.unread_next_id.with_untracked(|unread| unread.as_deref() != Some(call_id)) {
            return;
        }
        self.unread_next_id.set(None);
        let Some(call) = untrack(|| self.known_call(call_id)) else { return };
        let CallProgress::Decided(decision) = untrack(|| self.progress(&call)) else { return };
        if self.drafts.with_untracked(|drafts| drafts.has_changes_a_save_would_keep(call_id)) {
            return;
        }
        self.passed_over.update(|passed_over| passed_over.push((call.label, decision)));
        self.move_on();
    }

    pub fn open_skipped_calls_again(self) {
        self.skipped_ids.update(HashSet::clear);
        self.go_to_next_call();
    }

    /// Moves on after a saved decision on the open call, unless something was typed since it was
    /// sent. True when it did.
    pub fn take_save_outcome(self, outcome: &ReviewSaveOutcome) -> bool {
        // A failure stays with its draft; the form and `unfinished_elsewhere` tell it.
        let ReviewSaveOutcome::Saved { detection_id, decision } = outcome else { return false };
        if *decision == ReviewDecision::LeaveUnreviewed {
            self.skipped_ids.update(|skipped| {
                skipped.insert(detection_id.clone());
            });
        }
        let is_open = self.open_call_id.with_untracked(|open| open.as_ref() == Some(detection_id));
        if !is_open || self.drafts.with_untracked(|drafts| drafts.has_changes_a_save_would_keep(detection_id)) {
            return false;
        }
        self.go_to_next_call();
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

    /// Reviews other than the open one that are not saved. Changes not sent yet are told by the
    /// row of their call, when it has one.
    pub fn unfinished_elsewhere(self) -> Vec<UnfinishedReview> {
        let open_id = self.open_call_id.get();
        let is_list_loaded = self.first_page.get() == QueueLoad::Loaded;
        let mut unfinished = self.drafts.with(ReviewDrafts::unfinished);
        self.calls.with(|calls| {
            unfinished.retain(|review| {
                let has_row = || calls.iter().any(|call| call.id == review.detection_id);
                Some(&review.detection_id) != open_id.as_ref()
                    && (review.status != ReviewDraftStatus::Dirty || (is_list_loaded && !has_row()))
            });
        });
        unfinished
    }

    /// Asks once what became of saves that failed: one may have been stored after all.
    fn read_unfinished_again(self) {
        let open_id = self.open_call_id.get_untracked();
        for review in self.drafts.with_untracked(ReviewDrafts::unfinished) {
            // The open call's form reads its own record; changes not sent yet are not on the server.
            if Some(&review.detection_id) == open_id.as_ref() || review.status == ReviewDraftStatus::Dirty {
                continue;
            }
            spawn_local(async move {
                let answer = get_detection_record(&review.detection_id).await.and_then(|record| {
                    serde_json::from_value::<SavedReview>(record).map_err(|error| format!("parse: {error}"))
                });
                match answer {
                    Ok(saved) => self.drafts.update(|drafts| drafts.load_succeeded(&review.detection_id, saved)),
                    // Its message stays, with the way back to it.
                    Err(reason) => log::warn!("{}: {reason}", review.detection_id),
                }
            });
        }
    }
}
