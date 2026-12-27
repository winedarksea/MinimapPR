//! The browser asks before it closes or reloads while a review is not saved. The drafts belong
//! to the whole app, so this holds on every page and not only where they were typed.

use crate::state::ReviewDrafts;
use leptos::ev;
use leptos::prelude::*;

pub fn ask_before_losing_reviews(drafts: RwSignal<ReviewDrafts>) {
    let listener = window_event_listener(ev::beforeunload, move |event| {
        if drafts.with_untracked(ReviewDrafts::would_lose_entries) {
            event.prevent_default();
        }
    });
    on_cleanup(move || listener.remove());
}
