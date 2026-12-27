//! The stored decision of a detection, as a small badge.

use crate::state::{AppState, ReviewState};
use leptos::prelude::*;

/// Empty until the record is loaded.
#[component]
pub(super) fn ReviewStateBadge(detection_id: String) -> impl IntoView {
    let drafts = use_context::<AppState>().expect("AppState").review_drafts;
    let stored_state =
        Memo::new(move |_| drafts.with(|drafts| drafts.saved(&detection_id).map(|saved| saved.review_state)));
    move || {
        stored_state.get().map(|state| {
            let tone = match state {
                ReviewState::Confirmed => "tone-badge ok",
                ReviewState::Rejected => "tone-badge danger",
                ReviewState::Unreviewed | ReviewState::Unknown => "tone-badge neutral",
            };
            view! { <span class=tone>{state.as_text()}</span> }
        })
    }
}
