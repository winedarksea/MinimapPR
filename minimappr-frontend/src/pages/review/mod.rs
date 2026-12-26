//! `/review`: the queue beside the open call's sound and decision.

mod open_call;
mod queue_list;
mod queue_order;
mod queue_state;
mod queue_text;
mod review_address;

use crate::audio::detection_analysis::{takes_typed_letters, ReviewQueueHost};
use crate::state::AppState;
use leptos::ev;
use leptos::prelude::*;
use leptos_router::hooks::{use_location, use_navigate};
use leptos_router::NavigateOptions;
use open_call::OpenCall;
use queue_list::ReviewQueueList;
use queue_state::ReviewQueue;
pub use review_address::review_address;
use review_address::{read_review_query, REVIEW_PATH};
use wasm_bindgen::JsCast;

/// Keeps the open call and the toggles in the address, without a step in the history for each.
fn write_address(queue: ReviewQueue) {
    let location = use_location();
    let navigate = use_navigate();
    Effect::new(move |_| {
        let address = queue.open_call_id.with(|id| review_address(id.as_deref(), queue.toggles.get()));
        let (path, query) = (location.pathname.get_untracked(), location.search.get_untracked());
        let query = query.trim_start_matches('?');
        let shown = if query.is_empty() { path.clone() } else { format!("{path}?{query}") };
        // The page is still there for a moment after its address was left.
        if path == REVIEW_PATH && shown != address {
            navigate(&address, NavigateOptions { replace: true, scroll: false, ..Default::default() });
        }
    });
}

fn ask_before_losing_entries(queue: ReviewQueue) {
    let listener = window_event_listener(ev::beforeunload, move |event| {
        if queue.would_lose_entries() {
            event.prevent_default();
        }
    });
    on_cleanup(move || listener.remove());
}

/// The focus is on something of the old call, which is about to go, or on nothing.
fn focus_goes_with_the_call(panel: &web_sys::Element) -> bool {
    let focused = web_sys::window().and_then(|window| window.document()).and_then(|document| document.active_element());
    focused.is_none_or(|focused| focused.tag_name().eq_ignore_ascii_case("body") || panel.contains(Some(&focused)))
}

#[component]
pub fn ReviewPage() -> impl IntoView {
    let drafts = use_context::<AppState>().expect("AppState").review_drafts;
    let (asked_call_id, toggles) = read_review_query(&use_location().search.get_untracked());
    let queue = ReviewQueue::new(asked_call_id, toggles, drafts);
    write_address(queue);
    ask_before_losing_entries(queue);

    let panel = NodeRef::<leptos::html::Section>::new();
    // `may_move_on` tells whether it did. The keyboard then goes on at the next call instead of
    // at the top of the page; without a move the focus stays where it is.
    let keep_focus_through = move |may_move_on: &dyn Fn() -> bool| {
        let panel = panel.get_untracked().filter(|panel| focus_goes_with_the_call(panel));
        if let (true, Some(panel)) = (may_move_on(), panel) {
            let _ = panel.focus();
        }
    };
    let queue_host = ReviewQueueHost {
        on_skip: Callback::new(move |()| {
            keep_focus_through(&|| {
                queue.skip_open_call();
                true
            });
        }),
        may_decide: queue.may_decide.into(),
    };
    let on_review_outcome = Callback::new(move |outcome| {
        keep_focus_through(&|| queue.take_save_outcome(&outcome));
    });
    let leave_text_field = move |event: web_sys::KeyboardEvent| {
        let is_in_text_field = event
            .target()
            .and_then(|target| target.dyn_into::<web_sys::Element>().ok())
            .is_some_and(|element| takes_typed_letters(&element));
        if let (true, "Escape", Some(panel)) = (is_in_text_field, event.key().as_str(), panel.get_untracked()) {
            let _ = panel.focus();
        }
    };

    view! {
        <div class="app-page review-page">
            <ReviewQueueList queue />
            <section
                class="review-panel"
                aria-label="Call under review"
                tabindex="-1"
                node_ref=panel
                on:keydown=leave_text_field
            >
                {move || queue.calls_not_saved().into_iter().map(|call| view! {
                    <div class="daily-error" role="alert">
                        {format!("The review of {} was not saved. What you entered is kept.", call.label)}
                        " "
                        <button type="button" class="btn-sm" on:click=move |_| queue.open(Some(call.id.clone()))>
                            "Go back to it"
                        </button>
                    </div>
                }).collect_view()}
                <OpenCall queue queue_host on_review_outcome />
            </section>
        </div>
    }
}
