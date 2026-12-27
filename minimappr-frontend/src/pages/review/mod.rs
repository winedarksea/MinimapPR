//! `/review`: the queue beside the open call's sound and decision.

mod open_call;
mod queue_list;
mod queue_order;
mod queue_state;
mod queue_text;
mod review_address;

use crate::audio::detection_analysis::{takes_typed_letters, ReviewQueueHost};
use crate::state::AppState;
use leptos::prelude::*;
use leptos_router::hooks::{use_location, use_navigate};
use leptos_router::NavigateOptions;
use open_call::OpenCall;
use queue_list::ReviewQueueList;
use queue_state::ReviewQueue;
use queue_text::{passed_over_text, unfinished_text};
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
        on_next: Callback::new(move |()| {
            keep_focus_through(&|| {
                queue.go_to_next_call();
                true
            });
        }),
        may_decide: queue.may_decide.into(),
        on_record_loaded: Callback::new(move |call_id: String| queue.take_loaded_record(&call_id)),
    };
    let on_review_outcome = Callback::new(move |outcome| {
        keep_focus_through(&|| queue.take_save_outcome(&outcome));
    });
    let discard = move |detection_id: String| {
        drafts.update(|drafts| drafts.discard(&detection_id));
        // The button went with its message.
        if let Some(panel) = panel.get_untracked() {
            let _ = panel.focus();
        }
    };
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
                {move || queue.unfinished_elsewhere().into_iter().map(|review| {
                    let id = StoredValue::new(review.detection_id);
                    view! {
                        <div class="daily-error" role="alert">
                            {unfinished_text(&review.label, &review.status)}
                            " "
                            <button type="button" class="btn-sm" on:click=move |_| queue.open(id.get_value())>
                                "Go back to it"
                            </button>
                            " "
                            <button type="button" class="btn-sm" on:click=move |_| discard(id.get_value())>
                                "Discard"
                            </button>
                        </div>
                    }
                }).collect_view()}
                <p class="review-passed-over" role="status">
                    {move || queue.passed_over.with(|calls| passed_over_text(calls))}
                </p>
                <OpenCall queue queue_host on_review_outcome />
            </section>
        </div>
    }
}
