//! The list of waiting calls: scope, toggles, total and one row per call.

use super::queue_order::CallProgress;
use super::queue_state::{QueueLoad, ReviewQueue};
use super::queue_text::{scope_text, total_text};
use crate::api::ReviewQueueCall;
use crate::event_text::{age_text, id_score_text};
use crate::panels::live_clock::ticking_now_ms;
use crate::state::review_drafts::ReviewDraftStatus;
use crate::state::{AppState, ReviewState};
use leptos::prelude::*;

#[component]
pub fn ReviewQueueList(queue: ReviewQueue) -> impl IntoView {
    let progress_counts = Memo::new(move |_| {
        queue.calls.with(|calls| {
            calls.iter().fold((0, 0), |(decided, skipped), call| match queue.progress(call) {
                CallProgress::Decided(_) => (decided + 1, skipped),
                CallProgress::Skipped => (decided, skipped + 1),
                CallProgress::Waiting => (decided, skipped),
            })
        })
    });
    let total = move || {
        // Unknown before the first answer to these toggles; that is not none.
        queue.scope.with(Option::is_some).then(|| {
            let (decided, skipped) = progress_counts.get();
            total_text(queue.total.get(), decided, skipped)
        })
    };

    view! {
        <section class="review-queue" aria-label="Review queue">
            <header class="review-queue-header">
                <h2>"Review queue"</h2>
                <button type="button" class="btn-sm" on:click=move |_| queue.reload()>"Refresh"</button>
            </header>
            <div class="review-queue-toggles">
                <label>
                    <input
                        type="checkbox"
                        prop:checked=move || queue.toggles.get().include_uncertain
                        on:change=move |event| {
                            let is_on = event_target_checked(&event);
                            queue.change_toggles(|toggles| toggles.include_uncertain = is_on);
                        }
                    />
                    "Include uncertain"
                </label>
                <label>
                    <input
                        type="checkbox"
                        prop:checked=move || queue.toggles.get().all_sounds
                        on:change=move |event| {
                            let is_on = event_target_checked(&event);
                            queue.change_toggles(|toggles| toggles.all_sounds = is_on);
                        }
                    />
                    "All sounds"
                </label>
            </div>
            <p class="review-queue-scope">{move || queue.scope.with(|scope| scope.as_ref().map(scope_text))}</p>
            <p class="review-queue-total" role="status">{total}</p>
            {move || match queue.first_page.get() {
                QueueLoad::Loading => view! { <p class="muted">"Loading the queue…"</p> }.into_any(),
                QueueLoad::Loaded => ().into_any(),
                QueueLoad::Failed { reason } => view! {
                    <LoadFailure
                        text=format!("The queue could not be loaded: {reason}.")
                        on_retry=Callback::new(move |()| queue.reload())
                    />
                }.into_any(),
            }}
            <ol class="review-queue-calls">
                <For each=move || queue.calls.get() key=|call| call.id.clone() let:call>
                    <QueueRow queue call />
                </For>
            </ol>
            <FurtherPage queue />
        </section>
    }
}

#[component]
fn LoadFailure(text: String, on_retry: Callback<()>) -> impl IntoView {
    view! {
        <div class="daily-error" role="alert">
            {text}
            " "
            <button type="button" class="btn-sm" on:click=move |_| on_retry.run(())>"Try again"</button>
        </div>
    }
}

#[component]
fn FurtherPage(queue: ReviewQueue) -> impl IntoView {
    move || {
        queue.next_cursor.with(Option::is_some).then(|| match queue.further_page.get() {
            QueueLoad::Loading => view! { <p class="muted" role="status">"Loading more calls…"</p> }.into_any(),
            QueueLoad::Loaded => view! {
                <button type="button" class="btn-sm" on:click=move |_| queue.load_further_page()>
                    {move || format!("Show more ({} of {} shown)", queue.calls.with(Vec::len), queue.total.get())}
                </button>
            }.into_any(),
            QueueLoad::Failed { reason } => view! {
                <LoadFailure
                    text=format!("More calls could not be loaded: {reason}.")
                    on_retry=Callback::new(move |()| queue.load_further_page())
                />
            }.into_any(),
        })
    }
}

/// What became of a call so far, for its row.
fn row_state_text(progress: CallProgress, status: &ReviewDraftStatus, corrected_label: Option<&str>) -> Option<String> {
    match (status, progress) {
        (ReviewDraftStatus::Saving, _) => Some("Saving…".to_string()),
        (ReviewDraftStatus::SaveFailed { .. } | ReviewDraftStatus::SaveRefused, _) => Some("Not saved".to_string()),
        (ReviewDraftStatus::SaveUnanswered { .. }, _) => Some("Not known if saved".to_string()),
        (_, CallProgress::Decided(ReviewState::Confirmed)) => Some(match corrected_label {
            Some(label) => format!("Corrected to {label}"),
            None => "Confirmed".to_string(),
        }),
        (_, CallProgress::Decided(state)) => Some(state.as_text().to_string()),
        (ReviewDraftStatus::Dirty, CallProgress::Skipped) => Some("Skipped, with unsaved changes".to_string()),
        (ReviewDraftStatus::Dirty, CallProgress::Waiting) => Some("Unsaved changes".to_string()),
        (_, CallProgress::Skipped) => Some("Skipped".to_string()),
        (_, CallProgress::Waiting) => None,
    }
}

#[component]
fn QueueRow(queue: ReviewQueue, call: ReviewQueueCall) -> impl IntoView {
    let drafts = use_context::<AppState>().expect("AppState").review_drafts;
    let now_ms = ticking_now_ms();
    let call = StoredValue::new(call);
    let is_open =
        Memo::new(move |_| queue.open_call_id.with(|open| call.with_value(|call| open.as_ref() == Some(&call.id))));
    let progress = Memo::new(move |_| call.with_value(|call| queue.progress(call)));
    let state_text = Memo::new(move |_| {
        call.with_value(|call| {
            drafts.with(|drafts| {
                let corrected_label = drafts
                    .saved(&call.id)
                    .and_then(|saved| saved.review_label.as_deref())
                    .filter(|label| *label != call.label);
                row_state_text(progress.get(), &drafts.status(&call.id), corrected_label)
            })
        })
    });

    let row = NodeRef::<leptos::html::Button>::new();
    Effect::new(move |_| {
        if let (true, Some(row)) = (is_open.get(), row.get()) {
            let nearest = web_sys::ScrollIntoViewOptions::new();
            nearest.set_block(web_sys::ScrollLogicalPosition::Nearest);
            row.scroll_into_view_with_scroll_into_view_options(&nearest);
        }
    });

    let ReviewQueueCall { id, label, label_confidence, timestamp_ns, source_node_id, has_clip, is_alert_linked, .. } =
        call.get_value();
    view! {
        <li data-call-id=id.clone()>
            <button
                type="button"
                node_ref=row
                class="review-queue-row"
                class:is-decided=move || matches!(progress.get(), CallProgress::Decided(_))
                aria-current=move || is_open.get().then_some("true")
                on:click=move |_| queue.open(call.with_value(|call| call.id.clone()))
            >
                <span class="review-queue-row-name">{label}</span>
                <span class="review-queue-row-facts">
                    {move || age_text(Some(timestamp_ns), now_ms.get())}
                    " · "
                    {id_score_text(Some(label_confidence))}
                    {source_node_id.map(|node| format!(" · {node}"))}
                    {is_alert_linked.then_some(" · Alert")}
                    {(!has_clip).then_some(" · No clip")}
                </span>
                {move || state_text.get().map(|text| view! { <span class="review-queue-row-state">{text}</span> })}
            </button>
        </li>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_tells_first_what_did_not_reach_the_server() {
        let confirmed = CallProgress::Decided(ReviewState::Confirmed);
        let failed = ReviewDraftStatus::SaveFailed { reason: "HTTP 503".into() };
        let text = |progress, status: &ReviewDraftStatus, label| row_state_text(progress, status, label);
        assert_eq!(text(confirmed, &failed, None).as_deref(), Some("Not saved"));
        assert_eq!(text(confirmed, &ReviewDraftStatus::Loaded, Some("Veery")).as_deref(), Some("Corrected to Veery"));
        assert_eq!(text(CallProgress::Waiting, &ReviewDraftStatus::Loaded, None), None);
        // A noted label without a decision is no correction.
        assert_eq!(text(CallProgress::Skipped, &ReviewDraftStatus::Loaded, Some("Veery")).as_deref(), Some("Skipped"));
        assert!(text(CallProgress::Skipped, &ReviewDraftStatus::Dirty, None).unwrap().contains("unsaved"));
    }
}
