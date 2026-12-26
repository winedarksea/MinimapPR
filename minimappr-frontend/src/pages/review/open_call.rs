//! The call under review, or why none is shown.

use super::queue_order::CallProgress;
use super::queue_state::{QueueLoad, ReviewQueue};
use super::queue_text::{finished_text, has_decision_text, not_listed_text, VOICE_TEXT};
use crate::api::{get_review_queue_call, ReviewQueueCallAnswer};
use crate::audio::detection_analysis::{DetectionAudioAnalysisView, ReviewQueueHost, ReviewSaveOutcome};
use leptos::prelude::*;
use leptos::task::spawn_local;

/// The server's answer about an open call that has no row in the list.
#[derive(Clone, Debug, PartialEq)]
enum Lookup {
    NotNeeded,
    Loading,
    Answered(ReviewQueueCallAnswer),
    Gone,
    Failed { reason: String },
}

#[derive(Clone, Debug, PartialEq)]
enum Shown {
    Call { id: String, label: String },
    Loading,
    LookupFailed { reason: String },
    Voice,
    Gone,
    QueueFailed,
    Finished,
}

/// Looks the open call up while the list does not hold it.
fn look_up_unlisted_call(queue: ReviewQueue, attempt: RwSignal<u32>) -> RwSignal<Lookup> {
    let lookup = RwSignal::new(Lookup::NotNeeded);
    let asked_for = Memo::new(move |_| {
        let id = queue.open_call_id.get()?;
        let is_listed = queue.calls.with(|calls| calls.iter().any(|call| call.id == id));
        (!is_listed && queue.first_page.get() != QueueLoad::Loading).then(|| (id, queue.toggles.get(), attempt.get()))
    });
    Effect::new(move |_| {
        let Some((id, toggles, this_attempt)) = asked_for.get() else {
            lookup.set(Lookup::NotNeeded);
            return;
        };
        lookup.set(Lookup::Loading);
        spawn_local(async move {
            let answer = get_review_queue_call(&id, toggles).await;
            // Another call was opened, or the page left.
            if asked_for.try_get_untracked().flatten() != Some((id, toggles, this_attempt)) {
                return;
            }
            lookup.set(match answer {
                Ok(Some(answer)) => {
                    if let Some(call) = &answer.call {
                        queue.remember_call(call.clone());
                    }
                    Lookup::Answered(answer)
                }
                Ok(None) => Lookup::Gone,
                Err(reason) => Lookup::Failed { reason },
            });
        });
    });
    lookup
}

fn shown_memo(queue: ReviewQueue, lookup: RwSignal<Lookup>) -> Memo<Shown> {
    Memo::new(move |_| {
        let Some(id) = queue.open_call_id.get() else {
            return match queue.first_page.get() {
                QueueLoad::Loading => Shown::Loading,
                QueueLoad::Failed { .. } => Shown::QueueFailed,
                QueueLoad::Loaded => Shown::Finished,
            };
        };
        // Once shown, a call stays, whatever becomes of its row.
        if let Some(call) = queue.known_call(&id) {
            return Shown::Call { id, label: call.label };
        }
        match lookup.get() {
            Lookup::Gone => Shown::Gone,
            Lookup::Failed { reason } => Shown::LookupFailed { reason },
            Lookup::Answered(answer) if answer.call.is_none() => Shown::Voice,
            Lookup::Answered(_) | Lookup::NotNeeded | Lookup::Loading => Shown::Loading,
        }
    })
}

#[component]
pub fn OpenCall(
    queue: ReviewQueue,
    queue_host: ReviewQueueHost,
    on_review_outcome: Callback<ReviewSaveOutcome>,
    on_next_call: Callback<()>,
) -> impl IntoView {
    let attempt = RwSignal::new(0_u32);
    let lookup = look_up_unlisted_call(queue, attempt);
    let shown = shown_memo(queue, lookup);

    let place_notice = move || match lookup.get() {
        _ if !matches!(shown.get(), Shown::Call { .. }) => None,
        Lookup::Answered(answer) => Some(not_listed_text(&answer.not_listed_because, &answer.scope)),
        Lookup::Gone => Some("This call is not in the list: it is no longer stored.".to_string()),
        Lookup::Failed { reason } => {
            Some(format!("This call is not in the list. Why could not be loaded: {reason}."))
        }
        Lookup::NotNeeded | Lookup::Loading => None,
    };

    view! {
        {move || {
            let decision = queue.decision_of_open_call();
            place_notice().or_else(|| decision.map(has_decision_text)).map(|text| view! {
                <div class="review-place-notice" role="note">
                    {text}
                    " "
                    {decision.is_some().then(|| view! {
                        <button type="button" class="btn-sm" on:click=move |_| on_next_call.run(())>
                            "Next call"
                        </button>
                    })}
                </div>
            })
        }}
        {move || match shown.get() {
            Shown::Call { id, label } => view! {
                <DetectionAudioAnalysisView
                    detection_id=id
                    container_class="review-call".to_string()
                    instance_prefix="review".to_string()
                    analysis_title=label
                    on_review_outcome=on_review_outcome
                    queue_host=queue_host
                />
            }.into_any(),
            Shown::Loading => view! { <p class="review-message muted">"Loading…"</p> }.into_any(),
            Shown::QueueFailed => view! {
                <p class="review-message">"No call is shown because the queue could not be loaded."</p>
            }.into_any(),
            Shown::LookupFailed { reason } => view! {
                <div class="review-message" role="alert">
                    {format!("The call could not be loaded: {reason}.")}
                    " "
                    <button type="button" class="btn-sm" on:click=move |_| attempt.update(|attempt| *attempt += 1)>
                        "Try again"
                    </button>
                </div>
            }.into_any(),
            Shown::Voice => view! { <p class="review-message">{VOICE_TEXT}</p> }.into_any(),
            Shown::Gone => view! {
                <p class="review-message">"This call is no longer stored, so there is nothing to review."</p>
            }.into_any(),
            Shown::Finished => view! { <QueueFinished queue /> }.into_any(),
        }}
    }
}

#[component]
fn QueueFinished(queue: ReviewQueue) -> impl IntoView {
    let skipped = Memo::new(move |_| {
        queue.calls.with(|calls| calls.iter().filter(|call| queue.progress(call) == CallProgress::Skipped).count())
    });
    view! {
        <div class="review-message">
            <p role="status">{move || finished_text(queue.total.get(), skipped.get())}</p>
            {move || (skipped.get() > 0).then(|| view! {
                <button type="button" class="btn-sm" on:click=move |_| queue.open_skipped_calls_again()>
                    "Go through the skipped calls"
                </button>
            })}
            <button type="button" class="btn-sm" on:click=move |_| queue.reload()>"Look for new calls"</button>
        </div>
    }
}
