//! Play and Review for exactly the call a bird is linked to. The call may have left
//! the live list, or the server; the first is looked up by id, the second is said.

use crate::api::{get_linked_call, LinkedCallAnswer};
use crate::audio::detection_actions::DetectionAudioActions;
use crate::event_text::age_text;
use crate::state::{AppState, Detection};
use leptos::prelude::*;
use leptos::task::spawn_local;
use std::cell::RefCell;

thread_local! {
    /// The last answer from the server. The bird's section is rebuilt each time it
    /// sings; without this its buttons would vanish and be requested again each time.
    static LAST_ANSWER: RefCell<Option<(String, LinkedCallAnswer)>> = const { RefCell::new(None) };
}

#[derive(Clone, Debug, PartialEq)]
enum LinkedCall {
    Loading,
    /// Loaded, with what the buttons and the line above them need.
    Available { has_audio: bool, sound_time_ns: Option<i64>, review_text: &'static str },
    Gone,
    Failed(String),
}

fn available(call: &Detection) -> LinkedCall {
    LinkedCall::Available {
        has_audio: call.has_audio.unwrap_or(false) || call.snippet_path.is_some(),
        sound_time_ns: call.sound_time_ns,
        review_text: call.review_state.as_text(),
    }
}

fn from_answer(answer: &LinkedCallAnswer) -> LinkedCall {
    match answer {
        LinkedCallAnswer::Stored(call) => available(call),
        LinkedCallAnswer::Gone => LinkedCall::Gone,
    }
}

#[component]
pub fn LinkedCallActions(call_id: Option<String>, now_ms: ReadSignal<f64>) -> impl IntoView {
    match call_id {
        Some(call_id) => view! { <LoadedLinkedCall call_id now_ms /> }.into_any(),
        None => view! { <p class="muted">"No reviewable call is available for this bird."</p> }.into_any(),
    }
}

#[component]
fn LoadedLinkedCall(call_id: String, now_ms: ReadSignal<f64>) -> impl IntoView {
    let detections = use_context::<AppState>().expect("AppState").detections;
    let remembered = LAST_ANSWER.with_borrow(|last| {
        last.as_ref().filter(|(id, _)| *id == call_id).map(|(_, answer)| from_answer(answer))
    });
    let looked_up = RwSignal::new(remembered);
    let in_live_list = {
        let call_id = call_id.clone();
        Memo::new(move |_| {
            detections.with(|calls| calls.iter().find(|call| call.event_id == call_id).map(available))
        })
    };

    let requested_id = call_id.clone();
    Effect::new(move |_| {
        if in_live_list.with(Option::is_some) || looked_up.with(Option::is_some) {
            return;
        }
        looked_up.set(Some(LinkedCall::Loading));
        let call_id = requested_id.clone();
        spawn_local(async move {
            let outcome = match get_linked_call(&call_id).await {
                Ok(answer) => {
                    let outcome = from_answer(&answer);
                    LAST_ANSWER.set(Some((call_id, answer)));
                    outcome
                }
                Err(reason) => LinkedCall::Failed(reason),
            };
            // Another item may have been selected meanwhile.
            let _ = looked_up.try_set(Some(outcome));
        });
    });

    let linked_call = Memo::new(move |_| in_live_list.get().or_else(|| looked_up.get()).unwrap_or(LinkedCall::Loading));
    move || match linked_call.get() {
        LinkedCall::Loading => view! { <p class="muted">"Loading the linked call…"</p> }.into_any(),
        LinkedCall::Gone => view! {
            <p class="muted">"The linked call is no longer stored, so there is nothing to play or review."</p>
        }
        .into_any(),
        LinkedCall::Failed(reason) => view! {
            <p role="alert">{format!("The linked call could not be loaded: {reason}")}</p>
            <button class="btn-sm" on:click=move |_| looked_up.set(None)>"Try again"</button>
        }
        .into_any(),
        LinkedCall::Available { has_audio, sound_time_ns, review_text } => view! {
            <p>{move || format!("Heard {} · {review_text}", age_text(sound_time_ns, now_ms.get()))}</p>
            <div class="compact-detail-actions">
                <DetectionAudioActions event_id=call_id.clone() has_audio />
            </div>
        }
        .into_any(),
    }
}
