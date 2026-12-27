//! Play and Review for exactly the call a bird is linked to. The call may have left
//! the live list, or the server; the first is looked up by id, the second is said.
//! It is looked up each time the bird is selected: it may have been deleted since.

use crate::api::{get_linked_call, LinkedCallAnswer};
use crate::audio::detection_actions::DetectionAudioActions;
use crate::event_text::age_text;
use crate::inspector::page_links::ReviewLink;
use crate::state::{AppState, Detection, ReviewState};
use leptos::prelude::*;
use leptos::task::spawn_local;

/// How often a call outside the live list is looked up again while its bird stays
/// selected: only so does a review by somebody else, or its deletion, show.
const LOOKUP_REFRESH_MS: f64 = 30_000.0;

/// What the buttons and the line above them need.
#[derive(Clone, Debug, PartialEq)]
struct KnownCall {
    has_audio: bool,
    sound_time_ns: Option<i64>,
    review_state: ReviewState,
    review_updated_ns: Option<i64>,
}

impl KnownCall {
    fn new(call: &Detection) -> Self {
        Self {
            has_audio: call.has_audio.unwrap_or(false) || call.snippet_path.is_some(),
            sound_time_ns: call.sound_time_ns,
            review_state: call.review_state,
            review_updated_ns: call.review_updated_ns,
        }
    }
}

/// The request to the server, needed only while the live list does not have the call.
#[derive(Clone, Debug, PartialEq)]
enum Lookup {
    NotStarted,
    Loading,
    Found(KnownCall),
    Gone,
    Failed(String),
}

/// The newest that is known of the call. While it is looked up, and when that fails,
/// this is what was known before, so that its buttons keep their place and the focus.
fn newest_known(in_live_list: Option<KnownCall>, lookup: &Lookup, known_before: Option<KnownCall>) -> Option<KnownCall> {
    in_live_list.or_else(|| match lookup {
        Lookup::Found(call) => Some(call.clone()),
        Lookup::Gone => None,
        Lookup::NotStarted | Lookup::Loading | Lookup::Failed(_) => known_before,
    })
}

#[component]
pub fn LinkedCallActions(call_id: Option<String>, now_ms: ReadSignal<f64>) -> impl IntoView {
    match call_id {
        Some(call_id) => view! { <LoadedLinkedCall call_id now_ms /> }.into_any(),
        None => view! { <p class="muted">"No reviewable call is available for this source."</p> }.into_any(),
    }
}

#[component]
fn LoadedLinkedCall(call_id: String, now_ms: ReadSignal<f64>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let (detections, review_drafts) = (state.detections, state.review_drafts);
    let in_live_list = {
        let call_id = call_id.clone();
        Memo::new(move |_| {
            detections.with(|calls| calls.iter().find(|call| call.event_id == call_id).map(KnownCall::new))
        })
    };
    let is_in_live_list = Memo::new(move |_| in_live_list.with(Option::is_some));
    let lookup = RwSignal::new(Lookup::NotStarted);
    let last_lookup_ms = StoredValue::new(0.0);

    let requested_id = call_id.clone();
    Effect::new(move |_| {
        if is_in_live_list.get() {
            // An old answer must not come back when the call leaves the list again.
            if lookup.with_untracked(|lookup| *lookup != Lookup::NotStarted) {
                lookup.set(Lookup::NotStarted);
            }
            return;
        }
        if lookup.with(|lookup| *lookup != Lookup::NotStarted) {
            return;
        }
        lookup.set(Lookup::Loading);
        last_lookup_ms.set_value(now_ms.get_untracked());
        let call_id = requested_id.clone();
        spawn_local(async move {
            let answer = get_linked_call(&call_id).await;
            // The review store is keyed by call, so it takes the answer whatever is selected now.
            if let Ok(LinkedCallAnswer::Stored { saved_review, .. }) = &answer {
                review_drafts.update(|drafts| drafts.load_succeeded(&call_id, (**saved_review).clone()));
            }
            // `None`: another item was selected meanwhile.
            if lookup.try_with_untracked(|lookup| *lookup == Lookup::Loading) != Some(true) {
                return;
            }
            lookup.set(match answer {
                Ok(LinkedCallAnswer::Stored { call, .. }) => Lookup::Found(KnownCall::new(&call)),
                Ok(LinkedCallAnswer::Gone) => Lookup::Gone,
                Err(reason) => Lookup::Failed(reason),
            });
        });
    });

    Effect::new(move |_| {
        let is_old = now_ms.get() - last_lookup_ms.get_value() >= LOOKUP_REFRESH_MS;
        // After a failure there is a button to try again; it must not vanish under the finger.
        if is_old && lookup.with_untracked(|lookup| matches!(lookup, Lookup::Found(_))) {
            lookup.set(Lookup::NotStarted);
        }
    });

    let known_call = Memo::new(move |known_before: Option<&Option<KnownCall>>| {
        lookup.with(|lookup| newest_known(in_live_list.get(), lookup, known_before.cloned().flatten()))
    });
    let has_audio = Memo::new(move |_| known_call.with(|call| call.as_ref().map(|call| call.has_audio)));
    let summary_text = {
        let call_id = call_id.clone();
        move || {
            known_call.with(|call| {
                call.as_ref().map(|call| {
                    let review_state = review_drafts.with(|drafts| {
                        drafts.newest_review_state(&call_id, call.review_state, call.review_updated_ns)
                    });
                    format!("Heard {} · {}", age_text(call.sound_time_ns, now_ms.get()), review_state.as_text())
                })
            })
        }
    };
    let actions = move || {
        has_audio.get().map(|has_audio| view! {
            <p>{summary_text.clone()}</p>
            <div class="compact-detail-actions">
                <DetectionAudioActions event_id=call_id.clone() has_audio />
                <ReviewLink call_id=call_id.clone() />
            </div>
        })
    };
    let notice = move || match lookup.get() {
        Lookup::NotStarted | Lookup::Loading if has_audio.get().is_none() => {
            view! { <p class="muted">"Loading the linked call…"</p> }.into_any()
        }
        Lookup::Gone => view! {
            <p class="muted">"The linked call is no longer stored, so there is nothing to play or review."</p>
        }
        .into_any(),
        Lookup::Failed(reason) => view! {
            <p role="alert">{format!("The linked call could not be loaded: {reason}")}</p>
            <button class="btn-sm" on:click=move |_| lookup.set(Lookup::NotStarted)>"Try again"</button>
        }
        .into_any(),
        Lookup::NotStarted | Lookup::Loading | Lookup::Found(_) => ().into_any(),
    };
    view! { {actions} {notice} }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(sound_time_ns: i64) -> Option<KnownCall> {
        Some(KnownCall {
            has_audio: true,
            sound_time_ns: Some(sound_time_ns),
            review_state: ReviewState::default(),
            review_updated_ns: None,
        })
    }

    #[test]
    fn a_call_that_left_the_live_list_stays_known_until_the_server_says_it_is_gone() {
        for undecided in [Lookup::NotStarted, Lookup::Loading, Lookup::Failed("HTTP 503".into())] {
            assert_eq!(newest_known(None, &undecided, known(1)), known(1));
            assert_eq!(newest_known(None, &undecided, None), None);
        }
        assert_eq!(newest_known(None, &Lookup::Gone, known(1)), None);
        assert_eq!(newest_known(None, &Lookup::Found(known(2).unwrap()), known(1)), known(2));
        assert_eq!(newest_known(known(3), &Lookup::Gone, None), known(3));
    }
}
