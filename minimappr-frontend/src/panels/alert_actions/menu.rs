//! The "Actions" button of an alert, its list, and under it what runs or became of it.
//!
//! Pressing an action moves a real camera. So the list is only shown, never focused, when
//! it opens; nothing runs from the button that opens it; and a held key or the second click
//! of a double click does nothing.

use super::action_text::{
    answer_text, offer_effect, offer_name, record_name, record_target_name, record_text, saved_photo_ids,
    OutcomeText, OutcomeTone, CAMERA_DESTINATION,
};
use super::work::{use_alert_work, StoppableCamera};
use crate::api::{ActionAnswer, ActionOffer, ActionRecord};
use crate::event_text::age_text;
use crate::state::CopItemKind;
use crate::ui::cop_sidebar_element_id;
use crate::url_encoding::encode_uri_component_pure;
use leptos::ev::{KeyboardEvent, MouseEvent};
use leptos::prelude::*;

/// The newest requests that the list repeats.
const SHOWN_HISTORY_ROWS: usize = 5;
const NANOSECONDS_PER_MILLISECOND: f64 = 1e6;

fn tone_class(tone: OutcomeTone) -> &'static str {
    match tone {
        OutcomeTone::Good => "alert-action-outcome is-good",
        OutcomeTone::Bad => "alert-action-outcome is-bad",
        OutcomeTone::Unknown => "alert-action-outcome is-unknown",
    }
}

fn is_press_key(event: &KeyboardEvent) -> bool {
    matches!(event.key().as_str(), " " | "Enter")
}

/// `alert_id`: empty for an alert that was not stored; nothing can be asked for it.
#[component]
pub fn AlertActionMenu(alert_id: String, now_ms: ReadSignal<f64>) -> impl IntoView {
    let work = use_alert_work();
    let is_stored = !alert_id.is_empty();
    let is_open = work.part(&alert_id, |work| work.is_menu_open);
    let panel_id = format!("{}-actions", cop_sidebar_element_id(CopItemKind::Alert, &alert_id));
    let toggle_button = NodeRef::<leptos::html::Button>::new();
    let toggle = {
        let alert_id = alert_id.clone();
        move |_| work.set_menu_open(&alert_id, !is_open.get_untracked())
    };
    let on_key = {
        let alert_id = alert_id.clone();
        move |event: KeyboardEvent| {
            if event.repeat() && is_press_key(&event) {
                // The browser would press the button again for each repeat.
                event.prevent_default();
            } else if event.key() == "Escape" && is_open.get_untracked() {
                event.stop_propagation();
                if let Some(button) = toggle_button.get_untracked() {
                    let _ = button.focus();
                }
                work.set_menu_open(&alert_id, false);
            }
        }
    };
    let (controlled_id, panel_alert_id) = (panel_id.clone(), alert_id.clone());

    view! {
        <div class="alert-action-menu" on:keydown=on_key on:click=|event| event.stop_propagation()>
            <button
                type="button"
                class="btn-sm"
                node_ref=toggle_button
                disabled=!is_stored
                title=if is_stored { "What can be done with this alert" } else { "This alert was not stored, so nothing can be done with it" }
                aria-expanded=move || is_open.get().to_string()
                aria-controls=move || is_open.get().then(|| controlled_id.clone())
                on:click=toggle
            >
                {move || if is_open.get() { "Actions ▴" } else { "Actions ▾" }}
            </button>
            // Above the list, or the list would push Stop out of sight.
            <ActionProgress alert_id now_ms />
            {move || is_open.get().then(|| view! {
                <ActionPanel panel_id=panel_id.clone() alert_id=panel_alert_id.clone() now_ms />
            })}
        </div>
    }
}

#[component]
fn ActionPanel(panel_id: String, alert_id: String, now_ms: ReadSignal<f64>) -> impl IntoView {
    let work = use_alert_work();
    let offered = work.part(&alert_id, |work| work.offered.clone());
    let is_loading = work.part(&alert_id, |work| work.is_loading);
    let load_problem = work.part(&alert_id, |work| work.load_problem.clone());
    let offers = Memo::new(move |_| offered.with(|offered| offered.as_ref().map(|offered| offered.actions.clone()).unwrap_or_default()));
    let history = Memo::new(move |_| {
        offered.with(|offered| offered.as_ref().map(|offered| offered.history.clone()).unwrap_or_default())
    });
    let is_empty = move || offered.with(|offered| offered.as_ref().is_some_and(|offered| offered.actions.is_empty()));
    let reload = {
        let alert_id = alert_id.clone();
        move |_| work.load(&alert_id)
    };
    let history_alert_id = alert_id.clone();

    view! {
        <div id=panel_id class="alert-action-panel" role="group" aria-label="Actions for this alert">
            {move || load_problem.get().map(|problem| view! {
                <p class="alert-action-outcome is-bad" role="alert">{format!("The actions could not be loaded: {problem}")}</p>
            })}
            {move || (is_loading.get() && offered.with(Option::is_none)).then(|| view! { <p class="muted">"Loading the actions…"</p> })}
            {move || is_empty().then(|| view! { <p class="muted">"The server offers no actions for this alert."</p> })}
            <ul class="alert-action-list">
                // Keyed, so that a new answer leaves the focus on its button.
                <For
                    each=move || offers.get()
                    key=|offer| (offer.action.clone(), offer.target_id.clone())
                    children=move |offer| view! { <ActionOfferRow alert_id=alert_id.clone() offer offers now_ms /> }
                />
            </ul>
            {move || history.with(|rows| !rows.is_empty()).then(|| view! {
                <div class="alert-action-history">
                    <h4>"Asked before"</h4>
                    <ul>
                        {history.get().into_iter().take(SHOWN_HISTORY_ROWS).map(|record| view! {
                            <HistoryRow alert_id=history_alert_id.clone() record offers now_ms />
                        }).collect_view()}
                    </ul>
                </div>
            })}
            <button type="button" class="btn-sm alert-action-reload" disabled=move || is_loading.get() on:click=reload>
                {move || if load_problem.with(Option::is_some) { "Try again" } else { "Refresh" }}
            </button>
        </div>
    }
}

#[component]
fn ActionOfferRow(
    alert_id: String,
    offer: ActionOffer,
    offers: Memo<Vec<ActionOffer>>,
    now_ms: ReadSignal<f64>,
) -> impl IntoView {
    let work = use_alert_work();
    let is_blocked = work.part(&alert_id, |work| work.running.is_some() || work.is_settling);
    let key = (offer.action.clone(), offer.target_id.clone());
    let offer = Memo::new(move |previous: Option<&ActionOffer>| {
        offers
            .with(|offers| offers.iter().find(|offer| (&offer.action, &offer.target_id) == (&key.0, &key.1)).cloned())
            .or_else(|| previous.cloned())
            .unwrap_or_else(|| offer.clone())
    });
    let explanation = move || {
        offer.with(|offer| {
            if offer.available {
                offer_effect(offer, now_ms.get()).unwrap_or_default()
            } else {
                format!("Not possible: {}", offer.reason.as_deref().unwrap_or("the server gave no reason."))
            }
        })
    };
    let run = move |event: MouseEvent| {
        // 0 for a key, 2 for the second click of a double click.
        if event.detail() <= 1 {
            offer.with_untracked(|offer| work.run(&alert_id, offer));
        }
    };
    view! {
        <li>
            <button
                type="button"
                class="btn-sm"
                disabled=move || offer.with(|offer| !offer.available)
                // Not `disabled` while one runs: that would drop the keyboard focus.
                aria-disabled=move || is_blocked.get().then_some("true")
                on:click=run
            >
                {move || offer.with(offer_name)}
            </button>
            <span class="alert-action-explanation">{explanation}</span>
        </li>
    }
}

#[component]
fn HistoryRow(alert_id: String, record: ActionRecord, offers: Memo<Vec<ActionOffer>>, now_ms: ReadSignal<f64>) -> impl IntoView {
    let work = use_alert_work();
    let runs_here = work.part(&alert_id, |work| work.running.is_some());
    let requested_ns = record.requested_ns;
    let name = offers.with_untracked(|offers| record_name(&record, offers));
    let camera = (record.running && record.destination == CAMERA_DESTINATION)
        .then(|| offers.with_untracked(|offers| record_target_name(&record, offers)).zip(record.target_id.clone()))
        .flatten()
        .map(|(name, id)| StoppableCamera { id, name });
    let text = record_text(&record);
    view! {
        <li>
            <OutcomeLine text name photo_ids=saved_photo_ids(&record).to_vec() age=Signal::derive(move || age_text(requested_ns, now_ms.get())) />
            // One that this page started has its Stop above the list.
            {move || camera.clone().filter(|_| !runs_here.get()).map(|camera| view! { <StopCameraButton alert_id=alert_id.clone() camera /> })}
        </li>
    }
}

#[component]
fn OutcomeLine(text: OutcomeText, name: String, photo_ids: Vec<String>, age: Signal<String>) -> impl IntoView {
    let separator = if text.explanation.is_empty() { "" } else { ". " };
    view! {
        <p class=tone_class(text.tone)>
            <strong>{text.verdict}</strong>
            {format!(": {name}{separator}{} ", text.explanation)}
            {photo_ids.into_iter().map(|id| view! {
                // `external`: not a page of this app.
                <a href=format!("/api/v1/node-artifacts/{}", encode_uri_component_pure(&id)) target="_blank" rel="external noopener">"Open photo"</a>
                " "
            }).collect_view()}
            <span class="muted">{move || format!("({})", age.get())}</span>
        </p>
    }
}

/// Shown with the list closed as well: a camera that turns can always be stopped here.
#[component]
fn ActionProgress(alert_id: String, now_ms: ReadSignal<f64>) -> impl IntoView {
    let work = use_alert_work();
    let running = work.part(&alert_id, |work| work.running.clone());
    let outcome = work.part(&alert_id, |work| work.outcome.clone());
    let stop_problem = work.part(&alert_id, |work| work.stop_problem.clone());
    // Without an answer the camera may still be turning.
    let stoppable = work.part(&alert_id, |work| match (&work.running, &work.outcome) {
        (Some(request), _) | (None, Some((request, ActionAnswer::Unknown(_)))) => request.stoppable.clone(),
        _ => None,
    });
    view! {
        <div class="alert-action-progress">
            <div role="status">
                {move || running.get().map(|request| view! {
                    <p class="alert-action-outcome is-running">
                        <strong>"Running"</strong>
                        {format!(": {}{}", request.name, if request.is_camera { ". This can take some seconds." } else { "" })}
                    </p>
                })}
                {move || outcome.get().map(|(request, answer)| {
                    let photo_ids = match &answer {
                        ActionAnswer::Recorded(record) => saved_photo_ids(record).to_vec(),
                        _ => Vec::new(),
                    };
                    let requested_ns = (request.requested_ms * NANOSECONDS_PER_MILLISECOND) as i64;
                    view! {
                        <OutcomeLine
                            text=answer_text(&answer, request.is_camera)
                            name=request.name
                            photo_ids
                            age=Signal::derive(move || age_text(Some(requested_ns), now_ms.get()))
                        />
                    }
                })}
            </div>
            {move || stoppable.get().map(|camera| view! {
                <StopCameraButton alert_id=alert_id.clone() camera />
            })}
            {move || stop_problem.get().map(|problem| view! { <p class="alert-action-outcome is-bad" role="alert">{problem}</p> })}
        </div>
    }
}

#[component]
fn StopCameraButton(alert_id: String, camera: StoppableCamera) -> impl IntoView {
    let work = use_alert_work();
    let name = format!("Stop {}", camera.name);
    let stop = StoredValue::new(move || work.stop_camera(&alert_id, &camera.id));
    let stop_now = move || stop.with_value(|stop| stop());
    view! {
        <button
            type="button"
            class="btn-sm ptz-stop-button"
            title="Stop the camera now"
            // On press, not on release, as in the camera panel. A second Stop does no harm.
            on:pointerdown=move |_| stop_now()
            on:keydown=move |event| {
                if is_press_key(&event) && !event.repeat() {
                    stop_now();
                }
            }
            // Screen readers and voice control send only a click.
            on:click=move |_| stop_now()
        >
            {name}
        </button>
    }
}
