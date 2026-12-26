//! A selected alert: what fired, and the way to the call or track behind it.

use super::parts::{or_not_recorded, words_of, ActionRow, NameAndFacts, TechnicalDetails};
use super::place::{place_of_call, place_of_track, PlaceBlock};
use crate::event_text::age_text;
use crate::panels::live_clock::ticking_now_ms;
use crate::ptz_messages::describe_camera_alert;
use crate::state::{Alert, AppState, CopItemKind};
use crate::ui::{alert_status_badge_class, severity_badge_class};
use leptos::prelude::*;

/// Alerts of the live map page itself carry no destination.
const DEFAULT_ALERT_DESTINATION: &str = "cop";

fn alert_destination(alert: &Alert) -> &str {
    alert.destination.as_deref().unwrap_or(DEFAULT_ALERT_DESTINATION)
}

fn technical_rows(alert: &Alert) -> Vec<(&'static str, String)> {
    vec![
        ("Alert ID", alert.alert_id.clone()),
        ("Detection ID", or_not_recorded(alert.detection_id.clone())),
        ("Track ID", or_not_recorded(alert.track_id.clone())),
        ("Destination", alert_destination(alert).to_string()),
    ]
}

#[component]
pub fn SelectedAlert(alert: Memo<Alert>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let (detections, tracks) = (state.detections, state.tracks);
    let now_ms = ticking_now_ms();
    let linked = Memo::new(move |_| alert.with(|alert| (alert.detection_id.clone(), alert.track_id.clone())));

    let status = move || alert.with(|alert| alert.status.clone()).unwrap_or_default();
    let severity = move || alert.with(|alert| alert.severity.clone()).unwrap_or_default();
    let message = move || alert.with(|alert| alert.message.clone());
    let camera_outcome =
        move || alert.with(|alert| describe_camera_alert(alert_destination(alert), &alert.payload));
    // The alert's own payload does not say what its position rests on; its call does.
    let place = Memo::new(move |_| {
        let (detection_id, track_id) = linked.get();
        let call_place = detection_id.and_then(|id| {
            detections.with(|calls| calls.iter().find(|call| call.event_id == id).map(|call| place_of_call(call, now_ms.get())))
        });
        call_place.or_else(|| {
            let id = track_id?;
            tracks.with(|tracks| tracks.iter().find(|track| track.track_id == id).map(place_of_track))
        })
    });

    let link_buttons = move || {
        let (detection_id, track_id) = linked.get();
        let button = |kind: CopItemKind, text: &'static str, id: Option<String>| {
            let state = state.clone();
            id.map(|id| view! {
                <button type="button" class="btn-sm" on:click=move |_| state.select_cop_item(kind, id.clone())>{text}</button>
            })
        };
        let has_no_link = detection_id.is_none() && track_id.is_none();
        view! {
            {button(CopItemKind::Detection, "Show its call", detection_id)}
            {button(CopItemKind::Track, "Show its track", track_id)}
            {has_no_link.then(|| view! { <span class="muted">"No call or track is linked to this alert"</span> })}
        }
    };

    view! {
        <NameAndFacts name=Signal::derive(move || {
            alert.with(|alert| alert.rule_name.clone()).unwrap_or_else(|| "Unnamed rule".to_string())
        })>
            <span>{move || format!("Triggered {}", age_text(alert.with(|alert| alert.triggered_ns), now_ms.get()))}</span>
            <span class=move || alert_status_badge_class(&status())>{move || words_of(&status())}</span>
            <span class=move || severity_badge_class(&severity())>{move || words_of(&severity())}</span>
        </NameAndFacts>
        {move || message().map(|text| view! { <p class="selected-item-message">{text}</p> })}
        {move || camera_outcome().map(|text| view! { <p class="selected-item-message">{text}</p> })}
        {move || place.get().map(|place| view! { <PlaceBlock place /> })}
        <ActionRow>{link_buttons}</ActionRow>
        <TechnicalDetails rows=Signal::derive(move || alert.with(technical_rows)) />
    }
}
