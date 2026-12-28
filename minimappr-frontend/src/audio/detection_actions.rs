use crate::analysis_filters::{AnalysisFilterValues, RollingWindow};
use crate::audio::clip_name::clip_name_of_call;
use crate::audio::shared_player::PlayClipButton;
use crate::state::AppState;
use leptos::prelude::*;
use crate::url_encoding::encode_uri_component_pure;
use leptos_router::components::A;
use leptos_router::hooks::use_location;

pub fn detection_audio_url(event_id: &str) -> String {
    format!(
        "/api/v1/detections/{}/audio",
        js_sys::encode_uri_component(event_id)
    )
}

pub fn detection_audio_download_url(event_id: &str) -> String {
    format!(
        "/api/v1/detections/{}/audio?download=true",
        js_sys::encode_uri_component(event_id)
    )
}

pub fn audio_analysis_href(event_id: &str) -> String {
    format!("/audio/d/{}", js_sys::encode_uri_component(event_id))
}

/// The zone the address asks for, on the Analysis pages and on what is opened from them.
pub fn time_zone_of_address() -> Memo<Option<String>> {
    let query = use_location().search;
    // Its period is not read, so any default will do.
    Memo::new(move |_| query.with(|query| AnalysisFilterValues::from_query_string(query, RollingWindow::OneDay).time_zone))
}

/// The page of a call, with its times in the zone of the page that leads there.
pub fn audio_analysis_href_in_zone(event_id: &str, time_zone: Option<&str>) -> String {
    let page = audio_analysis_href(event_id);
    match time_zone {
        Some(time_zone) => format!("{page}?tz={}", encode_uri_component_pure(time_zone)),
        None => page,
    }
}

pub fn open_audio_download(url: &str) {
    if let Some(window) = web_sys::window() {
        let _ = window.open_with_url(url);
    }
}

pub fn download_detection(event_id: &str) {
    open_audio_download(&detection_audio_download_url(event_id));
}

/// Without audio there is nothing to play, but the call can still be reviewed.
#[component]
pub fn DetectionAudioActions(
    event_id: String,
    #[prop(default = true)] has_audio: bool,
    /// What the player calls the clip when the call is not in the live list.
    #[prop(optional_no_strip)]
    name_elsewhere: Option<String>,
    /// Not in an open row of a list: the selected item beside it has the link, and the row little room.
    #[prop(default = true)] has_full_page_link: bool,
) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let drawer_open = state.audio_drawer_open;
    let drawer_detection_id = state.audio_drawer_detection_id;
    let drawer_track_id = state.audio_drawer_track_id;

    let play_url = detection_audio_url(&event_id);
    let name = clip_name_of_call(&state, &event_id, name_elsewhere);
    let download_eid = event_id.clone();
    let time_zone = time_zone_of_address();
    let analysis_id = event_id.clone();
    let analysis_href = move || audio_analysis_href_in_zone(&analysis_id, time_zone.get().as_deref());
    let inspect_eid = event_id.clone();

    let sound_buttons = has_audio.then(|| view! {
        <PlayClipButton url=play_url name title="Play detection audio" />
        <button class="btn-sm" on:click=move |_| download_detection(&download_eid)>
            "Download"
        </button>
    });

    view! {
        {sound_buttons}
        <button class="btn-sm" on:click=move |_| {
            drawer_detection_id.set(Some(inspect_eid.clone()));
            drawer_track_id.set(None);
            drawer_open.set(true);
        }>
            // The review is in there too, for a call without a clip as well.
            {if has_audio { "Open clip" } else { "Open call" }}
        </button>
        {has_full_page_link.then(|| view! {
            <A href=analysis_href attr:class="btn-sm" attr:title="Open this call on a page of its own">
                "Full page"
            </A>
        })}
        {(!has_audio).then(|| view! { <span class="age-unknown">"Clip unavailable"</span> })}
    }
}
