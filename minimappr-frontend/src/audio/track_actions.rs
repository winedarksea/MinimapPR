//! Play, download and analyze the latest audio of a track.

use super::detection_actions::{open_audio_download, play_audio_url};
use crate::state::AppState;
use crate::url_encoding::encode_uri_component_pure;
use leptos::prelude::*;

fn track_audio_url(track_id: &str) -> String {
    format!("/api/v1/tracks/{}/audio", encode_uri_component_pure(track_id))
}

#[component]
pub fn TrackAudioActions(track_id: String) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let play_url = track_audio_url(&track_id);
    let download_url = format!("{play_url}?download=true");
    let analyze = move |_| {
        state.audio_drawer_detection_id.set(None);
        state.audio_drawer_track_id.set(Some(track_id.clone()));
        state.audio_drawer_open.set(true);
    };
    view! {
        <button class="play-btn" title="Play" on:click=move |_| play_audio_url(&play_url)>"▶"</button>
        <button class="btn-sm" title="Download" on:click=move |_| open_audio_download(&download_url)>
            "↓ Download"
        </button>
        <button class="btn-sm" title="Analyze latest track audio" on:click=analyze>"Analyze"</button>
    }
}
