//! Play, download and open the latest audio of a track.

use super::detection_actions::open_audio_download;
use super::shared_player::PlayClipButton;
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
    let name = {
        let (tracks, track_id) = (state.tracks, track_id.clone());
        Signal::derive(move || {
            let label = tracks.with(|tracks| {
                tracks.iter().find(|track| track.track_id == track_id).and_then(|track| track.label.clone())
            });
            format!("latest sound of the track {}", label.as_deref().unwrap_or(&track_id))
        })
    };
    let open_clip = move |_| {
        state.audio_drawer_detection_id.set(None);
        state.audio_drawer_track_id.set(Some(track_id.clone()));
        state.audio_drawer_open.set(true);
    };
    view! {
        <PlayClipButton url=play_url name title="Play" />
        <button class="btn-sm" title="Download" on:click=move |_| open_audio_download(&download_url)>
            "Download"
        </button>
        <button class="btn-sm" title="Open the latest sound of this track" on:click=open_clip>"Open clip"</button>
    }
}
