//! Audio part of the analysis view: title bar with transport, waveform and
//! spectrogram canvases, and the native player.

use super::clip_load::{load_and_draw_clip, ClipAvailability, ClipLoad};
use crate::shown_time::ShownTime;
use leptos::prelude::*;
use leptos::task::spawn_local;
use wasm_bindgen::JsCast;

/// Header bar: title and expand link, with play/pause and download unless there is no clip to play.
#[component]
pub(super) fn AudioAnalysisHeader(
    #[prop(into)] title: Signal<String>,
    /// When the sound was heard; `None` until the record is loaded, or for audio without one.
    #[prop(into)] heard_ns: Signal<Option<i64>>,
    /// `None`: that of this browser.
    time_zone: Memo<Option<String>>,
    analysis_id: String,
    clip_availability: Memo<ClipAvailability>,
    clip_load: RwSignal<ClipLoad>,
    is_playing: RwSignal<bool>,
    player_id: String,
    download_url: String,
    /// `None`: this is already the full page, or there is none.
    expand_href: Option<Signal<String>>,
    /// More ways on, after the buttons for the clip.
    children: Children,
) -> impl IntoView {
    let file_name = format!("{analysis_id}.wav");
    let can_offer_clip = Memo::new(move |_| {
        clip_availability.get() == ClipAvailability::Saved && !matches!(clip_load.get(), ClipLoad::Failed(_))
    });
    let transport = move || {
        can_offer_clip.get().then(|| {
            let player_id = player_id.clone();
            view! {
                <button
                    class="play-btn"
                    title="Play / Pause audio"
                    aria-label=move || if is_playing.get() { "Pause this clip" } else { "Play this clip" }
                    on:click=move |_| toggle_player(&player_id)
                >
                    {move || if is_playing.get() { "⏸" } else { "▶" }}
                </button>
                <a class="btn-sm" href=download_url.clone() download=file_name.clone()>
                    "Download WAV"
                </a>
            }
        })
    };
    view! {
        <div class="audio-header">
            <h2>
                {title}
                {move || heard_ns.get().map(|heard_ns| view! {
                    " "
                    <span class="audio-header-time"><ShownTime time_ns=Some(heard_ns) time_zone=time_zone.get() /></span>
                })}
            </h2>
            {transport}
            {children()}
            {expand_href.map(|href| view! {
                // Takes the place of the drawer's own history entry (`drawer_history.rs`).
                <a class="btn-sm" href=move || href.get() prop:replace=true>"Full page"</a>
            })}
        </div>
    }
}

/// The player's own events set the play state, so a refused start never shows as playing.
fn toggle_player(player_id: &str) {
    let player = web_sys::window()
        .and_then(|window| window.document())
        .and_then(|document| document.get_element_by_id(player_id))
        .and_then(|element| element.dyn_into::<web_sys::HtmlAudioElement>().ok());
    let Some(player) = player else { return };
    if !player.paused() {
        let _ = player.pause();
    } else if let Ok(started) = player.play() {
        spawn_local(async move {
            // The player reports a failure by its `error` event; unread, it is an uncaught error.
            let _ = wasm_bindgen_futures::JsFuture::from(started).await;
        });
    }
}

/// The clip, or why there is none to show.
#[component]
pub(super) fn ClipPanel(
    clip_availability: Memo<ClipAvailability>,
    clip_load: RwSignal<ClipLoad>,
    waveform_id: String,
    spectrogram_id: String,
    player_id: String,
    audio_url: String,
    is_playing: RwSignal<bool>,
) -> impl IntoView {
    view! {
        <section class="audio-canvases" aria-label="Clip">
            {move || match clip_availability.get() {
                ClipAvailability::WaitingForRecord => view! { <p class="muted">"Loading clip…"</p> }.into_any(),
                ClipAvailability::RecordNotLoaded => view! {
                    <p class="muted">"The clip is not shown because the detection could not be loaded."</p>
                }.into_any(),
                ClipAvailability::NoClip => view! { <p class="muted">"No clip available"</p> }.into_any(),
                ClipAvailability::Saved => view! {
                    <SavedClip
                        clip_load=clip_load
                        waveform_id=waveform_id.clone()
                        spectrogram_id=spectrogram_id.clone()
                        player_id=player_id.clone()
                        audio_url=audio_url.clone()
                        is_playing=is_playing
                    />
                }.into_any(),
            }}
        </section>
    }
}

#[component]
fn SavedClip(
    clip_load: RwSignal<ClipLoad>,
    waveform_id: String,
    spectrogram_id: String,
    player_id: String,
    audio_url: String,
    is_playing: RwSignal<bool>,
) -> impl IntoView {
    let player = NodeRef::<leptos::html::Audio>::new();
    let attempt = RwSignal::new(0_u32);
    let retry = move |_| {
        if let Some(player) = player.get_untracked() {
            player.load();
        }
        attempt.update(|attempt| *attempt = attempt.wrapping_add(1));
    };

    let (drawn_waveform_id, drawn_spectrogram_id) = (waveform_id.clone(), spectrogram_id.clone());
    let clip_url = audio_url.clone();
    // An effect runs once the canvases are in the page.
    Effect::new(move |_| {
        let this_attempt = attempt.get();
        clip_load.set(ClipLoad::Loading);
        let (waveform_id, spectrogram_id) = (drawn_waveform_id.clone(), drawn_spectrogram_id.clone());
        let clip_url = clip_url.clone();
        spawn_local(async move {
            let outcome = load_and_draw_clip(&waveform_id, &spectrogram_id, &clip_url).await;
            // Not when a newer attempt took over, or (`None`) the view was closed meanwhile.
            if attempt.try_get_untracked() == Some(this_attempt) {
                clip_load.set(outcome);
            }
        });
    });

    view! {
        {move || match clip_load.get() {
            ClipLoad::Loading => view! { <span class="muted">"Loading clip…"</span> }.into_any(),
            ClipLoad::Drawn { summary } => view! { <span class="muted">{summary}</span> }.into_any(),
            ClipLoad::Failed(failure) => view! {
                <div class="daily-error" role="alert">
                    {format!("{}.", failure.text().trim_end_matches('.'))}
                    " "
                    <button type="button" class="btn-sm" on:click=retry>"Try again"</button>
                </div>
            }.into_any(),
        }}
        <div class="audio-canvas-row">
            <label class="muted">"Waveform"</label>
            <canvas id=waveform_id></canvas>
        </div>
        <div class="audio-canvas-row">
            <label class="muted">"Spectrogram"</label>
            <canvas id=spectrogram_id></canvas>
        </div>
        <audio
            id=player_id
            node_ref=player
            controls=true
            src=audio_url
            style="width:100%;margin-top:8px"
            on:ended=move |_| is_playing.set(false)
            on:pause=move |_| is_playing.set(false)
            on:error=move |_| is_playing.set(false)
            on:playing=move |_| is_playing.set(true)
        />
    }
}
