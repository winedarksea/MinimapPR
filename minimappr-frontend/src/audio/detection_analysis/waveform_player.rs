//! Audio part of the analysis view: title bar with transport, waveform and
//! spectrogram canvases, and the native player.

use crate::audio::bindings as aud;
use leptos::prelude::*;
use leptos::task::spawn_local;
use leptos_router::components::A;
use wasm_bindgen::JsCast;

/// Header bar: detection title, info/error spans, play/pause, download, expand.
#[component]
pub(super) fn AudioAnalysisHeader(
    analysis_title: String,
    analysis_id: String,
    info: RwSignal<Option<String>>,
    error: RwSignal<Option<String>>,
    is_playing: RwSignal<bool>,
    player_id: String,
    download_url: String,
    expand_href: String,
    show_expand_link: bool,
) -> impl IntoView {
    let player_id_play = player_id.clone();
    view! {
        <div class="audio-header">
            <h2 style="margin:0">{analysis_title} " " <code>{analysis_id.clone()}</code></h2>
            <span class="muted">{move || info.get().unwrap_or_default()}</span>
            <span class="daily-error">{move || error.get().unwrap_or_default()}</span>
            <button
                class="play-btn"
                title="Play / Pause audio"
                on:click=move |_| {
                    if let Some(el) = web_sys::window()
                        .and_then(|w| w.document())
                        .and_then(|d| d.get_element_by_id(&player_id_play))
                    {
                        if let Ok(audio) = el.dyn_into::<web_sys::HtmlAudioElement>() {
                            if audio.paused() {
                                let _ = audio.play();
                                is_playing.set(true);
                            } else {
                                audio.pause().unwrap_or(());
                                is_playing.set(false);
                            }
                        }
                    }
                }
            >
                {move || if is_playing.get() { "⏸" } else { "▶" }}
            </button>
            <a class="btn-sm" href=download_url download=format!("{}.wav", analysis_id)>
                "Download WAV"
            </a>
            {if show_expand_link {
                view! {
                    <A href=expand_href>
                        <span class="btn-sm">"Expand"</span>
                    </A>
                }.into_any()
            } else {
                ().into_any()
            }}
        </div>
    }
}

/// Canvas area: waveform, spectrogram, and the native audio player element.
#[component]
pub(super) fn AudioCanvasPanel(
    waveform_id: String,
    spectrogram_id: String,
    player_id: String,
    audio_url: String,
    is_playing: RwSignal<bool>,
) -> impl IntoView {
    view! {
        <div class="audio-canvases">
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
                controls=true
                src=audio_url
                style="width:100%;margin-top:8px"
                on:ended=move |_| is_playing.set(false)
                on:pause=move |_| is_playing.set(false)
                on:play=move |_| is_playing.set(true)
            />
        </div>
    }
}

/// Render waveform and spectrogram from a single decode pass once metadata
/// is loaded.  The JS-side renderWaveformAndSpectrogram also stamps a URL
/// token on each canvas element before the async fetch, providing an
/// additional layer of stale detection at the DOM level.
pub(super) fn render_waveform_and_spectrogram_once_metadata_loaded(
    waveform_id: String,
    spectrogram_id: String,
    audio_url: String,
    render_gen: RwSignal<u32>,
    metadata_loaded: RwSignal<bool>,
    info: RwSignal<Option<String>>,
    error: RwSignal<Option<String>>,
) {
    Effect::new(move |_| {
        if !metadata_loaded.get() {
            return;
        }
        let gen = render_gen.get_untracked();
        let waveform_id = waveform_id.clone();
        let spectrogram_id = spectrogram_id.clone();
        let audio_url = audio_url.clone();
        spawn_local(async move {
            match aud::render_waveform_and_spectrogram(
                &waveform_id,
                &spectrogram_id,
                &audio_url,
                512,
            )
            .await
            {
                Ok(v) => {
                    // Discard if a newer render cycle has taken over or the view is gone.
                    if render_gen.try_get_untracked() != Some(gen) {
                        return;
                    }
                    let dur = js_sys::Reflect::get(
                        &v,
                        &wasm_bindgen::JsValue::from_str("duration_s"),
                    )
                    .ok()
                    .and_then(|x| x.as_f64());
                    let sr = js_sys::Reflect::get(
                        &v,
                        &wasm_bindgen::JsValue::from_str("sample_rate"),
                    )
                    .ok()
                    .and_then(|x| x.as_f64());
                    if let (Some(dur), Some(sr)) = (dur, sr) {
                        info.set(Some(format!("{dur:.2}s · {} Hz", sr as u32)));
                    }
                }
                Err(e) => {
                    if render_gen.try_get_untracked() == Some(gen) {
                        error.set(Some(format!("render: {e:?}")));
                    }
                }
            }
        });
    });
}
