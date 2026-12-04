//! "Find similar" for a detection: acoustically similar past detections by
//! stored YAMNet embedding (`GET /api/v1/detections/{id}/similar`).
//!
//! Embeddings exist only while a detection's snippet is retained, so callers
//! show this beside the audio actions. A 404 means this detection has none
//! (recorded before embeddings were stored, or not a YAMNet render).

use crate::audio::detection_actions::{audio_analysis_href, detection_audio_url};
use crate::state::SimilarDetectionMatch;
use crate::ui::classify_age_from_ns;
use gloo_net::http::Request;
use leptos::prelude::*;
use leptos_router::components::A;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::spawn_local;

const SIMILAR_DETECTION_RESULT_LIMIT: u32 = 10;

#[derive(Clone, Debug, PartialEq)]
enum SimilarDetectionsLoad {
    Idle,
    Loading,
    NoEmbedding,
    Failed(String),
    Loaded(Vec<SimilarDetectionMatch>),
}

fn similar_detections_url(event_id: &str) -> String {
    format!(
        "/api/v1/detections/{}/similar?limit={SIMILAR_DETECTION_RESULT_LIMIT}",
        js_sys::encode_uri_component(event_id)
    )
}

async fn fetch_similar_detections(event_id: &str) -> SimilarDetectionsLoad {
    let response = match Request::get(&similar_detections_url(event_id)).send().await {
        Ok(response) => response,
        Err(error) => return SimilarDetectionsLoad::Failed(error.to_string()),
    };
    if response.status() == 404 {
        return SimilarDetectionsLoad::NoEmbedding;
    }
    if !response.ok() {
        return SimilarDetectionsLoad::Failed(format!("HTTP {}", response.status()));
    }
    match response.json::<Vec<SimilarDetectionMatch>>().await {
        Ok(matches) => SimilarDetectionsLoad::Loaded(matches),
        Err(error) => SimilarDetectionsLoad::Failed(error.to_string()),
    }
}

fn play_audio_url(url: &str) {
    let Some(element) = web_sys::window()
        .and_then(|window| window.document())
        .and_then(|document| document.get_element_by_id("audio-player"))
    else {
        return;
    };
    if let Ok(audio) = element.dyn_into::<web_sys::HtmlAudioElement>() {
        audio.set_src(url);
        let _ = audio.play();
    }
}

fn similar_match_row(similar: SimilarDetectionMatch) -> impl IntoView {
    let detection = similar.detection;
    let label = detection.label.clone().unwrap_or_else(|| "—".to_string());
    let similarity_text = format!("{:.0}%", similar.similarity.clamp(-1.0, 1.0) * 100.0);
    let (age_text, age_class) = classify_age_from_ns(detection.received_ns, 30.0, 300.0);
    let play_url = detection_audio_url(&detection.event_id);
    let analysis_href = audio_analysis_href(&detection.event_id);
    view! {
        <li class="similar-detection-row">
            <button class="play-btn" title="Play matched audio" on:click=move |_| play_audio_url(&play_url)>
                "▶"
            </button>
            <A href=analysis_href>
                <span class="row-label" title="Open this detection">{label}</span>
            </A>
            <span class="conf-pill" title="Embedding cosine similarity">{similarity_text}</span>
            <span class=age_class>{age_text}</span>
        </li>
    }
}

#[component]
pub fn SimilarDetections(event_id: String) -> impl IntoView {
    let load = RwSignal::new(SimilarDetectionsLoad::Idle);
    let on_find = move |_| {
        if load.get_untracked() == SimilarDetectionsLoad::Loading {
            return;
        }
        load.set(SimilarDetectionsLoad::Loading);
        let event_id = event_id.clone();
        spawn_local(async move {
            load.set(fetch_similar_detections(&event_id).await);
        });
    };

    view! {
        <div class="similar-detections">
            <button
                class="btn-sm"
                title="Find acoustically similar past detections"
                on:click=on_find
            >
                "Find similar"
            </button>
            {move || match load.get() {
                SimilarDetectionsLoad::Idle => ().into_any(),
                SimilarDetectionsLoad::Loading => {
                    view! { <span class="age-unknown">"Searching…"</span> }.into_any()
                }
                SimilarDetectionsLoad::NoEmbedding => view! {
                    <span class="age-unknown">"No embedding stored for this detection"</span>
                }.into_any(),
                SimilarDetectionsLoad::Failed(reason) => view! {
                    <span class="age-lost">{format!("Search failed: {reason}")}</span>
                }.into_any(),
                SimilarDetectionsLoad::Loaded(matches) if matches.is_empty() => view! {
                    <span class="age-unknown">"No similar detections with retained audio"</span>
                }.into_any(),
                SimilarDetectionsLoad::Loaded(matches) => view! {
                    <ul class="similar-detection-list">
                        {matches.into_iter().map(similar_match_row).collect_view()}
                    </ul>
                }.into_any(),
            }}
        </div>
    }
}
