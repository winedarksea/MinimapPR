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
use std::collections::HashMap;
use leptos_router::components::A;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::spawn_local;

const SIMILAR_DETECTION_RESULT_LIMIT: u32 = 10;

#[derive(Clone, Debug, PartialEq)]
pub enum SimilarDetectionsLoad {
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
    let (age_text, age_class) = classify_age_from_ns(detection.report_time_ns, 30.0, 300.0);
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

/// Search results keyed by event id. Owned by the list pane, outside its
/// per-poll row rebuild, so a refresh does not wipe an open row's results.
#[derive(Clone, Copy)]
pub struct SimilarDetectionsByEventId(RwSignal<HashMap<String, SimilarDetectionsLoad>>);

impl SimilarDetectionsByEventId {
    pub fn new() -> Self {
        Self(RwSignal::new(HashMap::new()))
    }

    /// Drop results for detections no longer listed (bounds the map).
    pub fn retain_event_ids<'a>(&self, listed_event_ids: impl IntoIterator<Item = &'a str>) {
        let listed: std::collections::HashSet<&str> = listed_event_ids.into_iter().collect();
        let stale = self
            .0
            .with_untracked(|loads| loads.keys().any(|event_id| !listed.contains(event_id.as_str())));
        if stale {
            self.0.update_untracked(|loads| loads.retain(|event_id, _| listed.contains(event_id.as_str())));
        }
    }

    fn get(&self, event_id: &str) -> SimilarDetectionsLoad {
        self.0
            .with(|loads| loads.get(event_id).cloned())
            .unwrap_or(SimilarDetectionsLoad::Idle)
    }

    fn set(&self, event_id: &str, load: SimilarDetectionsLoad) {
        self.0.update(|loads| {
            loads.insert(event_id.to_string(), load);
        });
    }
}

#[component]
pub fn SimilarDetections(event_id: String, results: SimilarDetectionsByEventId) -> impl IntoView {
    let render_event_id = event_id.clone();
    let on_find = move |_| {
        if results.0.with_untracked(|loads| loads.get(&event_id) == Some(&SimilarDetectionsLoad::Loading)) {
            return;
        }
        results.set(&event_id, SimilarDetectionsLoad::Loading);
        let event_id = event_id.clone();
        spawn_local(async move {
            let load = fetch_similar_detections(&event_id).await;
            results.set(&event_id, load);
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
            {move || match results.get(&render_event_id) {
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
