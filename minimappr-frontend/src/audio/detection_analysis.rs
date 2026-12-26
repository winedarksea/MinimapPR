//! Detection audio analysis view, shared by the `/audio/d/:id` page
//! (`pages::audio`), the drawer (`audio::drawer`) and transcript analysis.
//! It owns the signals of one shown detection and wires the parts together.

mod detection_record;
mod label_suggestions;
mod metadata_panel;
pub mod review_form;
mod review_request;
mod review_save;
mod review_state_badge;
mod waveform_player;

use crate::audio::detection_actions::{
    audio_analysis_href, detection_audio_download_url, detection_audio_url,
};
use crate::state::AppState;
use detection_record::{load_detection_record_on_mount, Detection, DetectionLoadSignals};
use leptos::prelude::*;
use metadata_panel::DetectionMetaPanel;
use review_form::DetectionReviewForm;
pub use review_save::ReviewSaveOutcome;
use waveform_player::{
    render_waveform_and_spectrogram_once_metadata_loaded, AudioAnalysisHeader, AudioCanvasPanel,
};

#[component]
pub fn DetectionAudioAnalysisView(
    detection_id: String,
    #[prop(default = false)] show_expand_link: bool,
    #[prop(default = "audio-page".to_string())] container_class: String,
    #[prop(default = "audio".to_string())] instance_prefix: String,
    #[prop(optional)] audio_url_override: Option<String>,
    #[prop(optional)] download_url_override: Option<String>,
    #[prop(default = true)] load_detection_metadata: bool,
    #[prop(default = "Detection".to_string())] analysis_title: String,
    /// Told when a review made here was saved or failed to save.
    #[prop(optional)] on_review_outcome: Option<Callback<ReviewSaveOutcome>>,
) -> impl IntoView {
    let detection: RwSignal<Option<Detection>> = RwSignal::new(None);
    let error: RwSignal<Option<String>> = RwSignal::new(None);
    let info: RwSignal<Option<String>> = RwSignal::new(None);
    let metadata_loaded: RwSignal<bool> = RwSignal::new(false);

    // Monotonically-increasing generation counter used as a stale-render guard.
    // Incremented at the start of each async cycle.  Async tasks capture the
    // generation value at launch and discard their results if a newer cycle has
    // started by the time they resume.  This prevents a delayed response from a
    // superseded detection (or a reused canvas ID from a previous drawer
    // instance) from overwriting the current view.
    let render_gen: RwSignal<u32> = RwSignal::new(0);

    let waveform_id = format!("{instance_prefix}-waveform");
    let spectrogram_id = format!("{instance_prefix}-spectrogram");
    let player_id = format!("{instance_prefix}-player");
    let audio_url = audio_url_override.unwrap_or_else(|| detection_audio_url(&detection_id));
    let download_url =
        download_url_override.unwrap_or_else(|| detection_audio_download_url(&detection_id));
    let drafts = use_context::<AppState>().expect("AppState").review_drafts;
    let reload_request: RwSignal<u32> = RwSignal::new(0);
    let request_reload = Callback::new(move |()| reload_request.update(|count| *count = count.wrapping_add(1)));
    let is_playing: RwSignal<bool> = RwSignal::new(false);
    let expand_href = audio_analysis_href(&detection_id);

    load_detection_record_on_mount(
        load_detection_metadata.then(|| detection_id.clone()),
        drafts,
        reload_request,
        render_gen,
        DetectionLoadSignals { detection, metadata_loaded, error, info },
    );
    render_waveform_and_spectrogram_once_metadata_loaded(
        waveform_id.clone(),
        spectrogram_id.clone(),
        audio_url.clone(),
        render_gen,
        metadata_loaded,
        info,
        error,
    );

    view! {
        <div class=container_class>
            <div class="audio-layout">
                <AudioAnalysisHeader
                    analysis_title=analysis_title.clone()
                    analysis_id=detection_id.clone()
                    info=info
                    error=error
                    is_playing=is_playing
                    player_id=player_id.clone()
                    download_url=download_url
                    expand_href=expand_href
                    show_expand_link=show_expand_link
                />
                <AudioCanvasPanel
                    waveform_id=waveform_id
                    spectrogram_id=spectrogram_id
                    player_id=player_id
                    audio_url=audio_url
                    is_playing=is_playing
                />
                {if load_detection_metadata {
                    view! {
                        <DetectionMetaPanel detection_id=detection_id.clone() detection=detection />
                        <DetectionReviewForm
                            detection_id=detection_id.clone()
                            element_id_prefix=instance_prefix
                            on_reload_requested=request_reload
                            on_outcome=on_review_outcome
                        />
                    }.into_any()
                } else {
                    ().into_any()
                }}
            </div>
        </div>
    }
}
