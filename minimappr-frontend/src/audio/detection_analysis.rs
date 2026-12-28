//! Detection audio analysis view, shared by the `/audio/d/:id` page
//! (`pages::audio`), the drawer (`audio::drawer`) and transcript analysis.
//! It owns the signals of one shown detection and wires the parts together.

mod classifier_scores;
mod clip_load;
mod detection_record;
mod held_buttons;
mod label_suggestions;
mod metadata_panel;
mod page_listener;
mod queue_host;
pub mod review_form;
mod review_request;
mod review_save;
mod review_state_badge;
mod review_status_text;
mod save_outcome_message;
mod show_on_map;
mod waveform_player;

use crate::audio::detection_actions::{
    audio_analysis_href_in_zone, detection_audio_download_url, detection_audio_url, time_zone_of_address,
};
use crate::audio::clip_failure::ClipFailure;
use crate::state::AppState;
use clip_load::{ClipAvailability, ClipLoad};
use detection_record::{load_detection_record_on_mount, DetectionRecordLoad};
use leptos::prelude::*;
use metadata_panel::DetectionMetaPanel;
pub use queue_host::{takes_typed_letters, ReviewQueueHost};
use review_form::{DetectionReviewForm, ReviewRecordLoad};
use review_request::name_of_reviewed_call;
pub use review_request::ReviewDecision;
pub use review_save::ReviewSaveOutcome;
use show_on_map::ShowOnMapLink;
use waveform_player::{AudioAnalysisHeader, ClipPanel};

#[component]
pub fn DetectionAudioAnalysisView(
    detection_id: String,
    #[prop(default = false)] show_expand_link: bool,
    #[prop(default = "audio-page".to_string())] container_class: String,
    #[prop(default = "audio".to_string())] instance_prefix: String,
    #[prop(optional)] audio_url_override: Option<String>,
    #[prop(optional)] download_url_override: Option<String>,
    #[prop(default = true)] load_detection_metadata: bool,
    /// What the audio is called; without it, the label of the call.
    #[prop(optional)] analysis_title: Option<String>,
    /// Told when a review made here was saved or failed to save.
    #[prop(optional)] on_review_outcome: Option<Callback<ReviewSaveOutcome>>,
    /// Set by the page that shows one call after another.
    #[prop(optional)] queue_host: Option<ReviewQueueHost>,
) -> impl IntoView {
    let waveform_id = format!("{instance_prefix}-waveform");
    let spectrogram_id = format!("{instance_prefix}-spectrogram");
    let player_id = format!("{instance_prefix}-player");
    let audio_url = audio_url_override.unwrap_or_else(|| detection_audio_url(&detection_id));
    let download_url =
        download_url_override.unwrap_or_else(|| detection_audio_download_url(&detection_id));
    let time_zone = time_zone_of_address();
    let expanded_id = detection_id.clone();
    let expand_href = show_expand_link.then(|| {
        Signal::derive(move || audio_analysis_href_in_zone(&expanded_id, time_zone.get().as_deref()))
    });

    let drafts = use_context::<AppState>().expect("AppState").review_drafts;
    let reload_request: RwSignal<u32> = RwSignal::new(0);
    let request_reload = Callback::new(move |()| reload_request.update(|count| *count = count.wrapping_add(1)));
    let record_load =
        load_detection_record_on_mount(load_detection_metadata.then(|| detection_id.clone()), drafts, reload_request);

    let review_record_load = Memo::new(move |_| {
        record_load.with(|load| match load {
            DetectionRecordLoad::Loaded(_) => ReviewRecordLoad::Loaded,
            DetectionRecordLoad::Failed { reason } => ReviewRecordLoad::Failed { reason: reason.clone() },
            DetectionRecordLoad::Loading | DetectionRecordLoad::NotApplicable => ReviewRecordLoad::Loading,
        })
    });

    let heard_ns = Memo::new(move |_| record_load.with(DetectionRecordLoad::heard_ns));
    let title = {
        let detection_id = detection_id.clone();
        Memo::new(move |_| {
            analysis_title.clone().unwrap_or_else(|| {
                let saved_label = drafts.with(|drafts| drafts.saved(&detection_id).map(name_of_reviewed_call));
                record_load.with(|load| match load {
                    DetectionRecordLoad::Loading | DetectionRecordLoad::NotApplicable => "Loading…".to_string(),
                    DetectionRecordLoad::Failed { .. } => format!("Call {detection_id}"),
                    DetectionRecordLoad::Loaded(_) => saved_label.unwrap_or_else(|| "Call".to_string()),
                })
            })
        })
    };

    // The clip is asked for only when the record says there is one.
    let clip_availability = Memo::new(move |_| record_load.with(ClipAvailability::of));
    let clip_load = RwSignal::new(ClipLoad::Loading);
    // The record keeps the name of a clip that was cleaned up since.
    let has_no_clip = Memo::new(move |_| {
        clip_availability.get() == ClipAvailability::NoClip
            || clip_load.with(|load| matches!(load, ClipLoad::Failed(ClipFailure::Unavailable { .. })))
    });
    let is_playing: RwSignal<bool> = RwSignal::new(false);

    view! {
        <div class=container_class data-detection-id=detection_id.clone()>
            <div class="audio-layout">
                <AudioAnalysisHeader
                    title=title
                    heard_ns=heard_ns
                    time_zone=time_zone
                    analysis_id=detection_id.clone()
                    clip_availability=clip_availability
                    clip_load=clip_load
                    is_playing=is_playing
                    player_id=player_id.clone()
                    download_url=download_url
                    expand_href=expand_href
                >
                    // The drawer may lie over the live map itself.
                    {(!show_expand_link).then(|| view! { <ShowOnMapLink record_load=record_load /> })}
                </AudioAnalysisHeader>
                <ClipPanel
                    clip_availability=clip_availability
                    clip_load=clip_load
                    waveform_id=waveform_id
                    spectrogram_id=spectrogram_id
                    player_id=player_id
                    audio_url=audio_url
                    is_playing=is_playing
                />
                {load_detection_metadata.then(|| view! {
                    <DetectionMetaPanel detection_id=detection_id.clone() record_load=record_load time_zone=time_zone />
                    <DetectionReviewForm
                        detection_id=detection_id.clone()
                        element_id_prefix=instance_prefix
                        record_load=review_record_load
                        has_no_clip=has_no_clip
                        on_reload_requested=request_reload
                        on_outcome=on_review_outcome
                        queue_host=queue_host
                    />
                })}
            </div>
        </div>
    }
}
