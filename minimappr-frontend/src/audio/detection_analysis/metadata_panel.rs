//! Read-only metadata panel: event, the model's label beside the person's decision, audio
//! quality and classifier scores.

use super::classifier_scores::{ClassifierScore, ClassifierScoreEvidence};
use super::detection_record::{AudioQuality, Detection, DetectionRecordLoad};
use super::review_request::person_decision_text;
use crate::event_text::{id_score_text, percent_text};
use crate::shown_time::ShownTime;
use crate::state::AppState;
use leptos::prelude::*;

const NOT_RECORDED_TEXT: &str = "Not recorded";

#[component]
pub(super) fn DetectionMetaPanel(
    detection_id: String,
    record_load: RwSignal<DetectionRecordLoad>,
    /// `None`: that of this browser.
    time_zone: Memo<Option<String>>,
) -> impl IntoView {
    let drafts = use_context::<AppState>().expect("AppState").review_drafts;
    // From the store, so that a decision made in the form shows here at once.
    let decision = Memo::new(move |_| {
        drafts.with(|drafts| drafts.saved(&detection_id).map(person_decision_text)).unwrap_or_default()
    });
    view! {
        <aside class="audio-meta" aria-label="Detection metadata">
            {move || match record_load.get() {
                DetectionRecordLoad::NotApplicable => ().into_any(),
                DetectionRecordLoad::Loading => view! { <div class="muted">"Loading detection..."</div> }.into_any(),
                DetectionRecordLoad::Failed { reason } => view! {
                    <div class="daily-error">{format!("The detection could not be loaded: {reason}")}</div>
                }.into_any(),
                DetectionRecordLoad::Loaded(detection) => detection_facts(detection, decision, time_zone).into_any(),
            }}
        </aside>
    }
}

fn detection_facts(detection: Detection, decision: Memo<String>, time_zone: Memo<Option<String>>) -> impl IntoView {
    let quality = detection.audio_quality();
    let scores = detection.classifier_scores();
    let or_not_recorded = |value: Option<String>| value.unwrap_or_else(|| NOT_RECORDED_TEXT.to_string());
    view! {
        <h3>"Metadata"</h3>
        <dl class="audio-meta-dl">
            <dt>"Event"</dt><dd><code>{detection.event_id}</code></dd>
            <dt>"Heard"</dt><dd>{move || view! { <ShownTime time_ns=Some(detection.timestamp_ns) time_zone=time_zone.get() /> }}</dd>
            <dt>"Node"</dt><dd>{or_not_recorded(detection.source_node_id)}</dd>
            <dt>"Model label"</dt>
            <dd>
                {or_not_recorded(detection.label)} " "
                <span class="muted">{id_score_text(detection.label_confidence)}</span>
            </dd>
            <dt>"Decision"</dt><dd>{decision}</dd>
        </dl>
        {quality.map(audio_quality_facts)}
        <h3>"Classifier scores"</h3>
        {classifier_scores_view(scores)}
    }
}

fn audio_quality_facts(quality: AudioQuality) -> impl IntoView {
    let missing = quality.missing_ratio.unwrap_or(0.0);
    let gap_ms = quality.max_gap_seconds.unwrap_or(0.0) * 1000.0;
    let status = if quality.degraded.unwrap_or(false) {
        "Degraded"
    } else if quality.warning.unwrap_or(false) || missing > 0.0 || gap_ms > 0.0 {
        "Warning"
    } else {
        "Clean"
    };
    let source = quality.source_window_type.unwrap_or_else(|| "-".into());
    view! {
        <h3>"Audio quality"</h3>
        <dl class="audio-meta-dl">
            <dt>"Status"</dt><dd>{status}</dd>
            <dt>"Missing"</dt><dd>{format!("{:.1}%", missing * 100.0)}</dd>
            <dt>"Max gap"</dt><dd>{format!("{:.0} ms", gap_ms)}</dd>
            <dt>"Window"</dt><dd>{source}</dd>
        </dl>
    }
}

fn classifier_scores_view(evidence: ClassifierScoreEvidence) -> AnyView {
    let sentence = |text: String| view! { <p class="muted">{text}</p> }.into_any();
    match evidence {
        ClassifierScoreEvidence::NotRecorded => sentence("Classifier scores were not recorded.".to_string()),
        ClassifierScoreEvidence::ClassificationInterrupted { reason } => {
            sentence(format!("The classification did not finish: {reason}. There are no scores."))
        }
        ClassifierScoreEvidence::KnownEmpty => sentence("No additional hits.".to_string()),
        ClassifierScoreEvidence::NotAttributed(scores) => view! {
            <p>
                "These scores could not be attributed to this call. The clip may hold another caller, so none of them says what this call is."
            </p>
            {score_list("Scores not attributed to this call", scores)}
        }.into_any(),
        ClassifierScoreEvidence::Scored(scores) => score_list("Classifier scores", scores).into_any(),
    }
}

fn score_list(accessible_name: &'static str, scores: Vec<ClassifierScore>) -> impl IntoView {
    view! {
        <p class="muted">
            "How strongly each classifier heard each sound. The scores do not add up to 100%, and those of different classifiers are not comparable."
        </p>
        <ul class="audio-hits" aria-label=accessible_name>
            {scores.into_iter().map(classifier_score_row).collect_view()}
        </ul>
    }
}

fn classifier_score_row(entry: ClassifierScore) -> impl IntoView {
    let bar_width_percent = entry.score.unwrap_or(0.0).clamp(0.0, 1.0) * 100.0;
    view! {
        <li>
            <div class="audio-hit-row">
                <span class="audio-hit-label">{entry.label}</span>
                <span class="audio-hit-conf">
                    {entry.score.map_or_else(|| "not recorded".to_string(), percent_text)}
                </span>
            </div>
            <div class="tqi-bar" style=format!("width:{bar_width_percent:.0}%")></div>
            <span class="muted" style="font-size:11px">{entry.origin}</span>
        </li>
    }
}
