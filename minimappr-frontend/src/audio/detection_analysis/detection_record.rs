//! The detection record behind the analysis view: its wire model and its load.
//! The review in it goes to the drafts store (`state::review_drafts`), not into `Detection`.

use crate::api::http_failure_text;
use crate::state::review_drafts::SavedReview;
use crate::state::ReviewDrafts;
use crate::url_encoding::encode_uri_component_pure;
use gloo_net::http::Request;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct LabelHit {
    #[serde(default)]
    pub(super) label: String,
    #[serde(default)]
    pub(super) confidence: f64,
    #[serde(default)]
    pub(super) source: Option<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct AudioQuality {
    #[serde(default)]
    pub(super) source_window_type: Option<String>,
    #[serde(default)]
    pub(super) coverage_ratio: Option<f64>,
    #[serde(default)]
    pub(super) missing_ratio: Option<f64>,
    #[serde(default)]
    pub(super) max_gap_seconds: Option<f64>,
    #[serde(default)]
    pub(super) warning: Option<bool>,
    #[serde(default)]
    pub(super) degraded: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct FeatureSummary {
    #[serde(default)]
    pub(super) audio_quality: Option<AudioQuality>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct Detection {
    #[serde(default)]
    pub(super) event_id: String,
    #[serde(default)]
    pub(super) detection_id: Option<String>,
    #[serde(default)]
    pub(super) timestamp_ns: i64,
    #[serde(default)]
    pub(super) node_id: Option<String>,
    #[serde(default)]
    pub(super) label: Option<String>,
    #[serde(default)]
    pub(super) label_category: Option<String>,
    #[serde(default)]
    pub(super) label_confidence: Option<f64>,
    #[serde(default)]
    pub(super) label_hits: Vec<LabelHit>,
    #[serde(default)]
    pub(super) classification_label_hits: Option<Vec<LabelHit>>,
    #[serde(default)]
    pub(super) feature_summary: Option<FeatureSummary>,
}

/// Where a load puts its outcome.
#[derive(Clone, Copy)]
pub(super) struct DetectionLoadSignals {
    pub(super) detection: RwSignal<Option<Detection>>,
    pub(super) metadata_loaded: RwSignal<bool>,
    pub(super) error: RwSignal<Option<String>>,
    pub(super) info: RwSignal<Option<String>>,
}

/// Loads the record into the view's signals and its review into the drafts store, again
/// whenever `reload_request` changes. `detection_id` is `None` for audio without a detection.
pub(super) fn load_detection_record_on_mount(
    detection_id: Option<String>,
    drafts: RwSignal<ReviewDrafts>,
    reload_request: RwSignal<u32>,
    render_gen: RwSignal<u32>,
    signals: DetectionLoadSignals,
) {
    let DetectionLoadSignals { detection, metadata_loaded, error, info } = signals;
    Effect::new(move |_| {
        reload_request.track();
        let gen = render_gen.get_untracked().wrapping_add(1);
        render_gen.set(gen);
        detection.set(None);
        metadata_loaded.set(false);
        error.set(None);
        info.set(None);
        let Some(detection_id) = detection_id.clone() else {
            metadata_loaded.set(true);
            return;
        };
        spawn_local(async move {
            let answer = fetch_detection_record(&detection_id).await;
            // The store is keyed by detection, so it takes the answer also after this view is gone.
            drafts.update(|drafts| match &answer {
                Ok((_, saved_review)) => drafts.load_succeeded(&detection_id, saved_review.clone()),
                Err(reason) => drafts.load_failed(&detection_id, reason.clone()),
            });
            // `None` when the view was closed meanwhile; reading a disposed signal would panic.
            if render_gen.try_get_untracked() != Some(gen) {
                return;
            }
            match answer {
                Ok((record, _)) => detection.set(Some(record)),
                Err(reason) => error.set(Some(reason)),
            }
            metadata_loaded.set(true);
        });
    });
}

async fn fetch_detection_record(detection_id: &str) -> Result<(Detection, SavedReview), String> {
    let url = format!("/api/v1/detections/{}", encode_uri_component_pure(detection_id));
    let response = Request::get(&url).send().await.map_err(|error| error.to_string())?;
    if !response.ok() {
        return Err(http_failure_text(response).await);
    }
    let record = response.json::<serde_json::Value>().await.map_err(|error| format!("parse: {error}"))?;
    let saved_review = SavedReview::deserialize(&record).map_err(|error| format!("parse: {error}"))?;
    let detection = Detection::deserialize(&record).map_err(|error| format!("parse: {error}"))?;
    Ok((detection, saved_review))
}
