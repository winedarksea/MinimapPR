//! The detection record behind the analysis view: its wire model and its load.
//! The review in it goes to the drafts store (`state::review_drafts`), not into `Detection`.

use super::classifier_scores::{classifier_score_evidence, ClassifierScoreEvidence, ScoresByKey};
use crate::api::get_detection_record;
use crate::state::review_drafts::SavedReview;
use crate::state::ReviewDrafts;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct AudioQuality {
    #[serde(default)]
    pub(super) source_window_type: Option<String>,
    #[serde(default)]
    pub(super) missing_ratio: Option<f64>,
    #[serde(default)]
    pub(super) max_gap_seconds: Option<f64>,
    #[serde(default)]
    pub(super) warning: Option<bool>,
    #[serde(default)]
    pub(super) degraded: Option<bool>,
}

/// The parts of the server's `DetectionEvent` this view shows, under its field names.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub(super) struct Detection {
    pub(super) event_id: String,
    pub(super) timestamp_ns: i64,
    /// `None` when the node was deleted since.
    pub(super) source_node_id: Option<String>,
    pub(super) label: Option<String>,
    /// The ID score. `confidence` is about the location.
    pub(super) label_confidence: Option<f64>,
    classifier_scores: Option<ScoresByKey>,
    feature_summary: Option<serde_json::Value>,
    snippet_path: Option<String>,
    /// The same record as the live map reads it.
    #[serde(skip)]
    live_map_record: Option<crate::state::Detection>,
}

impl Detection {
    pub(super) fn has_saved_clip(&self) -> bool {
        self.snippet_path.as_deref().is_some_and(|path| !path.is_empty())
    }

    pub(super) fn classifier_scores(&self) -> ClassifierScoreEvidence {
        classifier_score_evidence(self.classifier_scores.as_ref(), self.feature_summary.as_ref(), self.label_confidence)
    }

    pub(super) fn audio_quality(&self) -> Option<AudioQuality> {
        AudioQuality::deserialize(self.feature_summary.as_ref()?.get("audio_quality")?).ok()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum DetectionRecordLoad {
    /// Audio without a detection: a track or a transcript.
    NotApplicable,
    Loading,
    Failed { reason: String },
    Loaded(Detection),
}

impl DetectionRecordLoad {
    pub(super) fn live_map_record(&self) -> Option<&crate::state::Detection> {
        match self {
            DetectionRecordLoad::Loaded(detection) => detection.live_map_record.as_ref(),
            _ => None,
        }
    }

    pub(super) fn heard_ns(&self) -> Option<i64> {
        match self {
            DetectionRecordLoad::Loaded(detection) => Some(detection.timestamp_ns),
            _ => None,
        }
    }
}

/// Loads the record, and its review into the drafts store, again whenever `reload_request`
/// changes. `detection_id` is `None` for audio without a detection.
pub(super) fn load_detection_record_on_mount(
    detection_id: Option<String>,
    drafts: RwSignal<ReviewDrafts>,
    reload_request: RwSignal<u32>,
) -> RwSignal<DetectionRecordLoad> {
    let record_load = RwSignal::new(match detection_id {
        Some(_) => DetectionRecordLoad::Loading,
        None => DetectionRecordLoad::NotApplicable,
    });
    Effect::new(move |_| {
        let request_number = reload_request.get();
        let Some(detection_id) = detection_id.clone() else {
            return;
        };
        record_load.set(DetectionRecordLoad::Loading);
        spawn_local(async move {
            let answer = fetch_detection_record(&detection_id).await;
            // The store is keyed by detection, so it takes the answer also after this view is gone.
            // A failure belongs to this load alone: another view may have the record already.
            if let Ok((_, saved_review)) = &answer {
                drafts.update(|drafts| drafts.load_succeeded(&detection_id, saved_review.clone()));
            }
            // Another number: a newer load took over. `None`: the view was closed meanwhile, and
            // reading a disposed signal would panic.
            if reload_request.try_get_untracked() != Some(request_number) {
                return;
            }
            record_load.set(match answer {
                Ok((record, _)) => DetectionRecordLoad::Loaded(record),
                Err(reason) => DetectionRecordLoad::Failed { reason },
            });
        });
    });
    record_load
}

async fn fetch_detection_record(detection_id: &str) -> Result<(Detection, SavedReview), String> {
    let record = get_detection_record(detection_id).await?;
    let saved_review = SavedReview::deserialize(&record).map_err(|error| format!("parse: {error}"))?;
    let mut detection = Detection::deserialize(&record).map_err(|error| format!("parse: {error}"))?;
    detection.live_map_record =
        Some(crate::state::Detection::deserialize(&record).map_err(|error| format!("parse: {error}"))?);
    Ok((detection, saved_review))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The answers recorded from the real server for the browser harness.
    fn recorded_call(detection_id: &str) -> Detection {
        let calls: Vec<Detection> =
            serde_json::from_str(include_str!("../../../tests/ux/fixtures/detections.json")).unwrap();
        calls.into_iter().find(|call| call.event_id == detection_id).unwrap()
    }

    #[test]
    fn the_servers_field_names_are_read() {
        let robin = recorded_call("call-0");
        assert_eq!(robin.source_node_id.as_deref(), Some("creek"));
        assert!(robin.has_saved_clip());
        let ClassifierScoreEvidence::Scored(scores) = robin.classifier_scores() else {
            panic!("scores are recorded");
        };
        assert_eq!(scores.len(), 3);
        assert!(!recorded_call("call-4").has_saved_clip());
    }

    #[test]
    fn a_sparse_record_still_decodes() {
        let call: Detection = serde_json::from_str(r#"{"event_id": "a", "timestamp_ns": 1}"#).unwrap();
        assert_eq!(call.classifier_scores(), ClassifierScoreEvidence::NotRecorded);
        assert_eq!(call.audio_quality(), None);
        assert!(!call.has_saved_clip());
    }
}
