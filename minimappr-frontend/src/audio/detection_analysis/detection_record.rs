//! The detection record behind the analysis view: its wire model and its load.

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
    #[serde(default)]
    pub(super) review_state: Option<String>,
    #[serde(default)]
    pub(super) review_label: Option<String>,
    #[serde(default)]
    pub(super) review_label_category: Option<String>,
    #[serde(default)]
    pub(super) review_notes: Option<String>,
    #[serde(default)]
    pub(super) review_updated_ns: Option<i64>,
    #[serde(default)]
    pub(super) promote_to_training: bool,
    #[serde(default)]
    pub(super) training_example_kind: Option<String>,
}

pub(super) fn review_state_class(state: &str) -> &'static str {
    match state {
        "confirmed" => "tone-badge ok",
        "rejected" => "tone-badge danger",
        "unreviewed" => "tone-badge neutral",
        _ => "tone-badge neutral",
    }
}

/// Where a load puts its outcome.
#[derive(Clone, Copy)]
pub(super) struct DetectionLoadSignals {
    pub(super) detection: RwSignal<Option<Detection>>,
    pub(super) metadata_loaded: RwSignal<bool>,
    pub(super) error: RwSignal<Option<String>>,
    pub(super) info: RwSignal<Option<String>>,
}

/// Fetch metadata panel details when this view is backed by a detection.
pub(super) fn load_detection_record_on_mount(
    metadata_url: String,
    load_detection_metadata: bool,
    render_gen: RwSignal<u32>,
    signals: DetectionLoadSignals,
) {
    let DetectionLoadSignals { detection, metadata_loaded, error, info } = signals;
    Effect::new(move |_| {
        let gen = render_gen.get_untracked().wrapping_add(1);
        render_gen.set(gen);
        detection.set(None);
        metadata_loaded.set(false);
        error.set(None);
        info.set(None);
        if !load_detection_metadata {
            metadata_loaded.set(true);
            return;
        }
        let det_url = metadata_url.clone();
        spawn_local(async move {
            let result = Request::get(&det_url).send().await;
            // Abort if a newer cycle started while we were awaiting.
            if render_gen.get_untracked() != gen {
                return;
            }
            match result {
                Ok(r) if r.ok() => match r.json::<Detection>().await {
                    Ok(d) => {
                        if render_gen.get_untracked() == gen {
                            detection.set(Some(d));
                            metadata_loaded.set(true);
                        }
                    }
                    Err(e) => {
                        if render_gen.get_untracked() == gen {
                            error.set(Some(format!("parse: {e}")));
                            metadata_loaded.set(true);
                        }
                    }
                },
                Ok(r) => {
                    if render_gen.get_untracked() == gen {
                        error.set(Some(format!("HTTP {}", r.status())));
                        metadata_loaded.set(true);
                    }
                }
                Err(e) => {
                    if render_gen.get_untracked() == gen {
                        error.set(Some(e.to_string()));
                        metadata_loaded.set(true);
                    }
                }
            }
        });
    });
}
