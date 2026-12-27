//! Adds one accepted call to the page's results and mirrors it to the shared
//! `AppState` feed.

use leptos::prelude::Update;

use super::browser_bindings::birdnet_label;
use super::field_configuration::{LOCAL_DETECTION_FEED_CAPACITY, RECEIVED_DETECTION_FEED_CAPACITY};
use super::field_results::{FieldResult, ResultSource};
use super::field_signals::FieldSignals;
use crate::mock::field_shim::{self, FieldDetectionReport};
use crate::state::AppState;

const THIS_PHONE_NODE_LABEL: &str = "this-phone";

pub fn label_name(label_row: u32) -> String {
    birdnet_label(label_row).map_or_else(|| format!("Unnamed (label {label_row})"), |label| label.common_name)
}

pub fn list_result(result: FieldResult, has_clip: bool, signals: FieldSignals, app_state: &AppState) {
    let (event_id, reporting_node_label, heard_at_unix_milliseconds) = match result.source {
        ResultSource::ThisPhone => {
            (format!("local-{}", result.sequence), THIS_PHONE_NODE_LABEL.to_string(), Some(result.unix_milliseconds))
        }
        ResultSource::Peer { peer_id, .. } => (format!("peer-{peer_id}-{}", result.sequence), format!("peer-{peer_id}"), None),
    };
    let report = FieldDetectionReport {
        event_id,
        reporting_node_label,
        label: label_name(result.label_row),
        confidence: f64::from(result.score),
        has_clip,
        heard_at_unix_milliseconds,
    };
    let mut newly_listed = false;
    signals.results.update(|results| newly_listed = results.insert(result));
    if newly_listed {
        field_shim::publish_detection(app_state, report, LOCAL_DETECTION_FEED_CAPACITY + RECEIVED_DETECTION_FEED_CAPACITY);
    }
}
