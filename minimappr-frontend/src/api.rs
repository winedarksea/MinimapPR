//! HTTP calls to the MinimapPR server, grouped by domain. Callers use the
//! `crate::api::...` paths re-exported here.

mod alert_actions;
mod camera_calibration;
mod detection_review;
mod feed_records;
mod feed_request;
mod hass;
mod heatmap;
mod http_failure;
mod limited_request;
mod linked_call;
mod live_feed_settings;
mod overlays;
mod page_id;
mod polling;
mod ptz;
mod config_save;
mod refusal_text;
mod request_guard;
mod review_queue;
mod rules;
mod transcript_feed;
mod unanswered_saves;
mod zone_change;
mod zones;

pub use alert_actions::{
    get_alert_actions, patch_alert_status, run_alert_action, ActionAnswer, ActionOffer, ActionRecord, AimedAt,
    AlertActions, RequestProblem,
};
pub use camera_calibration::{
    camera_calibration_action, get_camera_calibration, CalibrationAction,
};
pub use detection_review::{get_detection_record, patch_detection_review, ReviewNotSaved};
pub use heatmap::{fetch_heatmap, ExcludedCalls, HeatmapBin, HeatmapResponse};
pub use http_failure::http_failure_text;
pub use hass::{get_hass_status, hass_purge_discovery, hass_republish_discovery};
pub use limited_request::{send_within, Answer};
pub use page_id::page_id;
pub use live_feed_settings::{
    ANALYSIS_REQUEST_TIMEOUT_MS, HANDLED_ALERT_LIST_LIMIT, OPEN_ALERT_LIST_LIMIT, TRACK_LIST_LIMIT,
};
pub use linked_call::{get_linked_call, LinkedCallAnswer};
pub use overlays::{
    delete_overlay, list_overlays, patch_overlay, upload_overlay, MapOverlay, MapOverlayUpdate,
};
pub use polling::{refresh_nodes, refresh_overlays, refresh_zones, start_polling};
pub use ptz::{
    aim_ptz_node_at_ground, aim_ptz_node_at_track, arm_ptz_node, center_ptz_node, disarm_ptz_node,
    is_camera_state_unknown_after,
    move_ptz_node, ptz_has_manual_controls, snapshot_ptz_node, stop_ptz_node, MoveFailure, StopOutcome, StopReason,
};
pub use config_save::{patch_config, ConfigSaveProblem};
pub use refusal_text::{readable_refusal, readable_refusal_without_secrets};
pub use request_guard::hold_back_other_requests;
pub use review_queue::{
    get_review_queue_call, get_review_queue_page, NotListedReason, ReviewQueueCall, ReviewQueueCallAnswer,
    ReviewQueuePage, ReviewQueueScope, ReviewQueueToggles,
};
pub use rules::{get_rules, put_rules, RuleAction, RuleCondition, RuleModel, RulesConfigResponse};
pub(crate) use transcript_feed::upsert_transcript_line;
pub use unanswered_saves::UnansweredSaves;
pub use zone_change::{ChangeProblem, SaveOffer, ZoneChange};
pub use zones::{delete_zone, get_zone_usage, send_changed_zone, stored_zones_for, SoundsDiscarded, SpeechCaptureInZone, ZoneUsage};

use crate::state::NodeStatus;
use gloo_net::http::Request;

pub async fn register_node(payload: serde_json::Value) -> Result<NodeStatus, String> {
    let resp = Request::post("/api/v1/nodes")
        .header("Content-Type", "application/json")
        .body(serde_json::to_string(&payload).unwrap_or_default())
        .map_err(|e| e.to_string())?
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if resp.ok() {
        resp.json::<NodeStatus>().await.map_err(|e| e.to_string())
    } else {
        Err(resp.text().await.unwrap_or_default())
    }
}

/// Delete an offline node and its records. The backend rejects (409) any node
/// that is still active, so this only sticks for truly-stale nodes.
pub async fn delete_node(node_id: &str) -> Result<(), String> {
    let encoded = js_sys::encode_uri_component(node_id)
        .as_string()
        .unwrap_or_default();
    let url = format!("/api/v1/nodes/{encoded}");
    let resp = Request::delete(&url)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if resp.ok() || resp.status() == 204 {
        Ok(())
    } else {
        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        Err(if body.is_empty() {
            format!("HTTP {status}")
        } else {
            body
        })
    }
}
