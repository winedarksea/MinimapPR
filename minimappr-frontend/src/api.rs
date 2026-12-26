//! HTTP calls to the MinimapPR server, grouped by domain. Callers use the
//! `crate::api::...` paths re-exported here.

mod camera_calibration;
mod hass;
mod overlays;
mod polling;
mod ptz;
mod refusal_text;
mod rules;
mod transcript_feed;

pub use camera_calibration::{
    camera_calibration_action, get_camera_calibration, CalibrationAction,
};
pub use hass::{get_hass_status, hass_purge_discovery, hass_republish_discovery};
pub use overlays::{
    delete_overlay, list_overlays, patch_overlay, upload_overlay, MapOverlay, MapOverlayUpdate,
};
pub use polling::{refresh_nodes, refresh_overlays, start_polling};
pub use ptz::{
    aim_ptz_node_at_ground, aim_ptz_node_at_track, arm_ptz_node, center_ptz_node, disarm_ptz_node,
    move_ptz_node, ptz_has_manual_controls, snapshot_ptz_node, stop_ptz_node,
};
pub use refusal_text::{readable_refusal, readable_refusal_without_secrets};
pub use rules::{get_rules, put_rules, RuleAction, RuleCondition, RuleModel, RulesConfigResponse};
pub(crate) use transcript_feed::upsert_transcript_line;

use crate::state::{NodeStatus, ZoneSpec};
use gloo_net::http::Request;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct HeatmapBin {
    pub lat: f64,
    pub lon: f64,
    pub weight: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct HeatmapResponse {
    pub window: String,
    pub bin_deg: f64,
    pub now_ns: i64,
    pub bins: Vec<HeatmapBin>,
}

async fn fetch_json<T: DeserializeOwned>(url: &str) -> Result<T, String> {
    let resp = Request::get(url).send().await.map_err(|error| error.to_string())?;
    if !resp.ok() {
        return Err(format!("HTTP {}", resp.status()));
    }
    resp.json()
        .await
        .map_err(|error| format!("unreadable answer: {error}"))
}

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

pub async fn patch_config(
    updates: serde_json::Value,
) -> Result<crate::state::ConfigSnapshot, String> {
    let resp = Request::patch("/api/v1/config")
        .header("Content-Type", "application/json")
        .body(serde_json::to_string(&updates).unwrap_or_default())
        .map_err(|e| e.to_string())?
        .send()
        .await
        .map_err(|e| e.to_string())?;

    if resp.ok() {
        resp.json::<crate::state::ConfigSnapshot>()
            .await
            .map_err(|e| e.to_string())
    } else {
        let body = resp.text().await.unwrap_or_default();
        Err(body)
    }
}

pub async fn upsert_zone(zone: ZoneSpec) -> Result<(), String> {
    let encoded = js_sys::encode_uri_component(&zone.id)
        .as_string()
        .unwrap_or_default();
    let url = format!("/api/v1/zones/{encoded}");
    let resp = Request::put(&url)
        .header("Content-Type", "application/json")
        .body(serde_json::to_string(&zone).unwrap_or_default())
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;

    if resp.ok() {
        Ok(())
    } else {
        Err(resp.text().await.unwrap_or_default())
    }
}

pub async fn fetch_heatmap(window: &str) -> Result<HeatmapResponse, String> {
    let encoded_window = js_sys::encode_uri_component(window)
        .as_string()
        .unwrap_or_else(|| "1h".to_string());
    let url = format!("/api/v1/analytics/heatmap?window={encoded_window}&bin=0.0001&max_bins=5000");
    let resp = Request::get(&url)
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if resp.ok() {
        resp.json::<HeatmapResponse>()
            .await
            .map_err(|error| error.to_string())
    } else {
        Err(resp.text().await.unwrap_or_default())
    }
}

pub async fn patch_detection_review(
    detection_id: &str,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let encoded = js_sys::encode_uri_component(detection_id)
        .as_string()
        .unwrap_or_default();
    let url = format!("/api/v1/detections/{encoded}/review");
    let resp = Request::patch(&url)
        .header("Content-Type", "application/json")
        .body(serde_json::to_string(&payload).unwrap_or_default())
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if resp.ok() {
        resp.json::<serde_json::Value>()
            .await
            .map_err(|error| error.to_string())
    } else {
        Err(resp.text().await.unwrap_or_default())
    }
}

pub async fn patch_alert_status(
    alert_id: &str,
    status: &str,
    reason: Option<&str>,
) -> Result<String, String> {
    let encoded_alert_id = js_sys::encode_uri_component(alert_id);
    let encoded_status = js_sys::encode_uri_component(status);
    let mut url = format!("/api/v1/alerts/{encoded_alert_id}?status={encoded_status}");
    if let Some(reason) = reason.filter(|value| !value.is_empty()) {
        let encoded_reason = js_sys::encode_uri_component(reason)
            .as_string()
            .unwrap_or_default();
        url.push_str("&reason=");
        url.push_str(&encoded_reason);
    }

    let resp = Request::patch(&url)
        .send()
        .await
        .map_err(|error| error.to_string())?;

    if resp.ok() {
        let payload = resp
            .json::<serde_json::Value>()
            .await
            .map_err(|error| error.to_string())?;
        let next_status = payload
            .get("status")
            .and_then(|value| value.as_str())
            .unwrap_or(status);
        Ok(next_status.to_string())
    } else {
        let body = resp.text().await.unwrap_or_default();
        Err(body)
    }
}
