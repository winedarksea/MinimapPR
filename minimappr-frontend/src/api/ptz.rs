//! Effector actions of PTZ camera nodes.

use super::limited_request::{send_within, Answer};
use crate::ptz_messages::describe_ptz_failure;
use gloo_net::http::Request;

/// Longer than the server's own limits for an aim or a still.
const ACTION_TIMEOUT_MS: u32 = 150_000;
/// While a button is held the next renewal waits for the answer to the last one.
const HELD_MOVE_TIMEOUT_MS: u32 = 10_000;
/// Slew a registered camera at a track's current position.
pub async fn aim_ptz_node_at_track(node_id: &str, track_id: &str) -> Result<(), String> {
    let encoded = js_sys::encode_uri_component(node_id)
        .as_string()
        .unwrap_or_default();
    let url = format!("/api/v1/nodes/{encoded}/effector/aim");
    let body = serde_json::json!({ "track_id": track_id });
    ptz_action(&url, &body).await.map(|_| ())
}

/// Aim a camera at a map point (east, north in site meters). The server adds
/// the ground height near the camera. Returns once the camera has arrived.
pub async fn aim_ptz_node_at_ground(node_id: &str, east_north_m: [f64; 2]) -> Result<(), String> {
    let body = serde_json::json!({ "ground_target": east_north_m });
    ptz_action(&effector_url(node_id, "aim"), &body).await.map(|_| ())
}

/// Start moving, or keep moving, while a button is held (`hold_id` per press).
pub async fn move_ptz_node(node_id: &str, direction: &str, speed: &str, hold_id: &str) -> Result<(), String> {
    let body = serde_json::json!({ "direction": direction, "speed": speed, "hold_id": hold_id });
    ptz_action_within(HELD_MOVE_TIMEOUT_MS, &effector_url(node_id, "move"), &body).await.map(|_| ())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopOutcome {
    Confirmed,
    /// Someone's newer move began after this Stop, which must not be sent again: it would end that.
    Superseded,
}

/// What the server should know of a Stop besides its camera.
#[derive(Clone, Default, serde::Serialize)]
pub struct StopReason {
    /// The held move that ends.
    pub hold_id: Option<String>,
    /// The same for each repeat of one press, so that a repeat does not end somebody's newer move.
    pub press_id: Option<String>,
}

/// One request. `camera_movements` repeats it until it is over; use that in views.
pub async fn stop_ptz_node(node_id: &str, reason: &StopReason, limit_ms: u32) -> Result<StopOutcome, String> {
    let body = serde_json::json!(reason);
    let answer = send_within(limit_ms, Request::post(&effector_url(node_id, "stop")), Some(body.to_string())).await?;
    let is_superseded = serde_json::from_str::<serde_json::Value>(&answer.body)
        .is_ok_and(|result| result.get("failure_class").and_then(|class| class.as_str()) == Some("superseded"));
    if is_superseded {
        return Ok(StopOutcome::Superseded);
    }
    completed_action(&answer).map(|_| StopOutcome::Confirmed)
}

/// Turn the camera so this point of its picture is in the middle.
pub async fn center_ptz_node(node_id: &str, x_fraction: f64, y_fraction: f64) -> Result<(), String> {
    let body = serde_json::json!({ "x": x_fraction, "y": y_fraction });
    ptz_action(&effector_url(node_id, "center"), &body).await.map(|_| ())
}

pub async fn ptz_has_manual_controls(node_id: &str) -> bool {
    let Ok(resp) = Request::get(&effector_url(node_id, "status")).send().await else {
        return false;
    };
    resp.json::<serde_json::Value>()
        .await
        .ok()
        .and_then(|status| status.pointer("/capabilities/extra/manual_controls")?.as_bool())
        .unwrap_or(false)
}

pub(super) fn effector_url(node_id: &str, action: &str) -> String {
    let encoded = js_sys::encode_uri_component(node_id)
        .as_string()
        .unwrap_or_default();
    format!("/api/v1/nodes/{encoded}/effector/{action}")
}

/// Capture and persist a still from a camera, linked to a track/detection.
pub async fn snapshot_ptz_node(node_id: &str, track_id: Option<&str>) -> Result<String, String> {
    let encoded = js_sys::encode_uri_component(node_id)
        .as_string()
        .unwrap_or_default();
    let url = format!("/api/v1/nodes/{encoded}/effector/snapshot");
    let body = serde_json::json!({ "track_id": track_id });
    let result = ptz_action(&url, &body).await?;
    result
        .get("result_refs")
        .and_then(|refs| refs.get(0))
        .and_then(|id| id.as_str())
        .map(str::to_string)
        .ok_or_else(|| "still saved without an artifact id".to_string())
}

/// Arm a camera node's PTZ effector so it will accept slew/aim actions.
pub async fn arm_ptz_node(node_id: &str) -> Result<(), String> {
    let encoded = js_sys::encode_uri_component(node_id)
        .as_string()
        .unwrap_or_default();
    let url = format!("/api/v1/nodes/{encoded}/effector/arm");
    ptz_action(&url, &serde_json::json!({})).await.map(|_| ())
}

/// Disarm a camera node's PTZ effector.
pub async fn disarm_ptz_node(node_id: &str) -> Result<(), String> {
    let encoded = js_sys::encode_uri_component(node_id)
        .as_string()
        .unwrap_or_default();
    let url = format!("/api/v1/nodes/{encoded}/effector/disarm");
    ptz_action(&url, &serde_json::json!({})).await.map(|_| ())
}

/// POST a PTZ action and return its result body when it completed. The backend
/// returns 409 (not 2xx) with a `failure_class` when an action is refused, and
/// `detail` for request errors, so read the body in every case.
async fn ptz_action(url: &str, body: &serde_json::Value) -> Result<serde_json::Value, String> {
    ptz_action_within(ACTION_TIMEOUT_MS, url, body).await
}

async fn ptz_action_within(limit_ms: u32, url: &str, body: &serde_json::Value) -> Result<serde_json::Value, String> {
    completed_action(&send_within(limit_ms, Request::post(url), Some(body.to_string())).await?)
}

fn completed_action(answer: &Answer) -> Result<serde_json::Value, String> {
    let result: serde_json::Value = serde_json::from_str(&answer.body).map_err(|_| answer.failure_text())?;
    if result.get("status").and_then(|v| v.as_str()) == Some("COMPLETED") {
        return Ok(result);
    }
    let reason = ["failure_class", "detail"].iter().find_map(|key| result.get(*key).and_then(|v| v.as_str()));
    Err(reason.map(describe_ptz_failure).unwrap_or_else(|| answer.failure_text()))
}
