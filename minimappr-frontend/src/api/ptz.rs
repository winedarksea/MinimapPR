//! Effector actions of PTZ camera nodes.

use crate::ptz_messages::describe_ptz_failure;
use gloo_net::http::Request;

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
    ptz_action(&effector_url(node_id, "move"), &body).await.map(|_| ())
}

pub async fn stop_ptz_node(node_id: &str, hold_id: Option<&str>) -> Result<(), String> {
    let body = serde_json::json!({ "hold_id": hold_id });
    ptz_action(&effector_url(node_id, "stop"), &body).await.map(|_| ())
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
    let resp = Request::post(url)
        .header("Content-Type", "application/json")
        .body(serde_json::to_string(body).unwrap_or_default())
        .map_err(|e| e.to_string())?
        .send()
        .await
        .map_err(|e| e.to_string())?;
    let result = resp
        .json::<serde_json::Value>()
        .await
        .map_err(|e| e.to_string())?;
    if result.get("status").and_then(|v| v.as_str()) == Some("COMPLETED") {
        return Ok(result);
    }
    Err(describe_ptz_failure(
        ["failure_class", "detail"]
            .iter()
            .find_map(|key| result.get(*key).and_then(|v| v.as_str()))
            .unwrap_or("action failed"),
    ))
}
