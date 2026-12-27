//! Effector actions of PTZ camera nodes.

use super::limited_request::{send_within, Answer};
use crate::ptz_messages::describe_ptz_failure;
use gloo_net::http::Request;

/// Longer than the server's own limits for an aim or a still.
const ACTION_TIMEOUT_MS: u32 = 150_000;
/// While a button is held the next renewal waits for the answer to the last one.
const HELD_MOVE_TIMEOUT_MS: u32 = 10_000;

/// Why a requested move did not end with the camera on its target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoveFailure {
    /// The server said so. `is_moved_by_another`: the camera may move all the same.
    NotDone { reason: String, is_moved_by_another: bool },
    /// No answer, none that tells, or a fault of the camera: it may still turn.
    OutcomeUnknown(String),
}

/// Failures after which the camera is known to rest, from `minimappr/core/effectors`: found before
/// any motor order, or given only after the final Stop was confirmed; `superseded` has a newer move,
/// with a Stop of its own. Every other one can come from a motor order or from that Stop itself.
const FAILURES_WITH_CAMERA_AT_REST: [&str; 11] = [
    "not_found",
    "not_connected",
    "no_movement_strategy",
    "target_out_of_range",
    "position_jumped",
    "stalled",
    "did_not_converge",
    "target_above_safe_top",
    "near_the_top",
    "position_unknown",
    "superseded",
];

/// The others that the server has now. One that is in neither list counts as one of these;
/// `tests/test_camera_failure_codes_known_to_page.py` fails until it is put into one of the two.
#[cfg(test)]
const FAULTS_AFTER_WHICH_IT_MAY_TURN: [&str; 7] = [
    "timeout",
    "unreachable",
    "login_rejected",
    "bad_response",
    "camera_busy",
    "command_refused",
    "not_settled",
];

/// Refusals that say that something else moves the camera: beginnings, then whole codes.
const MOVED_BY_ANOTHER_BEGINNINGS: [&str; 2] = ["held_by_", "camera_moves_itself:"];
const MOVED_BY_ANOTHER: [&str; 4] = ["superseded", "manual_move", "replaced_by_follow", "calibration"];

/// `REJECTED` is always decided by the server itself; `FAILED` is mostly a fault on the way to the camera.
pub fn is_camera_state_unknown_after(status: &str, failure_class: Option<&str>) -> bool {
    status == "FAILED" && !failure_class.is_some_and(|class| FAILURES_WITH_CAMERA_AT_REST.contains(&class))
}

/// Slew a registered camera at a track's current position.
pub async fn aim_ptz_node_at_track(node_id: &str, track_id: &str) -> Result<(), MoveFailure> {
    let encoded = js_sys::encode_uri_component(node_id)
        .as_string()
        .unwrap_or_default();
    let url = format!("/api/v1/nodes/{encoded}/effector/aim");
    let body = serde_json::json!({ "track_id": track_id });
    request_move(&url, &body).await
}

/// Aim a camera at a map point (east, north in site meters). The server adds
/// the ground height near the camera. Returns once the camera has arrived.
pub async fn aim_ptz_node_at_ground(node_id: &str, east_north_m: [f64; 2]) -> Result<(), MoveFailure> {
    let body = serde_json::json!({ "ground_target": east_north_m });
    request_move(&effector_url(node_id, "aim"), &body).await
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
    /// The server has no such camera any more, so nothing can be stopped.
    Gone,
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
    let result = serde_json::from_str::<serde_json::Value>(&answer.body).unwrap_or_default();
    match result.get("failure_class").and_then(|class| class.as_str()) {
        Some("superseded") => return Ok(StopOutcome::Superseded),
        Some("not_found") => return Ok(StopOutcome::Gone),
        _ => {}
    }
    completed_action(&answer).map(|_| StopOutcome::Confirmed)
}

/// Turn the camera so this point of its picture is in the middle.
pub async fn center_ptz_node(node_id: &str, x_fraction: f64, y_fraction: f64) -> Result<(), MoveFailure> {
    let body = serde_json::json!({ "x": x_fraction, "y": y_fraction });
    request_move(&effector_url(node_id, "center"), &body).await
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

fn is_move_of_another(failure_class: &str) -> bool {
    MOVED_BY_ANOTHER.contains(&failure_class)
        || MOVED_BY_ANOTHER_BEGINNINGS.iter().any(|beginning| failure_class.starts_with(beginning))
}

async fn request_move(url: &str, body: &serde_json::Value) -> Result<(), MoveFailure> {
    let answer = send_within(ACTION_TIMEOUT_MS, Request::post(url), Some(body.to_string()))
        .await
        .map_err(MoveFailure::OutcomeUnknown)?;
    read_move_answer(&answer)
}

fn read_move_answer(answer: &Answer) -> Result<(), MoveFailure> {
    let Err(reason) = completed_action(answer) else { return Ok(()) };
    let result = serde_json::from_str::<serde_json::Value>(&answer.body).unwrap_or_default();
    let text_of = |key: &str| result.get(key).and_then(|value| value.as_str());
    let is_told = match text_of("status") {
        Some(status @ ("REJECTED" | "FAILED")) => !is_camera_state_unknown_after(status, text_of("failure_class")),
        _ => (400..500).contains(&answer.status),
    };
    // A server or proxy fault can come after the camera began to turn.
    let is_moved_by_another = text_of("failure_class").is_some_and(is_move_of_another);
    Err(if is_told { MoveFailure::NotDone { reason, is_moved_by_another } } else { MoveFailure::OutcomeUnknown(reason) })
}

fn completed_action(answer: &Answer) -> Result<serde_json::Value, String> {
    let result: serde_json::Value = serde_json::from_str(&answer.body).map_err(|_| answer.failure_text())?;
    if result.get("status").and_then(|v| v.as_str()) == Some("COMPLETED") {
        return Ok(result);
    }
    let reason = ["failure_class", "detail"].iter().find_map(|key| result.get(*key).and_then(|v| v.as_str()));
    Err(reason.map(describe_ptz_failure).unwrap_or_else(|| answer.failure_text()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_told_outcome_ends_a_requested_move() {
        let read = |status, body: &str| read_move_answer(&Answer { status, body: body.to_string() });
        assert_eq!(read(200, r#"{"status":"COMPLETED"}"#), Ok(()));
        assert_eq!(
            read(409, r#"{"status":"REJECTED","failure_class":"superseded"}"#),
            Err(MoveFailure::NotDone { reason: "Replaced by another move.".into(), is_moved_by_another: true })
        );
        let failed = |class: &str| read(409, &format!(r#"{{"status":"FAILED","failure_class":"{class}"}}"#));
        for class in FAULTS_AFTER_WHICH_IT_MAY_TURN.into_iter().chain(["SomeNewError"]) {
            assert!(matches!(failed(class), Err(MoveFailure::OutcomeUnknown(_))), "{class}");
        }
        for class in FAILURES_WITH_CAMERA_AT_REST {
            assert!(matches!(failed(class), Err(MoveFailure::NotDone { .. })), "{class}");
        }
        assert!(matches!(read(404, r#"{"detail":"Track not found"}"#), Err(MoveFailure::NotDone { .. })));
        assert!(matches!(read(502, "<html>"), Err(MoveFailure::OutcomeUnknown(_))));
        assert!(matches!(read(200, "{}"), Err(MoveFailure::OutcomeUnknown(_))));
    }

    #[test]
    fn a_refusal_tells_whether_something_else_moves_the_camera() {
        for class in ["held_by_manual", "held_by_follow", "held_by_calibration", "camera_moves_itself:guard", "manual_move"] {
            assert!(is_move_of_another(class), "{class}");
        }
        for class in ["interlock:disarmed", "calibration_outdated:zoom", "not_calibrated", "rate_limited", "stopped"] {
            assert!(!is_move_of_another(class), "{class}");
        }
    }
}
