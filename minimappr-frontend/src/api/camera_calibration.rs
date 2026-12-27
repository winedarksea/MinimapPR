//! Calibration steps of PTZ camera nodes.

use super::page_id::{page_id, PAGE_HEADER};
use super::ptz::effector_url;
use crate::pages::settings::nodes::camera_calibration::CalibrationState;
use crate::ptz_messages::describe_ptz_failure;
use gloo_net::http::Request;

#[derive(Clone, Copy, PartialEq)]
pub enum CalibrationAction {
    Survey,
    PointedAt,
    Fit,
    Check,
    Clear,
}

pub async fn get_camera_calibration(node_id: &str) -> Result<CalibrationState, String> {
    let resp = Request::get(&effector_url(node_id, "calibration"))
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !resp.ok() {
        return Err(format!("HTTP {}", resp.status()));
    }
    resp.json().await.map_err(|e| e.to_string())
}

/// Run a calibration step. The state comes back after a refused step too.
pub async fn camera_calibration_action(
    node_id: &str,
    action: CalibrationAction,
    body: &serde_json::Value,
) -> (Result<(), String>, Option<CalibrationState>) {
    let request = match action {
        CalibrationAction::Survey => Request::post(&effector_url(node_id, "calibration/survey")),
        CalibrationAction::PointedAt => Request::post(&effector_url(node_id, "calibration/pointed-at")),
        CalibrationAction::Fit => Request::post(&effector_url(node_id, "calibration/fit")),
        CalibrationAction::Check => Request::post(&effector_url(node_id, "calibration/check")),
        CalibrationAction::Clear => Request::delete(&effector_url(node_id, "calibration")),
    };
    let answer = async {
        request
            .header(PAGE_HEADER, &page_id())
            .json(body)
            .map_err(|e| e.to_string())?
            .send()
            .await
            .map_err(|e| e.to_string())?
            .json::<serde_json::Value>()
            .await
            .map_err(|e| e.to_string())
    };
    let answer = match answer.await {
        Ok(answer) => answer,
        Err(message) => return (Err(message), None),
    };
    let text = |key: &str| answer.get(key).and_then(|value| value.as_str());
    let outcome = if text("status") == Some("COMPLETED") {
        // A completed survey can still have missed a tag.
        match text("detail") {
            Some(detail) if !detail.starts_with("tags_off_by:") => Err(describe_ptz_failure(detail)),
            _ => Ok(()),
        }
    } else {
        Err(describe_ptz_failure(
            text("failure_class").or_else(|| text("detail")).unwrap_or("action failed"),
        ))
    };
    let state = answer.get("state").and_then(|state| serde_json::from_value(state.clone()).ok());
    (outcome, state)
}
