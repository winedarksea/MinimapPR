//! Saving a person's review of one detection.

use super::http_failure::http_failure_text;
use crate::url_encoding::encode_uri_component_pure;
use gloo_net::http::Request;

pub async fn patch_detection_review(
    detection_id: &str,
    payload: serde_json::Value,
) -> Result<serde_json::Value, String> {
    let url = format!("/api/v1/detections/{}/review", encode_uri_component_pure(detection_id));
    let response = Request::patch(&url)
        .header("Content-Type", "application/json")
        .body(payload.to_string())
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if !response.ok() {
        return Err(http_failure_text(response).await);
    }
    response.json::<serde_json::Value>().await.map_err(|error| error.to_string())
}
