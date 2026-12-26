//! Saving a person's review of one detection.

use super::http_failure::failure_line;
use crate::url_encoding::encode_uri_component_pure;
use gloo_net::http::Request;

const REVIEW_CHANGED_ELSEWHERE_CODE: &str = "review_changed_elsewhere";

#[derive(Clone, Debug, PartialEq)]
pub enum ReviewNotSaved {
    /// The stored review is not the one the form was opened with. Holds the current record.
    ChangedElsewhere(serde_json::Value),
    /// Refused, or no answer. Without an answer it may have been stored all the same.
    Failed(String),
}

pub async fn patch_detection_review(
    detection_id: &str,
    payload: serde_json::Value,
) -> Result<serde_json::Value, ReviewNotSaved> {
    let failed = |error: gloo_net::Error| ReviewNotSaved::Failed(error.to_string());
    let url = format!("/api/v1/detections/{}/review", encode_uri_component_pure(detection_id));
    let response = Request::patch(&url)
        .header("Content-Type", "application/json")
        .body(payload.to_string())
        .map_err(failed)?
        .send()
        .await
        .map_err(failed)?;
    if !response.ok() {
        let status = response.status();
        return Err(refusal(status, &response.text().await.unwrap_or_default()));
    }
    response.json::<serde_json::Value>().await.map_err(failed)
}

fn refusal(status: u16, body: &str) -> ReviewNotSaved {
    let current_record = serde_json::from_str::<serde_json::Value>(body).ok().and_then(|mut answer| {
        let detail = answer.get_mut("detail")?;
        (detail.get("code")? == REVIEW_CHANGED_ELSEWHERE_CODE).then(|| detail.get_mut("detection").map(|record| record.take()))?
    });
    match current_record {
        Some(record) => ReviewNotSaved::ChangedElsewhere(record),
        None => ReviewNotSaved::Failed(failure_line(status, body)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_named_conflict_carries_a_record() {
        let conflict = r#"{"detail":{"code":"review_changed_elsewhere","message":"m","detection":{"id":"a"}}}"#;
        assert_eq!(refusal(409, conflict), ReviewNotSaved::ChangedElsewhere(serde_json::json!({"id": "a"})));
        let no_clip = r#"{"detail":"Detection audio is unavailable"}"#;
        assert_eq!(refusal(409, no_clip), ReviewNotSaved::Failed("HTTP 409: Detection audio is unavailable".to_string()));
    }
}
