//! Reading one detection and saving a person's review of it. Both always end.

use super::http_failure::failure_line;
use super::limited_request::send_within;
use crate::url_encoding::encode_uri_component_pure;
use gloo_net::http::Request;

const REVIEW_CHANGED_ELSEWHERE_CODE: &str = "review_changed_elsewhere";
/// Long enough for a busy database and the copy of a training clip.
const SAVE_TIMEOUT_MS: u32 = 20_000;
const LOAD_TIMEOUT_MS: u32 = 20_000;

#[derive(Clone, Debug, PartialEq)]
pub enum ReviewNotSaved {
    /// The stored review is not the one the form was opened with. Holds the current record.
    ChangedElsewhere(serde_json::Value),
    /// The server answered with a failure.
    Failed(String),
    /// No answer that can be read: it may have been stored all the same.
    Unanswered(String),
}

pub async fn patch_detection_review(
    detection_id: &str,
    payload: serde_json::Value,
) -> Result<serde_json::Value, ReviewNotSaved> {
    let request = Request::patch(&format!("{}/review", record_address(detection_id)));
    let answer =
        send_within(SAVE_TIMEOUT_MS, request, Some(payload.to_string())).await.map_err(ReviewNotSaved::Unanswered)?;
    if !answer.is_ok() {
        return Err(refusal(answer.status, &answer.body));
    }
    serde_json::from_str(&answer.body)
        .map_err(|error| ReviewNotSaved::Unanswered(format!("the answer could not be read: {error}")))
}

/// The detection with its stored review.
pub async fn get_detection_record(detection_id: &str) -> Result<serde_json::Value, String> {
    let answer = send_within(LOAD_TIMEOUT_MS, Request::get(&record_address(detection_id)), None).await?;
    if !answer.is_ok() {
        return Err(answer.failure_text());
    }
    serde_json::from_str(&answer.body).map_err(|error| format!("parse: {error}"))
}

fn record_address(detection_id: &str) -> String {
    format!("/api/v1/detections/{}", encode_uri_component_pure(detection_id))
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
