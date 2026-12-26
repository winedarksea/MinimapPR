//! Loading the one call a bird is linked to, by its id.

use super::http_failure::http_failure_text;
use crate::state::review_drafts::SavedReview;
use crate::state::Detection;
use crate::url_encoding::encode_uri_component_pure;
use gloo_net::http::Request;
use serde::Deserialize;

const HTTP_NOT_FOUND: u16 = 404;

#[derive(Clone, Debug, PartialEq)]
pub enum LinkedCallAnswer {
    Stored { call: Box<Detection>, saved_review: Box<SavedReview> },
    /// The server no longer has it (cleanup). Not the same as a failed load.
    Gone,
}

pub async fn get_linked_call(detection_id: &str) -> Result<LinkedCallAnswer, String> {
    let url = format!("/api/v1/detections/{}", encode_uri_component_pure(detection_id));
    let response = Request::get(&url).send().await.map_err(|error| error.to_string())?;
    if response.status() == HTTP_NOT_FOUND {
        return Ok(LinkedCallAnswer::Gone);
    }
    if !response.ok() {
        return Err(http_failure_text(response).await);
    }
    let unreadable = |error: String| format!("unreadable answer: {error}");
    let record = response.json::<serde_json::Value>().await.map_err(|error| unreadable(error.to_string()))?;
    let saved_review = SavedReview::deserialize(&record).map_err(|error| unreadable(error.to_string()))?;
    let call = Detection::deserialize(&record).map_err(|error| unreadable(error.to_string()))?;
    Ok(LinkedCallAnswer::Stored { call: Box::new(call), saved_review: Box::new(saved_review) })
}
