//! The calls that wait for a review. Which those are is decided by the server alone
//! (`storage/review_queue_scope.py`), so the list and its total agree.

use super::http_failure::http_failure_text;
use crate::url_encoding::encode_uri_component_pure;
use gloo_net::http::Request;
use serde::de::DeserializeOwned;
use serde::Deserialize;

const CALLS_PER_PAGE: u32 = 50;
const HTTP_NOT_FOUND: u16 = 404;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReviewQueueToggles {
    pub include_uncertain: bool,
    pub all_sounds: bool,
}

/// The limits behind the toggles, as the server applies them.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ReviewQueueScope {
    pub include_uncertain: bool,
    pub all_sounds: bool,
    pub recent_days: u32,
    pub normal_confidence: f64,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ReviewQueueCall {
    pub id: String,
    pub label: String,
    pub label_confidence: f64,
    pub timestamp_ns: i64,
    pub source_node_id: Option<String>,
    pub has_clip: bool,
    pub is_alert_linked: bool,
    pub review_updated_ns: Option<i64>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ReviewQueuePage {
    pub scope: ReviewQueueScope,
    /// The distinct calls over all pages.
    pub total: usize,
    pub calls: Vec<ReviewQueueCall>,
    pub next_cursor: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NotListedReason {
    Decided,
    NotRecent,
    AheadOfClock,
    Voice,
    Uncertain,
    NotABird,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ReviewQueueCallAnswer {
    pub scope: ReviewQueueScope,
    /// `None` for a voice.
    pub call: Option<ReviewQueueCall>,
    /// Empty: the queue lists it.
    pub not_listed_because: Vec<NotListedReason>,
}

fn toggle_parameters(toggles: ReviewQueueToggles) -> String {
    format!("include_uncertain={}&all_sounds={}", toggles.include_uncertain, toggles.all_sounds)
}

/// The first page without a `cursor`.
pub async fn get_review_queue_page(
    toggles: ReviewQueueToggles,
    cursor: Option<&str>,
) -> Result<ReviewQueuePage, String> {
    let cursor = cursor.map(|cursor| format!("&cursor={}", encode_uri_component_pure(cursor))).unwrap_or_default();
    let url = format!("/api/v1/review/queue?{}&limit={CALLS_PER_PAGE}{cursor}", toggle_parameters(toggles));
    get(&url).await?.ok_or_else(|| "the server does not know the review queue".to_string())
}

/// `None` when the call is no longer stored.
pub async fn get_review_queue_call(
    detection_id: &str,
    toggles: ReviewQueueToggles,
) -> Result<Option<ReviewQueueCallAnswer>, String> {
    let id = encode_uri_component_pure(detection_id);
    get(&format!("/api/v1/review/queue/calls/{id}?{}", toggle_parameters(toggles))).await
}

async fn get<T: DeserializeOwned>(url: &str) -> Result<Option<T>, String> {
    let response = Request::get(url).send().await.map_err(|error| error.to_string())?;
    if response.status() == HTTP_NOT_FOUND {
        return Ok(None);
    }
    if !response.ok() {
        return Err(http_failure_text(response).await);
    }
    response.json::<T>().await.map(Some).map_err(|error| format!("unreadable answer: {error}"))
}
