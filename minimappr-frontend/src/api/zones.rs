//! Reading, saving and deleting zones, and what uses one.

use super::http_failure::http_failure_text;
use super::live_feed_settings::FEED_REQUEST_TIMEOUT_MS;
use super::zone_change::{ChangeProblem, ZoneChange};
use crate::state::ZoneSpec;
use crate::url_encoding::encode_uri_component_pure;
use futures::future::{select, Either};
use gloo_net::http::{Request, RequestBuilder, Response};
use gloo_timers::future::TimeoutFuture;
use serde::Deserialize;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SpeechCaptureInZone {
    Denied,
    Allowed,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SoundsDiscarded {
    All,
    Some,
    None,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct RuleUsingZone {
    pub id: String,
    pub enabled: bool,
}

/// `ZoneUsage` of `minimappr/api/zone_usage_routes.py`. No field has a default: an
/// answer without the cameras must not read as "no camera".
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ZoneUsage {
    pub no_go_node_ids: Vec<String>,
    pub speech_capture: Option<SpeechCaptureInZone>,
    pub rules: Vec<RuleUsingZone>,
    pub discards_sounds: SoundsDiscarded,
    pub has_sounds_reported_only_inside: bool,
}

fn zone_url(zone_id: &str) -> String {
    format!("/api/v1/zones/{}", encode_uri_component_pure(zone_id))
}

struct RequestFailure {
    /// One line for the reader.
    reason: String,
    /// The server refused it. Otherwise it may have been carried out: also behind a proxy's
    /// 502 or 504, and when only the answer was lost.
    is_refused: bool,
}

impl From<RequestFailure> for String {
    fn from(failure: RequestFailure) -> Self {
        failure.reason
    }
}

async fn send(request: RequestBuilder, body: Option<String>) -> Result<Response, RequestFailure> {
    let not_sent = |reason: String| RequestFailure { reason, is_refused: true };
    let unanswered = |reason: String| RequestFailure { reason, is_refused: false };
    let abort = web_sys::AbortController::new().map_err(|error| not_sent(format!("{error:?}")))?;
    let request = request.abort_signal(Some(&abort.signal()));
    let request = match body {
        Some(body) => request.header("Content-Type", "application/json").body(body),
        None => request.build(),
    }
    .map_err(|error| not_sent(error.to_string()))?;
    match select(Box::pin(request.send()), TimeoutFuture::new(FEED_REQUEST_TIMEOUT_MS)).await {
        Either::Left((Ok(response), _)) if response.ok() => Ok(response),
        Either::Left((Ok(response), _)) => {
            let is_refused = (400..500).contains(&response.status());
            Err(RequestFailure { reason: http_failure_text(response).await, is_refused })
        }
        Either::Left((Err(_), _)) => Err(unanswered("no connection to the server".to_string())),
        Either::Right(((), _)) => {
            abort.abort();
            Err(unanswered(format!("no answer from the server within {} s", FEED_REQUEST_TIMEOUT_MS / 1_000)))
        }
    }
}

async fn list_zones() -> Result<Vec<ZoneSpec>, String> {
    let answer = send(Request::get("/api/v1/zones"), None).await?;
    let text = answer.text().await.map_err(|error| format!("answer cut off: {error}"))?;
    serde_json::from_str(&text).map_err(|error| format!("unreadable answer: {error}"))
}

pub async fn get_zone_usage(zone_id: &str) -> Result<ZoneUsage, String> {
    let answer = send(Request::get(&format!("{}/usage", zone_url(zone_id))), None).await?;
    answer.json().await.map_err(|error| format!("unreadable answer: {error}"))
}

/// Puts the change onto the zone as it is stored now. Answers with the zone as saved.
/// `on_stored_zones` gets the list the change is put onto.
pub async fn save_zone_change(
    change: &ZoneChange,
    on_stored_zones: impl FnOnce(&[ZoneSpec]),
) -> Result<ZoneSpec, ChangeProblem> {
    let not_saved = |reason: String| ChangeProblem::NotSaved(format!("Not saved: {reason}"));
    let stored = list_zones().await.map_err(not_saved)?;
    on_stored_zones(&stored);
    let zone = change.applied_to(&stored)?;
    let body = serde_json::to_string(&zone).map_err(|error| not_saved(error.to_string()))?;
    send(Request::put(&zone_url(&zone.id)), Some(body)).await.map_err(|failure| {
        if failure.is_refused {
            return not_saved(failure.reason);
        }
        ChangeProblem::NotAnswered {
            reason: format!("It is not known whether this was saved: {}. Save again to make sure.", failure.reason),
            sent: Box::new(zone.clone()),
        }
    })?;
    Ok(zone)
}

/// The error is a whole sentence.
pub async fn delete_zone(zone_id: &str) -> Result<(), String> {
    match send(Request::delete(&zone_url(zone_id)), None).await {
        Ok(_) => Ok(()),
        Err(RequestFailure { reason, is_refused: true }) => Err(format!("Not deleted: {reason}")),
        Err(RequestFailure { reason, is_refused: false }) => Err(format!(
            "It is not known whether this was deleted: {reason}. If it stays in the list, delete it again."
        )),
    }
}
