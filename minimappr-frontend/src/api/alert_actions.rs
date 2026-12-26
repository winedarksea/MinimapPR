//! What a person does with an alert: its status, and the actions of
//! "Alert actions" in docs/effectors.md.

use super::http_failure::failure_line;
use crate::url_encoding::encode_uri_component_pure;
use futures::future::{select, Either};
use gloo_net::http::{Request, RequestBuilder};
use gloo_timers::future::TimeoutFuture;
use serde::Deserialize;

const REQUEST_TIMEOUT_MS: u32 = 10_000;
/// Longer than the server's own limits: 60 s to aim and 60 s for the photo.
const ACTION_TIMEOUT_MS: u32 = 150_000;
const MILLISECONDS_PER_SECOND: u32 = 1_000;

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct AimedAt {
    /// `live_track` | `where_heard` | `direction_heard`.
    pub basis: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub heard_from_node_id: Option<String>,
    #[serde(default)]
    pub bearing_deg: Option<f64>,
    #[serde(default)]
    pub heard_ns: Option<i64>,
}

/// One action for one target, as the server saw it when it was asked.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ActionOffer {
    pub action: String,
    pub destination: String,
    pub label: String,
    #[serde(default)]
    pub target_id: Option<String>,
    #[serde(default)]
    pub target_name: Option<String>,
    pub available: bool,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub aimed_at: Option<AimedAt>,
}

/// A row of `alert_actions`: a request and its outcome.
#[derive(Clone, Debug, Deserialize, PartialEq)]
pub struct ActionRecord {
    pub id: String,
    pub action: String,
    pub destination: String,
    #[serde(default)]
    pub target_id: Option<String>,
    #[serde(default)]
    pub requested_ns: Option<i64>,
    /// `COMPLETED` | `REJECTED` | `FAILED` | `UNFINISHED`.
    pub status: String,
    #[serde(default)]
    pub failure_class: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub result_refs: Vec<String>,
    /// Only in the history.
    #[serde(default)]
    pub running: bool,
    /// Only in the answer to a request. False: it happened, but could not be stored.
    #[serde(default = "stored_unless_said")]
    pub recorded: bool,
}

fn stored_unless_said() -> bool {
    true
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct AlertActions {
    pub actions: Vec<ActionOffer>,
    /// Newest first.
    pub history: Vec<ActionRecord>,
}

/// Why a change was not made, or not known to be made.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestProblem {
    /// The server answered no.
    Refused(String),
    /// It may have been carried out.
    NoAnswer(String),
}

#[derive(Clone, Debug, PartialEq)]
pub enum ActionAnswer {
    Recorded(ActionRecord),
    /// Refused before anything was tried.
    NotAccepted(String),
    Unknown(String),
}

struct Answer {
    status: u16,
    body: String,
}

impl Answer {
    fn is_ok(&self) -> bool {
        (200..300).contains(&self.status)
    }

    fn failure_text(&self) -> String {
        failure_line(self.status, &self.body)
    }
}

/// The answer, or in words why there is none.
async fn send_within(limit_ms: u32, request: RequestBuilder, json_body: Option<String>) -> Result<Answer, String> {
    let abort = web_sys::AbortController::new().map_err(|error| format!("{error:?}"))?;
    let request = request.abort_signal(Some(&abort.signal()));
    let request = match json_body {
        Some(body) => request.header("Content-Type", "application/json").body(body),
        None => request.build(),
    }
    .map_err(|error| error.to_string())?;
    let answer = Box::pin(async {
        let response = request.send().await.map_err(|error| {
            log::warn!("{error}");
            "no connection to the server".to_string()
        })?;
        let status = response.status();
        let body = response.text().await.map_err(|error| format!("answer cut off: {error}"))?;
        Ok(Answer { status, body })
    });
    match select(answer, TimeoutFuture::new(limit_ms)).await {
        Either::Left((outcome, _)) => outcome,
        Either::Right(((), _)) => {
            abort.abort();
            Err(format!("no answer within {} s", limit_ms / MILLISECONDS_PER_SECOND))
        }
    }
}

fn alert_url(alert_id: &str) -> String {
    format!("/api/v1/alerts/{}", encode_uri_component_pure(alert_id))
}

pub async fn get_alert_actions(alert_id: &str) -> Result<AlertActions, String> {
    let request = Request::get(&format!("{}/actions", alert_url(alert_id)));
    let answer = send_within(REQUEST_TIMEOUT_MS, request, None).await?;
    if !answer.is_ok() {
        return Err(answer.failure_text());
    }
    serde_json::from_str(&answer.body).map_err(|error| format!("unreadable answer: {error}"))
}

/// Carries the action out. The answer comes when it has ended, for a camera often after 4 to 8 s.
pub async fn run_alert_action(alert_id: &str, action: &str, target_id: Option<&str>) -> ActionAnswer {
    let body = serde_json::json!({ "action": action, "target_id": target_id }).to_string();
    let request = Request::post(&format!("{}/actions", alert_url(alert_id)));
    match send_within(ACTION_TIMEOUT_MS, request, Some(body)).await {
        Ok(answer) => read_action_answer(&answer),
        Err(reason) => ActionAnswer::Unknown(reason),
    }
}

fn read_action_answer(answer: &Answer) -> ActionAnswer {
    if let Ok(record) = serde_json::from_str::<ActionRecord>(&answer.body) {
        return ActionAnswer::Recorded(record);
    }
    if (400..500).contains(&answer.status) {
        ActionAnswer::NotAccepted(answer.failure_text())
    } else {
        // A server or proxy fault can come after the camera turned.
        ActionAnswer::Unknown(answer.failure_text())
    }
}

/// `note` is kept with the alert.
pub async fn patch_alert_status(alert_id: &str, status: &str, note: Option<&str>) -> Result<(), RequestProblem> {
    let note = note.map(|note| format!("&reason={}", encode_uri_component_pure(note))).unwrap_or_default();
    let url = format!("{}?status={}{note}", alert_url(alert_id), encode_uri_component_pure(status));
    let answer =
        send_within(REQUEST_TIMEOUT_MS, Request::patch(&url), None).await.map_err(RequestProblem::NoAnswer)?;
    if answer.is_ok() {
        Ok(())
    } else {
        Err(RequestProblem::Refused(answer.failure_text()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(status: u16, body: &str) -> ActionAnswer {
        read_action_answer(&Answer { status, body: body.to_string() })
    }

    #[test]
    fn only_an_answer_with_an_outcome_tells_how_it_went() {
        let refused = r#"{"id":"act-1","alert_id":"a","action":"point_camera","destination":"camera","target_id":"cam-1",
            "requested_ns":1766700000000000001,"finished_ns":1,"status":"REJECTED","execution_id":null,
            "failure_class":"stopped","detail":null,"result_refs":[],"aimed_at":null,"reason":"r","recorded":false}"#;
        let ActionAnswer::Recorded(record) = read(409, refused) else { panic!("an outcome") };
        assert_eq!(record.requested_ns, Some(1_766_700_000_000_000_001));
        assert!(!record.recorded && !record.running);
        assert_eq!(read(404, r#"{"detail":"Alert not found"}"#), ActionAnswer::NotAccepted("HTTP 404: Alert not found".into()));
        assert_eq!(read(502, "<html>"), ActionAnswer::Unknown("HTTP 502".into()));
        assert!(matches!(read(200, "{}"), ActionAnswer::Unknown(_)));
    }
}
