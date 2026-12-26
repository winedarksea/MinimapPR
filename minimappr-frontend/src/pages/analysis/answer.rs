//! Loads the answer to the filters now in the address.

use crate::api::{send_within, Answer, ANALYSIS_REQUEST_TIMEOUT_MS};
use crate::pages::analysis::current_request::CurrentRequest;
use gloo_net::http::Request;
use leptos::prelude::*;
use serde::de::DeserializeOwned;
use serde::Deserialize;

#[derive(Clone, Debug, PartialEq)]
pub enum AnalysisAnswer<T> {
    Loading,
    Failed(String),
    Loaded(T),
}

impl<T> AnalysisAnswer<T> {
    pub fn failure_text(&self) -> String {
        match self {
            Self::Failed(reason) => reason.clone(),
            Self::Loading | Self::Loaded(_) => String::new(),
        }
    }
}

/// Why there is no answer. `status` is absent when the server did not reply.
#[derive(Clone, Debug, PartialEq)]
pub struct LoadFailure {
    pub status: Option<u16>,
    pub reason: String,
}

#[derive(Deserialize)]
struct Refusal {
    detail: String,
}

/// Asks again whenever `request_address` changes (`None`: nothing to ask). The
/// old answer goes at once, and a request still running is aborted: either would
/// stand under filters it does not answer.
pub fn load_analysis_answer<T>(request_address: Memo<Option<String>>) -> RwSignal<AnalysisAnswer<T>>
where
    T: DeserializeOwned + Clone + Send + Sync + 'static,
{
    let answer = RwSignal::new(AnalysisAnswer::Loading);
    let request = CurrentRequest::new();
    Effect::new(move |_| {
        let Some(address) = request_address.get() else { return request.abort() };
        answer.set(AnalysisAnswer::Loading);
        request.replace_with(async move {
            let loaded = match fetch_analysis_answer::<T>(&address).await {
                Ok(value) => AnalysisAnswer::Loaded(value),
                Err(failure) => AnalysisAnswer::Failed(failure.reason),
            };
            // `None` as well when the page was left meanwhile.
            if request_address.try_get_untracked().flatten().as_deref() == Some(address.as_str()) {
                answer.set(loaded);
            }
        });
    });
    answer
}

pub async fn fetch_analysis_answer<T: DeserializeOwned>(address: &str) -> Result<T, LoadFailure> {
    let answer = send_within(ANALYSIS_REQUEST_TIMEOUT_MS, Request::get(address), None)
        .await
        .map_err(|reason| LoadFailure { status: None, reason: format!("Could not load: {reason}") })?;
    let status = Some(answer.status);
    if !answer.is_ok() {
        return Err(LoadFailure { status, reason: refusal_text(&answer) });
    }
    serde_json::from_str(&answer.body)
        .map_err(|error| LoadFailure { status, reason: format!("Unreadable answer: {error}") })
}

fn refusal_text(answer: &Answer) -> String {
    let status = answer.status;
    match serde_json::from_str::<Refusal>(&answer.body) {
        Ok(refusal) => format!("{} (HTTP {status})", refusal.detail),
        Err(_) => format!("Could not load (HTTP {status})"),
    }
}
