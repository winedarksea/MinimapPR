//! One request that always ends: with an answer, or in words why there is none.

use super::http_failure::failure_line;
use super::page_id::{page_id, PAGE_HEADER};
use futures::future::{select, Either};
use gloo_net::http::RequestBuilder;
use gloo_timers::future::TimeoutFuture;

const MILLISECONDS_PER_SECOND: f64 = 1_000.0;

pub struct Answer {
    pub status: u16,
    pub body: String,
}

impl Answer {
    pub fn is_ok(&self) -> bool {
        (200..300).contains(&self.status)
    }

    pub fn failure_text(&self) -> String {
        failure_line(self.status, &self.body)
    }
}

/// Dropping a request only stops us from listening; the server would work on.
struct AbortOnDrop(web_sys::AbortController);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        // Without effect once the answer is complete.
        self.0.abort();
    }
}

/// Also ends the request when it is dropped before its answer. `Err`: no answer. The server may have carried the request out all the same.
pub async fn send_within(
    limit_ms: u32,
    request: RequestBuilder,
    json_body: Option<String>,
) -> Result<Answer, String> {
    let abort = AbortOnDrop(web_sys::AbortController::new().map_err(|error| format!("{error:?}"))?);
    let request = request.abort_signal(Some(&abort.0.signal())).header(PAGE_HEADER, &page_id());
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
        Either::Right(((), _)) => Err(format!("no answer within {} s", f64::from(limit_ms) / MILLISECONDS_PER_SECOND)),
    }
}
