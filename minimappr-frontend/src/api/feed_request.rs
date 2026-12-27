//! One request of a polled feed: it always ends, and never runs twice at a time.

use super::live_feed_settings::FEED_REQUEST_TIMEOUT_MS;
use crate::state::PolledFeed;
use futures::future::{select, Either};
use gloo_net::http::Request;
use gloo_timers::future::TimeoutFuture;
use std::cell::RefCell;
use std::collections::HashMap;

/// The body of a successful answer. A request without an answer in time is
/// aborted: a feed that waits for ever would look current for ever.
pub(super) async fn fetch_feed_text(url: &str) -> Result<String, String> {
    let abort = web_sys::AbortController::new().map_err(|error| format!("{error:?}"))?;
    let abort_signal = abort.signal();
    let answer = Box::pin(async {
        let response = Request::get(url).abort_signal(Some(&abort_signal)).send().await.map_err(|error| {
            log::warn!("{url}: {error}");
            "no connection to the server".to_string()
        })?;
        if !response.ok() {
            return Err(format!("HTTP {}", response.status()));
        }
        response.text().await.map_err(|error| format!("answer cut off: {error}"))
    });
    let first_to_end = select(answer, TimeoutFuture::new(FEED_REQUEST_TIMEOUT_MS)).await;
    match first_to_end {
        Either::Left((outcome, _)) => outcome,
        Either::Right(((), _)) => {
            abort.abort();
            Err(format!("no answer within {} s", FEED_REQUEST_TIMEOUT_MS / 1_000))
        }
    }
}

/// Two requests of one feed could answer in the wrong order and show the older data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum RequestGate {
    #[default]
    Idle,
    Running,
    /// Something changed after the running request was sent, so its answer may lack it.
    RunningAndWantedAgain,
}

impl RequestGate {
    /// False while a request runs; that one is then followed by another.
    fn begin(&mut self) -> bool {
        let may_begin = *self == Self::Idle;
        *self = if may_begin { Self::Running } else { Self::RunningAndWantedAgain };
        may_begin
    }

    /// True when another request must follow at once.
    fn finish(&mut self) -> bool {
        let runs_again = *self == Self::RunningAndWantedAgain;
        *self = if runs_again { Self::Running } else { Self::Idle };
        runs_again
    }
}

thread_local! {
    static REQUEST_GATES: RefCell<HashMap<PolledFeed, RequestGate>> = RefCell::default();
}

fn with_gate(feed: PolledFeed, change: impl FnOnce(&mut RequestGate) -> bool) -> bool {
    REQUEST_GATES.with_borrow_mut(|gates| change(gates.entry(feed).or_default()))
}

pub(super) fn begin_request(feed: PolledFeed) -> bool {
    with_gate(feed, RequestGate::begin)
}

pub(super) fn finish_request(feed: PolledFeed) -> bool {
    with_gate(feed, RequestGate::finish)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_feed_has_one_request_at_a_time_and_a_change_meanwhile_asks_once_more() {
        assert!(begin_request(PolledFeed::Nodes));
        assert!(!begin_request(PolledFeed::Nodes));
        assert!(!begin_request(PolledFeed::Nodes));
        assert!(begin_request(PolledFeed::Overlays), "one feed does not hold back another");
        assert!(finish_request(PolledFeed::Nodes));
        assert!(!finish_request(PolledFeed::Nodes));
        assert!(begin_request(PolledFeed::Nodes));
    }
}
