//! Why a clip did not play. An audio element only says "error", and the drawing
//! code only "HTTP 404", so the address is asked once more.

use crate::api::http_failure_text;
use gloo_net::http::Request;

const HTTP_NOT_FOUND: u16 = 404;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClipFailure {
    /// The server says that there is no such clip.
    Unavailable { reason: Option<String> },
    LoadFailed { reason: String },
    /// The browser wants a press on the page first.
    BlockedByBrowser,
}

impl ClipFailure {
    pub fn text(&self) -> String {
        match self {
            Self::Unavailable { reason: Some(reason) } => format!("Clip unavailable: {reason}"),
            Self::Unavailable { reason: None } => "Clip unavailable".to_string(),
            Self::LoadFailed { reason } => format!("The clip could not be loaded: {reason}"),
            Self::BlockedByBrowser => "The browser blocked the sound. Press Play again.".to_string(),
        }
    }
}

/// `None`: the clip arrives, so the fault is elsewhere.
pub async fn find_clip_failure(url: &str) -> Option<ClipFailure> {
    let response = match Request::get(url).send().await {
        Ok(response) => response,
        Err(error) => {
            log::warn!("{url}: {error}");
            return Some(ClipFailure::LoadFailed { reason: "no connection to the server".to_string() });
        }
    };
    let status = response.status();
    if response.ok() {
        return None;
    }
    Some(failure_of(status, http_failure_text(response).await))
}

/// `line` is "HTTP 404: reason", or only "HTTP 404".
fn failure_of(status: u16, line: String) -> ClipFailure {
    if status != HTTP_NOT_FOUND {
        return ClipFailure::LoadFailed { reason: line };
    }
    let reason = line.split_once(": ").map(|(_, reason)| reason.to_string());
    ClipFailure::Unavailable { reason }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_clip_and_a_fault_read_differently() {
        let text = |status, line: &str| failure_of(status, line.to_string()).text();
        assert_eq!(text(404, "HTTP 404: Snippet: gone"), "Clip unavailable: Snippet: gone");
        assert_eq!(text(404, "HTTP 404"), "Clip unavailable");
        assert_eq!(text(500, "HTTP 500: disk error"), "The clip could not be loaded: HTTP 500: disk error");
    }
}
