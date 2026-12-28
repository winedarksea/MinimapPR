//! One line beside the retention times when the server does not delete old data as they say.

use crate::api::{send_within, Answer};
use gloo_net::http::Request;
use leptos::prelude::*;
use leptos::task::spawn_local;
use serde::Deserialize;
use std::collections::BTreeMap;

const REQUEST_TIMEOUT_MS: u32 = 15_000;
/// The server's name of the step that reads the operator's rules.
const POLICY_FILE_STEP: &str = "retention policy file";

#[derive(Deserialize)]
struct Diagnostics {
    #[serde(default)]
    housekeeping: Option<Housekeeping>,
}

#[derive(Deserialize)]
struct Housekeeping {
    steps: BTreeMap<String, CleanupStep>,
}

#[derive(Deserialize)]
struct CleanupStep {
    is_failing: bool,
    last_error: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
enum CleanupState {
    Working,
    Failing(String),
    Unknown(String),
}

impl CleanupState {
    fn of_answer(answer: Result<Answer, String>) -> Self {
        let could_not_check =
            |reason: String| Self::Unknown(format!("Could not check whether old data is being deleted: {reason}"));
        let answer = match answer {
            Ok(answer) if answer.is_ok() => answer,
            Ok(answer) => return could_not_check(answer.failure_text()),
            Err(reason) => return could_not_check(reason),
        };
        match serde_json::from_str::<Diagnostics>(&answer.body) {
            Ok(Diagnostics { housekeeping: Some(housekeeping) }) => Self::of_steps(&housekeeping.steps),
            Ok(_) => Self::Unknown(
                "Another server process deletes old data. Whether that works is only in its log.".to_string(),
            ),
            Err(error) => could_not_check(format!("unreadable answer ({error})")),
        }
    }

    fn of_steps(steps: &BTreeMap<String, CleanupStep>) -> Self {
        let error_of = |step: &CleanupStep| step.last_error.clone().unwrap_or_else(|| "no reason given".to_string());
        let mut sentences = Vec::new();
        if let Some(policy) = steps.get(POLICY_FILE_STEP).filter(|step| step.is_failing) {
            sentences.push(format!(
                "The retention policy file needs a repair: {}. Until then, detections with their audio and files, \
                 ended tracks, alerts and alert recordings are not deleted, so they take up more and more space. New \
                 ones are still saved. Your recordings, transcripts with their audio, and camera pictures are still \
                 deleted at their age.",
                error_of(policy)
            ));
        }
        let others: Vec<String> = steps
            .iter()
            .filter(|(name, step)| step.is_failing && name.as_str() != POLICY_FILE_STEP)
            .map(|(name, step)| format!("{name} ({})", error_of(step)))
            .collect();
        if !others.is_empty() {
            sentences.push(format!(
                "Some old data is not being deleted. The server tries again by itself: {}.",
                others.join(", ")
            ));
        }
        if sentences.is_empty() { Self::Working } else { Self::Failing(sentences.join(" ")) }
    }
}

#[component]
pub fn CleanupStateLine() -> impl IntoView {
    let state = RwSignal::new(CleanupState::Working);
    spawn_local(async move {
        let answer = send_within(REQUEST_TIMEOUT_MS, Request::get("/api/v1/system/diagnostics"), None).await;
        // The page may have been left meanwhile.
        let _ = state.try_set(CleanupState::of_answer(answer));
    });
    move || match state.get() {
        CleanupState::Working => None,
        CleanupState::Failing(text) => Some(view! { <p class="cleanup-state save-error" role="alert">{text}</p> }.into_any()),
        CleanupState::Unknown(text) => Some(view! { <p class="cleanup-state muted">{text}</p> }.into_any()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(status: u16, body: &str) -> CleanupState {
        CleanupState::of_answer(Ok(Answer { status, body: body.to_string() }))
    }

    #[test]
    fn only_a_checked_cleanup_counts_as_working() {
        let working = r#"{"housekeeping":{"steps":{"row retention":{"is_failing":false,"last_error":"old"}}}}"#;
        assert_eq!(state(200, working), CleanupState::Working);
        for (status, body) in [(503, ""), (200, "{}"), (200, r#"{"housekeeping":{}}"#), (200, "<html>")] {
            assert!(matches!(state(status, body), CleanupState::Unknown(_)), "{status} {body}");
        }
        assert!(matches!(CleanupState::of_answer(Err("offline".into())), CleanupState::Unknown(_)));
    }

    #[test]
    fn a_broken_policy_and_other_failures_are_both_said() {
        let failing = r#"{"housekeeping":{"steps":{
            "retention policy file":{"is_failing":true,"last_error":"line 1"},
            "row retention":{"is_failing":true,"last_error":null}}}}"#;
        let CleanupState::Failing(text) = state(200, failing) else { panic!("not failing") };
        assert!(text.contains("needs a repair: line 1.") && text.contains("row retention (no reason given)"), "{text}");
        assert_eq!(text.matches("retention policy file").count(), 1);
    }
}
