//! The words of the Review page.

use crate::api::{NotListedReason, ReviewQueueScope};
use crate::event_text::percent_text;
use crate::state::review_drafts::ReviewDraftStatus;
use crate::state::ReviewState;

pub const VOICE_TEXT: &str = "This call is labelled as a voice. People's voices are not reviewed here.";

/// More are only counted.
const PASSED_OVER_CALLS_NAMED: usize = 3;

fn plural(count: usize, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

/// What the queue holds, in one sentence, from the limits the server applied.
pub fn scope_text(scope: &ReviewQueueScope) -> String {
    let sounds = if scope.all_sounds {
        "All sounds heard"
    } else {
        "Birds and other wildlife, and calls behind an alert, heard"
    };
    let score = if scope.include_uncertain {
        format!(", including those with an ID score below {}", percent_text(scope.normal_confidence))
    } else {
        format!(" with an ID score of at least {}", percent_text(scope.normal_confidence))
    };
    let days = plural(scope.recent_days as usize, "day", "days");
    format!("{sounds} in the last {days}{score}, without a decision so far. People's voices are not listed.")
}

/// `total` is the server's; the other two are of this visit.
pub fn total_text(total: usize, decided: usize, skipped: usize) -> String {
    let mut text = plural(total, "call", "calls");
    if decided > 0 {
        text.push_str(&format!(" · {decided} decided"));
    }
    if skipped > 0 {
        text.push_str(&format!(" · {skipped} skipped"));
    }
    text
}

pub fn finished_text(total: usize, skipped: usize) -> String {
    match (total, skipped) {
        (0, _) => "Nothing to review: no such call is waiting for a decision.".to_string(),
        (_, 0) => "All calls of this queue have a decision.".to_string(),
        (_, 1) => "1 skipped call is still without a decision.".to_string(),
        (_, skipped) => format!("{skipped} skipped calls are still without a decision."),
    }
}

/// Calls that were decided after the list was loaded; `None` when there were none.
pub fn passed_over_text(calls: &[(String, ReviewState)]) -> Option<String> {
    let named = |(label, decision): &(String, ReviewState)| format!("{label} ({})", decision.as_text().to_lowercase());
    match calls.len() {
        0 => None,
        1..=PASSED_OVER_CALLS_NAMED => {
            let names: Vec<String> = calls.iter().map(named).collect();
            Some(format!("Passed over, already decided meanwhile: {}.", names.join(", ")))
        }
        count => Some(format!("{count} calls were passed over; they were already decided meanwhile.")),
    }
}

pub fn has_decision_text(decision: ReviewState) -> String {
    format!("This call has a decision: {}.", decision.as_text().to_lowercase())
}

/// About a call that is no longer open.
pub fn not_saved_text(label: &str, status: &ReviewDraftStatus) -> String {
    match status {
        ReviewDraftStatus::SaveUnanswered { .. } => {
            format!("It is not known whether the review of {label} was saved. What you entered is kept.")
        }
        _ => format!("The review of {label} was not saved. What you entered is kept."),
    }
}

/// Why the open call has no row in the list.
pub fn not_listed_text(reasons: &[NotListedReason], scope: &ReviewQueueScope) -> String {
    let reason_text = |reason: &NotListedReason| match reason {
        NotListedReason::Decided => "it already has a decision".to_string(),
        NotListedReason::NotRecent => {
            format!("it was heard more than {} ago", plural(scope.recent_days as usize, "day", "days"))
        }
        NotListedReason::AheadOfClock => "its time is ahead of the server's clock".to_string(),
        NotListedReason::Voice => "it is labelled as a voice".to_string(),
        NotListedReason::Uncertain => format!("its ID score is below {}", percent_text(scope.normal_confidence)),
        NotListedReason::NotABird => "it is not an animal, and no alert is linked to it".to_string(),
    };
    match reasons {
        [] => "This call is waiting too, but not in the part of the list shown.".to_string(),
        reasons => {
            let reasons: Vec<String> = reasons.iter().map(reason_text).collect();
            format!("This call is not in the list: {}.", reasons.join("; "))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(include_uncertain: bool, all_sounds: bool) -> ReviewQueueScope {
        ReviewQueueScope { include_uncertain, all_sounds, recent_days: 7, normal_confidence: 0.4 }
    }

    #[test]
    fn the_scope_names_every_limit_that_applies() {
        assert_eq!(
            scope_text(&scope(false, false)),
            "Birds and other wildlife, and calls behind an alert, heard in the last 7 days with an ID score of at \
             least 40%, without a decision so far. People's voices are not listed."
        );
        assert_eq!(
            scope_text(&scope(true, true)),
            "All sounds heard in the last 7 days, including those with an ID score below 40%, without a decision so \
             far. People's voices are not listed."
        );
    }

    #[test]
    fn an_empty_queue_differs_from_a_finished_one() {
        assert!(finished_text(0, 0).starts_with("Nothing to review"));
        assert!(finished_text(3, 0).starts_with("All calls"));
        assert!(finished_text(3, 2).starts_with("2 skipped calls are"));
        assert_eq!(total_text(1, 0, 0), "1 call");
        assert_eq!(total_text(18, 2, 1), "18 calls · 2 decided · 1 skipped");
    }

    #[test]
    fn a_call_outside_the_list_says_why() {
        let reasons = [NotListedReason::Uncertain, NotListedReason::NotABird];
        assert_eq!(
            not_listed_text(&reasons, &scope(false, false)),
            "This call is not in the list: its ID score is below 40%; it is not an animal, and no alert is linked to it."
        );
        assert!(not_listed_text(&[], &scope(false, false)).contains("waiting too"));
        let ahead = not_listed_text(&[NotListedReason::AheadOfClock], &scope(false, false));
        assert!(ahead.contains("ahead of the server's clock") && !ahead.contains("ago"));
    }

    #[test]
    fn many_calls_passed_over_are_counted() {
        let call = ("Veery".to_string(), ReviewState::Rejected);
        assert_eq!(passed_over_text(&[]), None);
        assert!(passed_over_text(&[call.clone()]).unwrap().ends_with("Veery (rejected)."));
        assert!(passed_over_text(&vec![call; 4]).unwrap().starts_with("4 calls"));
    }
}
