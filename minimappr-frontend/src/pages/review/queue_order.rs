//! Which call comes next.

use crate::state::ReviewState;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallProgress {
    Waiting,
    /// Put off on this page; nothing was sent for it.
    Skipped,
    Decided(ReviewState),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NextStep {
    Open(usize),
    /// What follows in the queue is not loaded yet, and comes before what was passed over.
    LoadMore,
    Finished,
}

/// The first waiting call after `current` (`None`: a call that is not in the list), then
/// those not loaded, then the ones passed over on the way.
pub fn next_step(progress: &[CallProgress], current: Option<usize>, has_more_to_load: bool) -> NextStep {
    let start = current.map_or(0, |current| (current + 1).min(progress.len()));
    let is_waiting = |index: &usize| progress[*index] == CallProgress::Waiting;
    if let Some(index) = (start..progress.len()).find(is_waiting) {
        return NextStep::Open(index);
    }
    if has_more_to_load {
        return NextStep::LoadMore;
    }
    (0..start).filter(|index| Some(*index) != current).find(is_waiting).map_or(NextStep::Finished, NextStep::Open)
}

/// The newer of what the list and what the drafts store say of a stored decision.
/// `stored`: its state and time in the store.
pub fn call_progress(
    listed_review_updated_ns: Option<i64>,
    stored: Option<(ReviewState, Option<i64>)>,
    is_skipped: bool,
) -> CallProgress {
    match stored {
        // The list holds only calls without a decision, so a newer list entry means it was taken back.
        Some((state @ (ReviewState::Confirmed | ReviewState::Rejected), stored_updated_ns))
            if stored_updated_ns >= listed_review_updated_ns =>
        {
            CallProgress::Decided(state)
        }
        _ if is_skipped => CallProgress::Skipped,
        _ => CallProgress::Waiting,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CallProgress::{Decided, Skipped, Waiting};

    const DONE: CallProgress = Decided(ReviewState::Confirmed);

    #[test]
    fn the_next_waiting_call_is_opened_and_decided_or_skipped_ones_are_passed() {
        assert_eq!(next_step(&[DONE, Skipped, DONE, Waiting], Some(0), true), NextStep::Open(3));
        assert_eq!(next_step(&[Waiting, Waiting], None, false), NextStep::Open(0));
    }

    #[test]
    fn what_is_not_loaded_comes_before_what_was_passed_over() {
        let progress = [Waiting, DONE, Skipped];
        assert_eq!(next_step(&progress, Some(1), true), NextStep::LoadMore);
        assert_eq!(next_step(&progress, Some(1), false), NextStep::Open(0));
    }

    #[test]
    fn it_ends_when_only_skipped_or_decided_calls_are_left() {
        assert_eq!(next_step(&[Skipped, DONE], Some(1), false), NextStep::Finished);
        assert_eq!(next_step(&[], None, false), NextStep::Finished);
        // The call being left does not come up again by itself.
        assert_eq!(next_step(&[Waiting], Some(0), false), NextStep::Finished);
    }

    #[test]
    fn a_decision_taken_back_elsewhere_makes_the_call_wait_again() {
        let confirmed_at = |updated_ns| Some((ReviewState::Confirmed, Some(updated_ns)));
        assert_eq!(call_progress(None, confirmed_at(5), true), DONE);
        assert_eq!(call_progress(Some(9), confirmed_at(5), false), Waiting);
        assert_eq!(call_progress(None, Some((ReviewState::Unreviewed, None)), true), Skipped);
        assert_eq!(call_progress(None, None, false), Waiting);
    }
}
