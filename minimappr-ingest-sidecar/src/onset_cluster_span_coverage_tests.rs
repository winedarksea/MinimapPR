//! Tests for `onset_cluster_span_coverage`: the Python span-wait mirror
//! (`OnsetSrpLocalizationStage._await_span`).

use super::*;

const NS: i128 = 1_000_000_000;
const MS: u128 = 1_000_000;

fn range(start_ns: i128, end_ns: i128) -> Option<ChannelTimeRange> {
    Some(ChannelTimeRange { start_ns, end_ns })
}

const BUDGET: OnsetSpanWaitBudget = OnsetSpanWaitBudget {
    stall_budget_ns: 3_000 * MS,
    total_cap_ns: 15_000 * MS,
};

fn decide(
    ranges: &[Option<ChannelTimeRange>],
    tracker: &SpanActivityTracker,
    waited: u128,
    now: u128,
) -> OnsetSpanCoverageDecision {
    decide_onset_span_coverage(ranges, 0, NS, tracker, BUDGET, waited, now)
}

#[test]
fn every_channel_covering_is_ready_at_once() {
    let ranges = [range(-NS, NS), range(-NS, 2 * NS)];
    let mut tracker = SpanActivityTracker::default();
    tracker.observe(&ranges, 0);
    assert_eq!(
        decide(&ranges, &tracker, 0, 0),
        OnsetSpanCoverageDecision::Ready {
            covered_channel_positions: vec![0, 1],
            stop_reason: ONSET_SPAN_STOP_ALL_COVERED
        }
    );
}

#[test]
fn advancing_channel_is_waited_for_then_released_after_stall_budget() {
    let mut tracker = SpanActivityTracker::default();
    let lagging = [range(-NS, NS), range(-NS, NS / 2)];
    tracker.observe(&lagging, 0);
    // First seen counts as just advanced.
    assert_eq!(
        decide(&lagging, &tracker, 0, 0),
        OnsetSpanCoverageDecision::Wait
    );
    tracker.observe(&lagging, 2_999 * MS);
    assert_eq!(
        decide(&lagging, &tracker, 2_999 * MS, 2_999 * MS),
        OnsetSpanCoverageDecision::Wait
    );
    tracker.observe(&lagging, 3_000 * MS);
    assert_eq!(
        decide(&lagging, &tracker, 3_000 * MS, 3_000 * MS),
        OnsetSpanCoverageDecision::Ready {
            covered_channel_positions: vec![0],
            stop_reason: ONSET_SPAN_STOP_STALLED
        }
    );
}

#[test]
fn channel_starting_after_span_start_is_never_waited_for() {
    let ranges = [range(-NS, NS), range(NS / 10, NS / 2), None];
    let mut tracker = SpanActivityTracker::default();
    tracker.observe(&ranges, 0);
    assert_eq!(
        decide(&ranges, &tracker, 0, 0),
        OnsetSpanCoverageDecision::Ready {
            covered_channel_positions: vec![0],
            stop_reason: ONSET_SPAN_STOP_STALLED
        }
    );
}

#[test]
fn total_cap_and_unreachable_deficit_release() {
    let ranges = [range(-NS, NS), range(-NS, NS / 2)];
    let mut tracker = SpanActivityTracker::default();
    tracker.observe(&ranges, 0);
    let ready_at_cap = decide(&ranges, &tracker, 15_000 * MS, 0);
    assert!(
        matches!(ready_at_cap, OnsetSpanCoverageDecision::Ready { stop_reason, .. } if stop_reason == ONSET_SPAN_STOP_TOTAL_CAP)
    );
    // Half a second of audio missing with only 0.4 s of cap left.
    let hopeless = decide(&ranges, &tracker, 14_600 * MS, 0);
    assert!(
        matches!(hopeless, OnsetSpanCoverageDecision::Ready { stop_reason, .. } if stop_reason == ONSET_SPAN_STOP_STALLED)
    );
}

#[test]
fn span_older_than_every_buffer_is_released_empty() {
    let ranges = [range(2 * NS, 3 * NS)];
    let mut tracker = SpanActivityTracker::default();
    tracker.observe(&ranges, 0);
    assert_eq!(
        decide(&ranges, &tracker, 0, 0),
        OnsetSpanCoverageDecision::Ready {
            covered_channel_positions: vec![],
            stop_reason: ONSET_SPAN_STOP_SPAN_OLDER_THAN_BUFFER
        }
    );
}
