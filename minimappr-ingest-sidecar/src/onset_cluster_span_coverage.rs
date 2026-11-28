//! Span coverage decision for an onset analysis window: the Rust mirror of
//! Python `await_sensor_span_coverage` as the onset stage calls it
//! (`minimappr/core/sensor_span_coverage_wait.py`; fresh tracker per wait, no
//! required count). Pure: the caller polls it at batch boundaries instead of
//! sleeping, so the ingest hot path never blocks.
//!
//! Contract (same as Python):
//! - covered = buffer start <= span start and buffer end >= span end;
//! - an uncovered channel is worth waiting for while its start is at or
//!   before the span start, its audio deficit fits in the remaining cap, and
//!   its end advanced within the stall budget (a channel first seen counts as
//!   just advanced);
//! - stop when all are covered, when the span already fell out of the oldest
//!   buffer, at the total cap, or when nothing uncovered is worth waiting for.

pub(crate) const ONSET_SPAN_STOP_ALL_COVERED: &str = "all_covered";
pub(crate) const ONSET_SPAN_STOP_STALLED: &str = "stalled";
pub(crate) const ONSET_SPAN_STOP_TOTAL_CAP: &str = "total_cap";
pub(crate) const ONSET_SPAN_STOP_SPAN_OLDER_THAN_BUFFER: &str = "span_older_than_buffer";

/// One channel's buffered time range; `None` = nothing buffered yet
/// (Python's `present: False`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ChannelTimeRange {
    pub(crate) start_ns: i128,
    pub(crate) end_ns: i128,
}

/// Per-window memory of when each channel's end last advanced (Python's
/// `SensorStreamActivityTracker`, created fresh for each wait).
#[derive(Clone, Debug, Default)]
pub(crate) struct SpanActivityTracker {
    last_end_ns_by_channel: Vec<Option<i128>>,
    last_advance_ns_by_channel: Vec<Option<u128>>,
}

impl SpanActivityTracker {
    pub(crate) fn observe(&mut self, ranges: &[Option<ChannelTimeRange>], now_ns: u128) {
        if self.last_end_ns_by_channel.len() < ranges.len() {
            self.last_end_ns_by_channel.resize(ranges.len(), None);
            self.last_advance_ns_by_channel.resize(ranges.len(), None);
        }
        for (index, range) in ranges.iter().enumerate() {
            let Some(range) = range else { continue };
            if self.last_end_ns_by_channel[index].is_none_or(|previous| range.end_ns > previous) {
                self.last_advance_ns_by_channel[index] = Some(now_ns);
            }
            self.last_end_ns_by_channel[index] = Some(range.end_ns);
        }
    }

    fn ns_since_advance(&self, index: usize, now_ns: u128) -> Option<u128> {
        self.last_advance_ns_by_channel
            .get(index)
            .copied()
            .flatten()
            .map(|last| now_ns.saturating_sub(last))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OnsetSpanWaitBudget {
    pub(crate) stall_budget_ns: u128,
    pub(crate) total_cap_ns: u128,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum OnsetSpanCoverageDecision {
    Wait,
    /// Indices (into the ranges slice) of the channels that cover the span.
    Ready {
        covered_channel_positions: Vec<usize>,
        stop_reason: &'static str,
    },
}

/// Decide one poll. `ranges[i]` is the i-th candidate channel; the tracker
/// must already have observed `ranges` at `now_ns`.
pub(crate) fn decide_onset_span_coverage(
    ranges: &[Option<ChannelTimeRange>],
    span_start_ns: i128,
    span_end_ns: i128,
    tracker: &SpanActivityTracker,
    budget: OnsetSpanWaitBudget,
    waited_ns: u128,
    now_ns: u128,
) -> OnsetSpanCoverageDecision {
    let remaining_cap_ns = budget.total_cap_ns as i128 - waited_ns as i128;
    let mut covered_channel_positions = Vec::new();
    let mut any_worth_waiting_for = false;
    let mut oldest_start_ns: Option<i128> = None;
    for (position, range) in ranges.iter().enumerate() {
        let Some(range) = range else { continue };
        oldest_start_ns =
            Some(oldest_start_ns.map_or(range.start_ns, |oldest| oldest.min(range.start_ns)));
        if range.start_ns <= span_start_ns && range.end_ns >= span_end_ns {
            covered_channel_positions.push(position);
        } else if range.start_ns <= span_start_ns {
            // Live audio arrives at most ~real time: a deficit larger than
            // the remaining cap can never be made up in time.
            let can_catch_up = span_end_ns - range.end_ns <= remaining_cap_ns;
            let recently_advanced = tracker
                .ns_since_advance(position, now_ns)
                .is_some_and(|since| since < budget.stall_budget_ns);
            any_worth_waiting_for |= can_catch_up && recently_advanced;
        }
    }
    let ready = |covered_channel_positions, stop_reason| OnsetSpanCoverageDecision::Ready {
        covered_channel_positions,
        stop_reason,
    };
    if covered_channel_positions.len() == ranges.len() {
        return ready(covered_channel_positions, ONSET_SPAN_STOP_ALL_COVERED);
    }
    if oldest_start_ns.is_some_and(|oldest| span_end_ns < oldest) {
        return ready(Vec::new(), ONSET_SPAN_STOP_SPAN_OLDER_THAN_BUFFER);
    }
    if waited_ns >= budget.total_cap_ns {
        return ready(covered_channel_positions, ONSET_SPAN_STOP_TOTAL_CAP);
    }
    if !any_worth_waiting_for {
        return ready(covered_channel_positions, ONSET_SPAN_STOP_STALLED);
    }
    OnsetSpanCoverageDecision::Wait
}

#[cfg(test)]
#[path = "onset_cluster_span_coverage_tests.rs"]
mod onset_cluster_span_coverage_tests;
