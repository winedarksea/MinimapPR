//! Bounded ledger of recent event solves on one dispatch gate (plan 1E).
//!
//! Replaces the single remembered event solve per gate in
//! `dsp_covered_event_solve.rs`: in a bird chorus several events trigger
//! between two survey renders, and an event classifier clip is cut seconds
//! after its event, by which time later events have solved. Keeping only the
//! latest solve meant a clip (or a render) could only ever bind to the newest
//! event. Entries are keyed by their solve window's centre time, the event's
//! identity on the packet timeline: a fuller re-solve of the same window (a
//! late cluster member now covers it) replaces the entry in place, so later
//! lookups repeat the fuller solve.
//!
//! Capacity is `localization_recent_event_solve_ledger_max_entries` (Settings
//! validate it >= 1); the oldest entry is evicted first.

use std::collections::VecDeque;
use std::ops::RangeInclusive;

/// What the ledger needs to know of an entry.
pub(crate) trait RecentEventSolveLedgerEntry {
    /// Packet-derived centre of the entry's solve window (its event identity).
    fn window_center_time_ns(&self) -> i128;
}

/// Recent event solves of one gate, oldest first.
pub(crate) struct RecentEventSolveLedger<Entry> {
    entries_oldest_first: VecDeque<Entry>,
}

impl<Entry> Default for RecentEventSolveLedger<Entry> {
    fn default() -> Self {
        Self {
            entries_oldest_first: VecDeque::new(),
        }
    }
}

impl<Entry: RecentEventSolveLedgerEntry> RecentEventSolveLedger<Entry> {
    /// Records `entry`; an entry for the same window is replaced in place
    /// (it keeps its age), otherwise the oldest entries beyond `max_entries`
    /// are evicted.
    pub(crate) fn record(&mut self, entry: Entry, max_entries: usize) {
        let window_center_time_ns = entry.window_center_time_ns();
        if let Some(existing) = self
            .entries_oldest_first
            .iter_mut()
            .find(|existing| existing.window_center_time_ns() == window_center_time_ns)
        {
            *existing = entry;
            return;
        }
        self.entries_oldest_first.push_back(entry);
        while self.entries_oldest_first.len() > max_entries {
            self.entries_oldest_first.pop_front();
        }
    }

    /// The newest entry whose window centre lies inside `span_ns`.
    pub(crate) fn newest_covered_by(&self, span_ns: &RangeInclusive<i128>) -> Option<&Entry> {
        self.entries_oldest_first
            .iter()
            .rev()
            .find(|entry| span_ns.contains(&entry.window_center_time_ns()))
    }

    /// The entry of the solve window centred at `window_center_time_ns`.
    pub(crate) fn entry_for_window(&self, window_center_time_ns: i128) -> Option<&Entry> {
        self.entries_oldest_first
            .iter()
            .find(|entry| entry.window_center_time_ns() == window_center_time_ns)
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries_oldest_first.len()
    }
}

#[cfg(test)]
#[path = "dsp_recent_event_solve_ledger_tests.rs"]
mod dsp_recent_event_solve_ledger_tests;
