//! Tests for `dsp_recent_event_solve_ledger`.

use super::*;

#[derive(Debug, PartialEq)]
struct TestSolve {
    window_center_time_ns: i128,
    solve_id: &'static str,
}

impl RecentEventSolveLedgerEntry for TestSolve {
    fn window_center_time_ns(&self) -> i128 {
        self.window_center_time_ns
    }
}

fn solve(window_center_time_ns: i128, solve_id: &'static str) -> TestSolve {
    TestSolve {
        window_center_time_ns,
        solve_id,
    }
}

#[test]
fn the_oldest_solve_is_evicted_beyond_capacity() {
    let mut ledger = RecentEventSolveLedger::default();
    for (center, id) in [(10, "a"), (20, "b"), (30, "c")] {
        ledger.record(solve(center, id), 2);
    }
    assert_eq!(ledger.len(), 2);
    assert!(ledger.entry_for_window(10).is_none());
    assert_eq!(ledger.entry_for_window(20).unwrap().solve_id, "b");
    assert_eq!(ledger.entry_for_window(30).unwrap().solve_id, "c");
}

#[test]
fn a_re_solve_of_the_same_window_replaces_its_entry_and_keeps_its_age() {
    let mut ledger = RecentEventSolveLedger::default();
    ledger.record(solve(10, "first"), 2);
    ledger.record(solve(20, "second"), 2);
    ledger.record(solve(10, "fuller"), 2);
    assert_eq!(ledger.len(), 2);
    assert_eq!(ledger.entry_for_window(10).unwrap().solve_id, "fuller");
    // Still the oldest: the next new event evicts it.
    ledger.record(solve(30, "third"), 2);
    assert!(ledger.entry_for_window(10).is_none());
    assert!(ledger.entry_for_window(20).is_some());
}

#[test]
fn a_span_picks_the_newest_solve_it_covers() {
    let mut ledger = RecentEventSolveLedger::default();
    for (center, id) in [(10, "a"), (20, "b"), (30, "c")] {
        ledger.record(solve(center, id), 16);
    }
    assert_eq!(ledger.newest_covered_by(&(0..=100)).unwrap().solve_id, "c");
    assert_eq!(ledger.newest_covered_by(&(5..=25)).unwrap().solve_id, "b");
    assert!(ledger.newest_covered_by(&(31..=100)).is_none());
}

#[test]
fn a_single_entry_ledger_remembers_only_the_latest_solve() {
    // Capacity 1 is the behaviour before the ledger.
    let mut ledger = RecentEventSolveLedger::default();
    ledger.record(solve(10, "a"), 1);
    ledger.record(solve(20, "b"), 1);
    assert_eq!(ledger.len(), 1);
    assert_eq!(ledger.newest_covered_by(&(0..=100)).unwrap().solve_id, "b");
}
