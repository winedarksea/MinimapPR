//! Bounded ledger of recent event solves per dispatch gate (plan package 1E;
//! pre-declared by 0A).
//!
//! Intended contract: replaces the single remembered `RecentEventTriggerSolve`
//! per buffer in `dsp_covered_event_solve.rs` with up to
//! `config.detector_families.localization_recent_event_solve_ledger_max_entries`
//! solves (oldest evicted), so a render covering several events in a bird
//! chorus can repeat each event's solve instead of only the latest. Internal
//! to `dsp_covered_event_solve.rs`; no hot-file call site is needed.

#[cfg(test)]
#[path = "dsp_recent_event_solve_ledger_tests.rs"]
mod dsp_recent_event_solve_ledger_tests;
