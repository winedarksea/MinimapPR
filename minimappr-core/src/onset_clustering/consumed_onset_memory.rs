//! Consumed-onset memory (plan package 1A): onsets already localized in one
//! analysis window are remembered for `onset_dedupe_ttl_seconds`, so the next
//! overlapping window on the same buffer does not report the same bird again.
//!
//! Intended contract (pre-declared by 0A; 1A implements): a sans-IO, per-buffer
//! memory of consumed onset times (absolute ns, per template node) with TTL
//! expiry, used serially per buffer by the sidecar
//! (`dsp_onset_cluster_window.rs`). Mirrors the Python reference
//! `minimappr/core/onset_srp_localization_stage.py:68-88`; parity fixture
//! `tests/fixtures/consumed_onset_memory_cases.json`.

#[cfg(test)]
#[path = "consumed_onset_memory_tests.rs"]
mod consumed_onset_memory_tests;
