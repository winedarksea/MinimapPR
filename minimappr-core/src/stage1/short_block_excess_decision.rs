//! Short-block excess decision (plan package 2A, impulse family): the
//! loudest short block of a frame judged against the node floor, reported as
//! its own sub-decision (not OR'd invisibly into the frame decision), with the
//! warm-up seeding fix.
//!
//! Intended contract (pre-declared by 0A; 2A implements): a pure function /
//! small state over `noise_floor_relative_trigger` outputs returning whether
//! the short block fired and the onset offset inside the frame. Mirrored by
//! `minimappr/core/impulse_detector_family.py`; goldens in
//! `tests/fixtures/attribution_trigger_parity_goldens.npz`.

#[cfg(test)]
#[path = "short_block_excess_decision_tests.rs"]
mod short_block_excess_decision_tests;
