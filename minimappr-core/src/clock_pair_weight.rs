//! Inverse-variance clock weight of one cross-node TDOA pair.
//!
//! A cross-node pair's lag carries both clocks' offsets: its timing variance
//! is the measurement's own (one interpolated correlation sample, the scale
//! every solver assumes) plus the two nodes' independent clock variances.
//! Relative to a clock-free pair, its weight is therefore
//! `1 / (1 + (hypot(sigma_a, sigma_b) / sigma_ref)^2)`. Python weights every
//! measured pair the same way (`core/pair_timing_uncertainty.py`:
//! `inverse_variance_pair_weight` at measurement quality 1), and
//! `tests/fixtures/clock_pair_weight_parity_cases.json` pins the two.
//!
//! A same-node pair shares one clock, so its clock weight is exactly 1.

/// One interpolated correlation sample (s): the timing noise of a pair with
/// no clock offset. Python `solver_reference_time_std_seconds`.
pub fn solver_reference_time_std_seconds(sample_rate_hz: u32, interpolation_factor: usize) -> f64 {
    let interpolated_rate_hz = f64::from(sample_rate_hz) * interpolation_factor.max(1) as f64;
    1.0 / interpolated_rate_hz.max(1.0)
}

/// Weight in `(0, 1]` of a pair whose two nodes' clocks have 1-sigma offsets
/// `node_a_sigma_seconds` and `node_b_sigma_seconds`.
pub fn cross_node_clock_pair_weight(
    node_a_sigma_seconds: f64,
    node_b_sigma_seconds: f64,
    reference_time_std_seconds: f64,
) -> f64 {
    let pair_sigma_seconds = node_a_sigma_seconds.hypot(node_b_sigma_seconds);
    let timing_variance_ratio = (pair_sigma_seconds / reference_time_std_seconds).powi(2);
    1.0 / (1.0 + timing_variance_ratio)
}

#[cfg(test)]
#[path = "clock_pair_weight_tests.rs"]
mod clock_pair_weight_tests;
