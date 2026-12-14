//! Lag search window for one GCC-PHAT microphone pair.
//!
//! A pair's true lag is at most `baseline / c` (metres over metres per second);
//! one extra sample covers the peak's sub-sample interpolation. A cross-node
//! pair also carries the offset between the two nodes' clocks, which moves the
//! measured lag past `baseline / c`: searching only the physical window would
//! clip a true peak to the window edge. The window therefore grows by
//! `clock_margin_sigma` times the pair's combined clock 1-sigma (root sum of
//! squares of the two clocks), capped at `clock_margin_max_seconds` so a
//! free-running or unknown clock cannot open seconds of sidelobes. Pairs on
//! one clock keep the physical window.
//!
//! Pass the result as the maximum lag to [`crate::gcc_phat`]. Matches the
//! reference Python implementation in the MinimapPR repository through shared
//! test vectors.

use crate::srp_phat::ChannelClockOffsets;

pub const DEFAULT_CROSS_NODE_CLOCK_MARGIN_SIGMA: f32 = 3.0;
/// Covers 3 sigma of two NTP-disciplined (2 ms) clocks with room; holds a
/// free-running (50 ms) clock to ~34 m of extra lag range.
pub const DEFAULT_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS: f32 = 0.1;

/// How far past `baseline / c` a cross-clock pair's lag search reaches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossNodeClockSearchMargin {
    pub clock_margin_sigma: f32,
    pub clock_margin_max_seconds: f32,
}

impl Default for CrossNodeClockSearchMargin {
    fn default() -> Self {
        Self {
            clock_margin_sigma: DEFAULT_CROSS_NODE_CLOCK_MARGIN_SIGMA,
            clock_margin_max_seconds: DEFAULT_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS,
        }
    }
}

impl CrossNodeClockSearchMargin {
    /// `min(sigma * uncertainty, cap)`; a non-finite or negative uncertainty is 0.
    pub fn margin_seconds(self, pair_clock_uncertainty_seconds: f32) -> f32 {
        let uncertainty_seconds = if pair_clock_uncertainty_seconds.is_finite() {
            pair_clock_uncertainty_seconds.max(0.0)
        } else {
            0.0
        };
        (self.clock_margin_sigma.max(0.0) * uncertainty_seconds)
            .min(self.clock_margin_max_seconds.max(0.0))
    }
}

/// A solve's per-channel-pair clock margins: the channels' clocks (if the
/// solve knows them) and the margin rule.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChannelPairClockMargins<'a> {
    pub clocks: Option<ChannelClockOffsets<'a>>,
    pub margin: CrossNodeClockSearchMargin,
}

impl ChannelPairClockMargins<'_> {
    /// The clock margin of channels `(ch_a, ch_b)`: 0 without clock offsets
    /// or when both channels share one clock (one node). A channel or clock
    /// index outside the tables also gets 0 (the physical window), the
    /// covariance term's reading of the same tables (`srp_phat_clock_covariance`).
    pub fn seconds(self, ch_a: usize, ch_b: usize) -> f32 {
        let Some(clocks) = self.clocks else {
            return 0.0;
        };
        let (Some(&clock_a), Some(&clock_b)) = (
            clocks.clock_index_by_channel.get(ch_a),
            clocks.clock_index_by_channel.get(ch_b),
        ) else {
            return 0.0;
        };
        if clock_a == clock_b {
            return 0.0;
        }
        let (Some(&std_a), Some(&std_b)) = (
            clocks.clock_offset_std_seconds.get(clock_a),
            clocks.clock_offset_std_seconds.get(clock_b),
        ) else {
            return 0.0;
        };
        self.margin.margin_seconds(std_a.hypot(std_b) as f32)
    }
}

#[cfg(test)]
#[path = "pair_search_window_tests.rs"]
mod pair_search_window_tests;
