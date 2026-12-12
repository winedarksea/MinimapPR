//! Per-pair weights of an SRP-PHAT solve.
//!
//! A weight is a multiplicative inverse-variance factor on one channel pair:
//! it scales the pair's correlation in the SRP grid sum and its row in the
//! reference-TDOA fit and the covariance (`J^T W J`). The sidecar sets it from
//! the pair's joint window coverage (`localization_pair_coverage.rs`, the
//! linear rule of Python `localization_pair_coverage.py`); clock uncertainty
//! can multiply in through the same hook.
//!
//! Byte-identity contract: every weighted product multiplies the weight in
//! last (`(a * b) * w`) and every weighted mean divides by the summed weights,
//! so a solve whose weights are all exactly 1.0 performs the same float ops
//! as the unweighted solve.

/// Weight of channels `(ch_a, ch_b)` (buffer indices, `ch_a < ch_b`). Must be
/// finite and > 0; a pair that should not count is excluded by the
/// admitted-pair filter instead.
pub type ChannelPairWeight<'a> = &'a dyn Fn(usize, usize) -> f32;

/// The hook's weight for one pair; 1.0 without a hook.
pub(super) fn resolved_pair_weight(
    pair_weight: Option<ChannelPairWeight<'_>>,
    ch_a: usize,
    ch_b: usize,
) -> f32 {
    let Some(pair_weight) = pair_weight else {
        return 1.0;
    };
    let weight = pair_weight(ch_a, ch_b);
    debug_assert!(
        weight.is_finite() && weight > 0.0,
        "pair weight ({ch_a}, {ch_b}) must be finite and > 0, got {weight}"
    );
    weight
}

/// `sum(w e^2) / sum(w)`: with unit weights, `sum(e^2) / n` op for op.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct WeightedMeanSquare {
    weighted_squared_error: f32,
    weight_sum: f32,
}

impl WeightedMeanSquare {
    pub(super) fn add(&mut self, error: f32, weight: f32) {
        self.weighted_squared_error += error * error * weight;
        self.weight_sum += weight;
    }

    /// Infinity for no measurements (the unweighted solve's empty-set value).
    pub(super) fn value(self) -> f32 {
        if self.weight_sum == 0.0 {
            return f32::INFINITY;
        }
        self.weighted_squared_error / self.weight_sum
    }
}

#[cfg(test)]
#[path = "srp_phat_pair_weights_tests.rs"]
mod srp_phat_pair_weights_tests;
