//! Clock pair weights of one SRP solve (C3, `localization_clock_pair_weighting_enabled`).
//!
//! Without them every admitted pair counts equally in the SRP grid sum and the
//! reference fit, so a node rejoining after a timestamp step (or one with a
//! weak clock) pulls the fix as hard as a GPS-locked array although only its
//! published covariance widens. With them each cross-node pair is weighted by
//! `minimappr_core::clock_pair_weight` from the two nodes' clock 1-sigma in the
//! solve's clock snapshot (class default, holdover error, measured residual,
//! step penalty: `NodeClockAssessment::timing_uncertainty_seconds`) against
//! one interpolated correlation sample.
//!
//! Same-node pairs always weigh 1: one ADC clock, no clock term. Cross-node
//! weights are divided by the best admitted cross-node pair's *nominal*
//! weight (both nodes at their clock class's default 1-sigma), so in a network
//! of steady, equal-class clocks every cross-node pair weighs exactly 1 and the
//! solve is bit-identical to the unweighted one, point nodes or arrays alike.
//! Only the excess over nominal (a step penalty, measured residual, holdover
//! error) and a weaker class than the network's best down-weight a pair.
//! Normalising by the best pair's *actual* weight instead would erase the
//! penalty whenever every cross-node pair shares the stepped node (two arrays:
//! all cross pairs equally penalised, divided back to 1); the raw weights would
//! make two NTP tetras intra-array only (cross weight ~3e-5 against 1), and
//! the Gauss-Newton refinement's absolute damping would then barely move the
//! cross-node terms. Python's solvers use absolute weights with a uniform
//! optimizer rescale (`optimizer_residual_scale`); see the contract doc.
//!
//! A weight is never 0 (the hook requires > 0): a clock pair weight that would
//! round to 0 in f32 is held at the smallest normal f32, so a sensor is only
//! ever removed from a solve by an explicit exclusion, never by underflow.

use minimappr_core::clock_pair_weight::{
    cross_node_clock_pair_weight, solver_reference_time_std_seconds,
};

use super::SolvePairAdmission;

/// Per buffer-channel pair weights, row-major over the layout's sensors.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct SolveClockPairWeights {
    sensor_count: usize,
    weights: Vec<f32>,
}

impl SolveClockPairWeights {
    /// The clock weight of `(sensor_index_a, sensor_index_b)`; 1.0 for a
    /// pair outside the layout (never admitted, so never asked in a solve).
    pub(crate) fn weight(&self, sensor_index_a: usize, sensor_index_b: usize) -> f32 {
        if sensor_index_a >= self.sensor_count || sensor_index_b >= self.sensor_count {
            return 1.0;
        }
        self.weights[sensor_index_a * self.sensor_count + sensor_index_b]
    }
}

impl SolvePairAdmission {
    /// The weight one solve gives `(sensor_index_a, sensor_index_b)`: joint
    /// window coverage, times the clock weight when `clock_pair_weights` is
    /// `Some`. With `None` it is the coverage weight itself, so the flag-off
    /// solve is bit-identical to the pre-C3 one.
    pub(crate) fn solve_pair_weight(
        &self,
        clock_pair_weights: Option<&SolveClockPairWeights>,
        sensor_index_a: usize,
        sensor_index_b: usize,
    ) -> f32 {
        let coverage_weight = self.pair_weight(sensor_index_a, sensor_index_b);
        match clock_pair_weights {
            Some(clock_weights) => coverage_weight * clock_weights.weight(sensor_index_a, sensor_index_b),
            None => coverage_weight,
        }
    }

    /// Clock pair weights over the solve's admitted pairs, or `None` when the
    /// flag is off (every clock weight 1.0, the pre-C3 solve).
    pub(crate) fn clock_pair_weights(
        &self,
        sample_rate_hz: u32,
        interpolation_factor: usize,
    ) -> Option<SolveClockPairWeights> {
        if !self.clock_pair_weighting_enabled {
            return None;
        }
        let reference_time_std_seconds =
            solver_reference_time_std_seconds(sample_rate_hz, interpolation_factor);
        let sensor_count = self.sensor_node_indices.len();
        let cross_node_weight = |node_sigmas: &[f64], sensor_index_a: usize, sensor_index_b: usize| {
            cross_node_clock_pair_weight(
                node_sigmas[self.sensor_node_indices[sensor_index_a]],
                node_sigmas[self.sensor_node_indices[sensor_index_b]],
                reference_time_std_seconds,
            )
        };
        let is_cross_node = |sensor_index_a: usize, sensor_index_b: usize| {
            self.sensor_node_indices[sensor_index_a] != self.sensor_node_indices[sensor_index_b]
        };
        let solve = &self.solve_sensor_indices;
        let best_nominal_cross_node_weight = solve
            .iter()
            .enumerate()
            .flat_map(|(left, &a)| solve[left + 1..].iter().map(move |&b| (a, b)))
            .filter(|&(a, b)| is_cross_node(a, b) && self.admits_pair(a, b))
            .map(|(a, b)| cross_node_weight(&self.node_nominal_uncertainty_seconds, a, b))
            .fold(0.0_f64, f64::max);
        let mut weights = vec![1.0_f32; sensor_count * sensor_count];
        if best_nominal_cross_node_weight > 0.0 {
            for sensor_index_a in 0..sensor_count {
                for sensor_index_b in 0..sensor_count {
                    if !is_cross_node(sensor_index_a, sensor_index_b) {
                        continue;
                    }
                    let relative_weight = cross_node_weight(
                        &self.node_timing_uncertainty_seconds,
                        sensor_index_a,
                        sensor_index_b,
                    ) / best_nominal_cross_node_weight;
                    weights[sensor_index_a * sensor_count + sensor_index_b] =
                        (relative_weight as f32).clamp(f32::MIN_POSITIVE, 1.0);
                }
            }
        }
        Some(SolveClockPairWeights {
            sensor_count,
            weights,
        })
    }
}

#[cfg(test)]
#[path = "dsp_solve_clock_pair_weights_tests.rs"]
mod dsp_solve_clock_pair_weights_tests;
