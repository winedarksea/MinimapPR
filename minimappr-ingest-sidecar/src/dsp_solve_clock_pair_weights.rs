//! Clock pair weights of one SRP solve (C3, `localization_clock_pair_weighting_enabled`).
//!
//! Without them every admitted pair counts equally in the SRP grid sum and the
//! reference fit, so a node rejoining after a timestamp step (or one with a
//! weak clock) pulls the fix as hard as a GPS-locked array although only its
//! published covariance widens. With them each cross-node pair is weighted by
//! `minimappr_core::clock_pair_weight` from the two nodes' clock 1-sigma in the
//! solve's clock snapshot (class default, holdover error, measured residual,
//! step penalty: `NodeClockAssessment::timing_uncertainty_seconds`) against
//! one interpolated correlation sample; same-node pairs weigh 1.
//!
//! The weights are divided by the strongest admitted pair's, so the best pair
//! of every solve weighs exactly 1. A uniform factor changes neither the SRP
//! argmax nor the least-squares minimiser nor the covariance (residual scale
//! `sum(w e^2) / n` times `(J^T W J)^-1`), but the Gauss-Newton refinement's
//! damping is absolute: a point-only NTP network whose every raw weight is
//! ~1e-5 would otherwise never leave its grid point. A network of equal clocks
//! therefore solves bit-identically to the unweighted solve. Python's solvers
//! use absolute weights with a uniform optimizer rescale instead
//! (`optimizer_residual_scale`); the minimiser is the same.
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
        let raw_weight = |sensor_index_a: usize, sensor_index_b: usize| {
            let node_a = self.sensor_node_indices[sensor_index_a];
            let node_b = self.sensor_node_indices[sensor_index_b];
            if node_a == node_b {
                return 1.0;
            }
            cross_node_clock_pair_weight(
                self.node_timing_uncertainty_seconds[node_a],
                self.node_timing_uncertainty_seconds[node_b],
                reference_time_std_seconds,
            )
        };
        let solve = &self.solve_sensor_indices;
        let strongest_admitted_weight = solve
            .iter()
            .enumerate()
            .flat_map(|(left, &a)| solve[left + 1..].iter().map(move |&b| (a, b)))
            .filter(|&(a, b)| self.admits_pair(a, b))
            .map(|(a, b)| raw_weight(a, b))
            .fold(0.0_f64, f64::max);
        let mut weights = vec![1.0_f32; sensor_count * sensor_count];
        if strongest_admitted_weight > 0.0 {
            for sensor_index_a in 0..sensor_count {
                for sensor_index_b in 0..sensor_count {
                    let relative_weight =
                        raw_weight(sensor_index_a, sensor_index_b) / strongest_admitted_weight;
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
