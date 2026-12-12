//! 6-D constant-velocity Kalman filter (port of the server's
//! `KalmanTrackFilter`, `minimappr/core/track_filters.py`): the dynamics a
//! wildlife track runs when `tracking_mode_by_category` puts wildlife in
//! `continuous_motion`.
//!
//! State `[x, y, z, vx, vy, vz]`. Long coasts are bounded the server's way:
//! process-noise growth stops at `max_coast_process_seconds`, and past half
//! the velocity half-life the transition decays velocity toward zero instead
//! of extrapolating it. Not ported: two-point velocity initialisation
//! (`tracking_two_point_velocity_initialization_enabled`, default off; a fast
//! target option, not a wildlife one).

use std::collections::BTreeMap;

use nalgebra::{Matrix3, Matrix3x6, Matrix6, SMatrix, SymmetricEigen, Vector3, Vector6};

use super::covariance_math::{all_finite, covariance_from_matrix, matrix_from_covariance, position_from_vector, vector_from_position};
use super::{Covariance3, Position3, TrackId};

/// Smallest dt (s) the filter steps by (the reference's guard).
const MINIMUM_DT_SECONDS: f64 = 1e-3;
/// Floor on the measurement-covariance eigenvalue floor (m²).
const MINIMUM_MEASUREMENT_VARIANCE_FLOOR_M2: f64 = 1.0e-6;
/// Jitter added to a reported measurement covariance (the reference's 1e-9 I).
const REPORTED_MEASUREMENT_COVARIANCE_JITTER_M2: f64 = 1.0e-9;
/// The coast decay starts once dt exceeds this fraction of the half-life.
const COAST_DECAY_START_HALF_LIFE_FRACTION: f64 = 0.5;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantVelocityFilterConfig {
    /// Kalman `q` of the category (server `process_noise_for(category)`).
    pub process_noise: f64,
    pub measurement_noise_m2: f64,
    pub initial_position_variance_m2: f64,
    pub initial_velocity_variance_m2_per_s2: f64,
    /// <= 0 disables the cap on process-noise growth.
    pub max_coast_process_seconds: f64,
    /// <= 0 disables the velocity decay on long coasts.
    pub coast_velocity_half_life_seconds: f64,
}

impl Default for ConstantVelocityFilterConfig {
    /// Server defaults for a wildlife track (`kalman_process_noise_wildlife`).
    fn default() -> Self {
        Self {
            process_noise: 0.5,
            measurement_noise_m2: 1.5,
            initial_position_variance_m2: 4.0,
            initial_velocity_variance_m2_per_s2: 16.0,
            max_coast_process_seconds: 10.0,
            coast_velocity_half_life_seconds: 10.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantVelocityEstimate {
    pub position_m: Position3,
    pub velocity_mps: Position3,
    pub covariance_m2: Covariance3,
}

#[derive(Debug, Clone, PartialEq)]
struct ConstantVelocityState {
    mean: Vector6<f64>,
    covariance: Matrix6<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConstantVelocityFilter {
    config: ConstantVelocityFilterConfig,
    states: BTreeMap<TrackId, ConstantVelocityState>,
}

fn observation_model() -> Matrix3x6<f64> {
    let mut model = Matrix3x6::zeros();
    (0..3).for_each(|axis| model[(axis, axis)] = 1.0);
    model
}

fn symmetrized6(matrix: &Matrix6<f64>) -> Matrix6<f64> {
    (matrix + matrix.transpose()) * 0.5
}

impl ConstantVelocityFilter {
    pub fn new(config: ConstantVelocityFilterConfig) -> Self {
        Self { config, states: BTreeMap::new() }
    }

    pub fn has_track(&self, track_id: TrackId) -> bool {
        self.states.contains_key(&track_id)
    }

    pub fn initialize_track(&mut self, track_id: TrackId, position_m: &Position3) {
        let mut mean = Vector6::zeros();
        (0..3).for_each(|axis| mean[axis] = position_m[axis]);
        let position_variance = self.config.initial_position_variance_m2;
        let velocity_variance = self.config.initial_velocity_variance_m2_per_s2;
        let covariance = Matrix6::from_diagonal(&Vector6::new(
            position_variance,
            position_variance,
            position_variance,
            velocity_variance,
            velocity_variance,
            velocity_variance,
        ));
        self.states.insert(track_id, ConstantVelocityState { mean, covariance });
    }

    pub fn remove_track(&mut self, track_id: TrackId) {
        self.states.remove(&track_id);
    }

    /// Extrapolated position after `dt_s`; None when the track has no state.
    pub fn predict(&self, track_id: TrackId, dt_s: f64) -> Option<ConstantVelocityEstimate> {
        let state = self.states.get(&track_id)?;
        let (mean, covariance) = self.time_update(state, dt_s.max(MINIMUM_DT_SECONDS));
        Some(Self::estimate(&mean, &symmetrized6(&covariance)))
    }

    /// Predict + measurement update. A track without state starts at
    /// `fallback_position_m` first (the reference initialises from the track).
    pub fn update(
        &mut self,
        track_id: TrackId,
        fallback_position_m: &Position3,
        measurement_m: &Position3,
        dt_s: f64,
        measurement_covariance_m2: Option<&Covariance3>,
    ) -> ConstantVelocityEstimate {
        if !self.states.contains_key(&track_id) {
            self.initialize_track(track_id, fallback_position_m);
        }
        let measurement_covariance = self.resolved_measurement_covariance(measurement_covariance_m2);
        let state = self.states.get(&track_id).expect("initialised above");
        let (prior_mean, prior_covariance) = self.time_update(state, dt_s.max(MINIMUM_DT_SECONDS));
        let observation = observation_model();
        let innovation = vector_from_position(measurement_m) - observation * prior_mean;
        let innovation_covariance = observation * prior_covariance * observation.transpose() + measurement_covariance;
        let prior_cross: SMatrix<f64, 6, 3> = prior_covariance * observation.transpose();
        // K = P Hᵀ S⁻¹ via solve(S, (P Hᵀ)ᵀ)ᵀ, as the reference does.
        let Some(gain_transposed) = innovation_covariance.lu().solve(&prior_cross.transpose()) else {
            // Singular innovation covariance: keep the prior as the estimate.
            let state = self.states.get_mut(&track_id).expect("initialised above");
            state.mean = prior_mean;
            state.covariance = prior_covariance;
            return Self::estimate(&prior_mean, &prior_covariance);
        };
        let gain = gain_transposed.transpose();
        let posterior_mean = prior_mean + gain * innovation;
        let residual_projection = Matrix6::identity() - gain * observation;
        let posterior_covariance = symmetrized6(
            &(residual_projection * prior_covariance * residual_projection.transpose()
                + gain * measurement_covariance * gain.transpose()),
        );
        let state = self.states.get_mut(&track_id).expect("initialised above");
        state.mean = posterior_mean;
        state.covariance = posterior_covariance;
        Self::estimate(&posterior_mean, &posterior_covariance)
    }

    fn estimate(mean: &Vector6<f64>, covariance: &Matrix6<f64>) -> ConstantVelocityEstimate {
        let position = Vector3::new(mean[0], mean[1], mean[2]);
        let position_covariance: Matrix3<f64> = covariance.fixed_view::<3, 3>(0, 0).into_owned();
        ConstantVelocityEstimate {
            position_m: position_from_vector(&position),
            velocity_mps: [mean[3], mean[4], mean[5]],
            covariance_m2: covariance_from_matrix(&position_covariance),
        }
    }

    fn time_update(&self, state: &ConstantVelocityState, dt_s: f64) -> (Vector6<f64>, Matrix6<f64>) {
        let transition = self.transition_matrix(dt_s);
        let process_covariance = self.process_covariance(self.process_dt(dt_s));
        let mean = transition * state.mean;
        let covariance = transition * state.covariance * transition.transpose() + process_covariance;
        (mean, covariance)
    }

    /// dt for process-noise growth only (the transition uses the real dt).
    fn process_dt(&self, dt_s: f64) -> f64 {
        let cap = self.config.max_coast_process_seconds;
        if cap > 0.0 { dt_s.min(cap) } else { dt_s }
    }

    fn transition_matrix(&self, dt_s: f64) -> Matrix6<f64> {
        let mut transition = Matrix6::identity();
        let half_life = self.config.coast_velocity_half_life_seconds;
        let (position_from_velocity, velocity_retention) =
            if half_life > 0.0 && dt_s > COAST_DECAY_START_HALF_LIFE_FRACTION * half_life {
                // Ornstein-Uhlenbeck-style coast: displacement bounded by (half_life / ln2)·|v|.
                let decay = (-dt_s * std::f64::consts::LN_2 / half_life).exp();
                ((half_life / std::f64::consts::LN_2) * (1.0 - decay), decay)
            } else {
                (dt_s, 1.0)
            };
        for axis in 0..3 {
            transition[(axis, axis + 3)] = position_from_velocity;
            transition[(axis + 3, axis + 3)] = velocity_retention;
        }
        transition
    }

    fn process_covariance(&self, dt_s: f64) -> Matrix6<f64> {
        let q = self.config.process_noise;
        let dt2 = dt_s * dt_s;
        let dt3 = dt2 * dt_s;
        let dt4 = dt2 * dt2;
        let mut covariance = Matrix6::zeros();
        for axis in 0..3 {
            covariance[(axis, axis)] = 0.25 * dt4 * q;
            covariance[(axis, axis + 3)] = 0.5 * dt3 * q;
            covariance[(axis + 3, axis)] = 0.5 * dt3 * q;
            covariance[(axis + 3, axis + 3)] = dt2 * q;
        }
        covariance
    }

    /// The reported covariance with eigenvalues floored at the measurement
    /// noise, or the isotropic measurement noise when none (or an unusable one)
    /// is reported.
    fn resolved_measurement_covariance(&self, measurement_covariance_m2: Option<&Covariance3>) -> Matrix3<f64> {
        let isotropic = Matrix3::identity() * self.config.measurement_noise_m2;
        let Some(reported) = measurement_covariance_m2.filter(|covariance| all_finite(covariance)) else {
            return isotropic;
        };
        let matrix = matrix_from_covariance(reported);
        let symmetric = (matrix + matrix.transpose()) * 0.5;
        let eigen = SymmetricEigen::new(symmetric);
        if !eigen.eigenvalues.iter().all(|value| value.is_finite()) {
            return isotropic;
        }
        let floor = self.config.measurement_noise_m2.max(MINIMUM_MEASUREMENT_VARIANCE_FLOOR_M2);
        let floored = eigen.eigenvalues.map(|value| value.max(floor));
        let rebuilt = eigen.eigenvectors * Matrix3::from_diagonal(&floored) * eigen.eigenvectors.transpose();
        (rebuilt + rebuilt.transpose()) * 0.5 + Matrix3::identity() * REPORTED_MEASUREMENT_COVARIANCE_JITTER_M2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_steady_walk_is_read_as_velocity() {
        let mut filter = ConstantVelocityFilter::new(ConstantVelocityFilterConfig::default());
        filter.initialize_track(1, &[0.0, 0.0, 2.0]);
        let mut estimate = None;
        for step in 1..4 {
            let x = step as f64;
            estimate = Some(filter.update(1, &[0.0; 3], &[x, 0.0, 2.0], 1.0, None));
        }
        assert!(estimate.unwrap().velocity_mps[0] > 0.3);
    }

    #[test]
    fn a_long_coast_decays_velocity_instead_of_extrapolating_it() {
        let mut filter = ConstantVelocityFilter::new(ConstantVelocityFilterConfig::default());
        filter.initialize_track(1, &[0.0; 3]);
        for step in 1..6 {
            filter.update(1, &[0.0; 3], &[step as f64, 0.0, 0.0], 1.0, None);
        }
        let predicted = filter.predict(1, 600.0).unwrap();
        // Bounded by (half_life / ln 2)·|v| past the last fix (~5 m, v ~1 m/s).
        assert!(predicted.position_m[0] < 5.0 + 10.0 / std::f64::consts::LN_2 * 1.5);
    }
}
