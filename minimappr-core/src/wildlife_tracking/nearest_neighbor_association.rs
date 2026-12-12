//! Nearest-neighbour association (port of the server's
//! `NearestNeighborAssociator`, restricted to the wildlife path: one label
//! category, no classifier fingerprint term).
//!
//! A fix within the plain association distance is always eligible; its score
//! is expressed in the same χ² units as the covariance-gated path (calibrated
//! so `distance == association_distance_m` sits on the χ² gate), so a close
//! plain match and a farther covariance-gated match compare fairly.
//!
//! A gated category's fix additionally passes the fix-pair gate
//! ([`super::fix_pair_gate`]) against each track, before any scoring.

use nalgebra::Matrix3;

use super::covariance_math::{
    eigenvalue_floored, finite_symmetrized, largest_eigenvalue, mahalanobis_squared, vector_from_position,
};
use super::fix_pair_gate::{fix_pair_gate_rejects, CategoryFixPairGate};
use super::{Covariance3, Position3, TrackId};

/// Eigenvalue floor (m²) keeping combined covariances positive definite.
const POSITIVE_DEFINITE_EIGENVALUE_FLOOR_M2: f64 = 1.0e-6;
/// Physical gate radius in standard deviations of the combined covariance.
const PHYSICAL_GATE_SIGMA_MULTIPLIER: f64 = 3.0;
/// Default max gate when none is configured: this × the association distance.
const DEFAULT_MAX_GATE_DISTANCE_MULTIPLIER: f64 = 4.0;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearestNeighborAssociationConfig {
    pub association_distance_m: f64,
    /// <= 0 means `DEFAULT_MAX_GATE_DISTANCE_MULTIPLIER × association_distance_m`.
    pub max_gate_m: f64,
    pub chi2_gate: f64,
    /// Server `association_gate_scales_with_covariance_enabled`: the physical
    /// radius may grow past `max_gate_m` to `sqrt(chi2_gate)` x the combined
    /// covariance's major-axis std, so a wide far fix is judged by the χ² test
    /// rather than split off by the fixed cut. Default off. Set from Settings
    /// by the wildlife pipeline oracle (parity); the field-mode mesh host has
    /// no tracker Settings path yet, so it always runs with the default.
    pub gate_scales_with_covariance: bool,
}

impl Default for NearestNeighborAssociationConfig {
    fn default() -> Self {
        Self { association_distance_m: 8.0, max_gate_m: 32.0, chi2_gate: 9.0, gate_scales_with_covariance: false }
    }
}

impl NearestNeighborAssociationConfig {
    fn effective_max_gate_m(&self) -> f64 {
        let configured = if self.max_gate_m > 0.0 {
            self.max_gate_m
        } else {
            self.association_distance_m * DEFAULT_MAX_GATE_DISTANCE_MULTIPLIER
        };
        configured.max(self.association_distance_m)
    }
}

/// A predicted track as the associator sees it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AssociationCandidate {
    pub track_id: TrackId,
    pub position_m: Position3,
    pub covariance_m2: Option<Covariance3>,
    /// Time of the track's last fix (the fix-pair gate's silence).
    pub last_seen_ns: i64,
}

/// The fix-pair gate of the fix's category, when that category has one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FixPairGateCheck {
    pub timestamp_ns: i64,
    pub gate: CategoryFixPairGate,
}

fn positive_definite(covariance_m2: Option<&Covariance3>) -> Option<Matrix3<f64>> {
    finite_symmetrized(covariance_m2).and_then(|matrix| eigenvalue_floored(&matrix, POSITIVE_DEFINITE_EIGENVALUE_FLOOR_M2))
}

/// The track this fix belongs to, or None (start a new track).
pub fn associate_nearest_neighbor(
    position_m: &Position3,
    measurement_covariance_m2: Option<&Covariance3>,
    candidates: &[AssociationCandidate],
    config: &NearestNeighborAssociationConfig,
    fix_pair_gate: Option<&FixPairGateCheck>,
) -> Option<TrackId> {
    let chi2_gate = if config.chi2_gate > 0.0 { config.chi2_gate } else { 9.0 };
    let fallback_variance = config.association_distance_m.powi(2) / chi2_gate;
    let max_gate_m = config.effective_max_gate_m();
    let measurement = vector_from_position(position_m);
    let measurement_covariance = positive_definite(measurement_covariance_m2);
    let mut best: Option<(TrackId, f64)> = None;
    for candidate in candidates {
        let residual = measurement - vector_from_position(&candidate.position_m);
        let distance_m = residual.norm();
        if fix_pair_gate.is_some_and(|check| {
            fix_pair_gate_rejects(&check.gate, check.timestamp_ns, candidate.last_seen_ns, &residual, measurement_covariance.as_ref())
        }) {
            continue;
        }
        let score = if distance_m < config.association_distance_m {
            distance_m * distance_m / fallback_variance
        } else {
            let track_covariance = positive_definite(candidate.covariance_m2.as_ref());
            let combined = match (measurement_covariance, track_covariance) {
                (Some(measurement), Some(track)) => measurement + track,
                (Some(only), None) | (None, Some(only)) => only,
                (None, None) => continue,
            };
            let Some(covariance) = eigenvalue_floored(&combined, POSITIVE_DEFINITE_EIGENVALUE_FLOOR_M2) else { continue };
            let largest_variance = largest_eigenvalue(&covariance);
            if !largest_variance.is_finite() || largest_variance <= 0.0 {
                continue;
            }
            let sigma_m = largest_variance.sqrt();
            let upper_gate_m = if config.gate_scales_with_covariance {
                max_gate_m.max(chi2_gate.sqrt() * sigma_m)
            } else {
                max_gate_m
            };
            let physical_gate_radius_m =
                (PHYSICAL_GATE_SIGMA_MULTIPLIER * sigma_m).clamp(config.association_distance_m, upper_gate_m);
            if distance_m > physical_gate_radius_m {
                continue;
            }
            match mahalanobis_squared(&residual, &covariance) {
                Some(score) if score <= chi2_gate => score,
                _ => continue,
            }
        };
        if best.is_none_or(|(_, best_score)| score < best_score) {
            best = Some((candidate.track_id, score));
        }
    }
    best.map(|(track_id, _)| track_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(track_id: TrackId, x: f64, variance: f64) -> AssociationCandidate {
        let mut covariance = [[0.0; 3]; 3];
        (0..3).for_each(|axis| covariance[axis][axis] = variance);
        AssociationCandidate { track_id, position_m: [x, 0.0, 0.0], covariance_m2: Some(covariance), last_seen_ns: 0 }
    }

    #[test]
    fn nearest_inside_the_plain_gate_wins_and_far_tight_tracks_are_refused() {
        let config = NearestNeighborAssociationConfig::default();
        let candidates = [candidate(1, 5.0, 1.0), candidate(2, 2.0, 1.0)];
        assert_eq!(associate_nearest_neighbor(&[0.0; 3], None, &candidates, &config, None), Some(2));
        assert_eq!(associate_nearest_neighbor(&[0.0; 3], None, &[candidate(3, 12.0, 1.0)], &config, None), None);
        // A loose track admits the same 12 m fix through the covariance gate.
        assert_eq!(associate_nearest_neighbor(&[0.0; 3], None, &[candidate(4, 12.0, 30.0)], &config, None), Some(4));
    }

    #[test]
    fn the_fix_pair_gate_keeps_a_concurrent_neighbour_off_the_track() {
        let config = NearestNeighborAssociationConfig::default();
        let fix_covariance = [[0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.25]];
        let candidates = [candidate(1, 4.0, 4.0)];
        let check = FixPairGateCheck { timestamp_ns: 500_000_000, gate: CategoryFixPairGate::wildlife_default() };
        assert_eq!(associate_nearest_neighbor(&[0.0; 3], Some(&fix_covariance), &candidates, &config, None), Some(1));
        assert_eq!(associate_nearest_neighbor(&[0.0; 3], Some(&fix_covariance), &candidates, &config, Some(&check)), None);
    }

    #[test]
    fn covariance_scaled_gate_keeps_a_wide_far_fix_and_still_refuses_a_lateral_miss() {
        // Mirror of tests/test_far_fix_reporting_and_tracking.py: a fix 300 m
        // along its own 400 m-sigma ray, 5 m sigma across it.
        let mut covariance = [[0.0; 3]; 3];
        covariance[0][0] = 400.0 * 400.0;
        covariance[1][1] = 25.0;
        covariance[2][2] = 25.0;
        let candidates = [candidate(1, 1000.0, 25.0)];
        let fixed = NearestNeighborAssociationConfig::default();
        let scaled = NearestNeighborAssociationConfig { gate_scales_with_covariance: true, ..fixed };
        let along_ray = [1300.0, 0.0, 0.0];
        let across_ray = [1000.0, 60.0, 0.0];
        assert_eq!(associate_nearest_neighbor(&along_ray, Some(&covariance), &candidates, &fixed, None), None);
        assert_eq!(associate_nearest_neighbor(&along_ray, Some(&covariance), &candidates, &scaled, None), Some(1));
        assert_eq!(associate_nearest_neighbor(&across_ray, Some(&covariance), &candidates, &scaled, None), None);
    }
}
