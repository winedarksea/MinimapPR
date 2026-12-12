//! Per-category fix-pair association gate (port of the server's
//! `minimappr/core/track_association_gate_floor.py`, plan item M9): keeps
//! neighbouring birds metres apart on separate tracks.
//!
//! The nearest-neighbour associator admits any fix within the plain
//! association distance (8 m) of a track, and a one-fix track's covariance is
//! the uninformed prior, so a second bird singing 4 m away joined the first
//! bird's track. For a gated category, against a track whose last fix is
//! younger than the concurrent-activity window, the fix must also be
//! consistent with being a second fix of the same stationary source: its
//! horizontal residual passes the χ² gate of twice the fix's own covariance
//! (2 DOF). Inside the exempt radius (the gate floor) the check is skipped, so
//! an overconfident covariance cannot split a bird from its own track. Only
//! inside the window: after a silence the fix may be the bird having hopped,
//! and the legacy hop-tolerant gate keeps its identity.
//!
//! This is an extra rejection, never a widening. Settings:
//! `association_fix_pair_gate_enabled` and
//! `association_fix_pair_gate_by_category` (Python
//! `CategoryAssociationGateFloorConfig`). Parity:
//! `tests/wildlife_tracking_parity_cases.py` (`association` cases with a
//! category).

use nalgebra::{Matrix2, Matrix3, Vector2, Vector3};

use super::NANOSECONDS_PER_SECOND;

/// Mirrors `tracking_perched_relocation_min_silence_seconds` (2 s): a hop
/// needs at least that much silence, so a sooner fix is not the bird moving.
pub const WILDLIFE_CONCURRENT_ACTIVITY_WINDOW_SECONDS: f64 = 2.0;
/// Birds perch metres apart; 1.5 m stays >= 2.5 m clear of a 4 m neighbour
/// while absorbing a bird's own jitter under an overconfident covariance.
pub const WILDLIFE_CONSISTENCY_EXEMPT_RADIUS_M: f64 = 1.5;
/// 99 % of a 2-DOF χ²: still rejects a 4 m neighbour up to ~0.9 m fix noise.
pub const WILDLIFE_HORIZONTAL_CHI2_GATE: f64 = 9.21;

/// The category the shipped defaults gate.
pub const WILDLIFE_FIX_PAIR_GATE_CATEGORY: &str = "wildlife";

/// Two same-geometry fixes of one perch differ by covariance 2R.
const SAME_SOURCE_FIX_PAIR_COVARIANCE_SCALE: f64 = 2.0;

/// One category's fix-pair consistency gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CategoryFixPairGate {
    /// Applies only to tracks whose last fix is younger than this (s).
    pub concurrent_activity_window_seconds: f64,
    /// Fixes this close (m, horizontal) to the track skip the check.
    pub consistency_exempt_radius_m: f64,
    /// χ² threshold (2 DOF) on the horizontal residual against 2R.
    pub horizontal_chi2_gate: f64,
}

impl CategoryFixPairGate {
    /// The shipped wildlife gate.
    pub const fn wildlife_default() -> Self {
        Self {
            concurrent_activity_window_seconds: WILDLIFE_CONCURRENT_ACTIVITY_WINDOW_SECONDS,
            consistency_exempt_radius_m: WILDLIFE_CONSISTENCY_EXEMPT_RADIUS_M,
            horizontal_chi2_gate: WILDLIFE_HORIZONTAL_CHI2_GATE,
        }
    }

    /// Every field must be > 0 (the server validates the same).
    pub fn validated(self) -> Result<Self, String> {
        for (name, value) in [
            ("concurrent_activity_window_seconds", self.concurrent_activity_window_seconds),
            ("consistency_exempt_radius_m", self.consistency_exempt_radius_m),
            ("horizontal_chi2_gate", self.horizontal_chi2_gate),
        ] {
            if !(value > 0.0) {
                return Err(format!("{name} must be > 0, got {value}"));
            }
        }
        Ok(self)
    }
}

/// True when the fix may not join the track under `gate`.
///
/// `measurement_covariance` is the associator's positive-definite fix
/// covariance; without one there is no 2R to test and the legacy gate stands
/// alone. A singular 2R gives no test either; a non-finite score rejects.
pub fn fix_pair_gate_rejects(
    gate: &CategoryFixPairGate,
    timestamp_ns: i64,
    track_last_seen_ns: i64,
    residual_m: &Vector3<f64>,
    measurement_covariance: Option<&Matrix3<f64>>,
) -> bool {
    let Some(measurement_covariance) = measurement_covariance else { return false };
    let silence_ns = (timestamp_ns - track_last_seen_ns) as f64;
    if silence_ns >= gate.concurrent_activity_window_seconds * NANOSECONDS_PER_SECOND as f64 {
        return false;
    }
    let horizontal_residual_m = Vector2::new(residual_m[0], residual_m[1]);
    if horizontal_residual_m.norm() < gate.consistency_exempt_radius_m {
        return false;
    }
    let horizontal_pair_covariance_m2: Matrix2<f64> =
        measurement_covariance.fixed_view::<2, 2>(0, 0).into_owned() * SAME_SOURCE_FIX_PAIR_COVARIANCE_SCALE;
    let Some(solved) = horizontal_pair_covariance_m2.lu().solve(&horizontal_residual_m) else { return false };
    let score = horizontal_residual_m.dot(&solved);
    !(score.is_finite() && score <= gate.horizontal_chi2_gate)
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0_NS: i64 = 1_700_000_000_000_000_000;

    fn isotropic(variance: f64) -> Matrix3<f64> {
        Matrix3::identity() * variance
    }

    #[test]
    fn a_concurrent_neighbour_four_metres_away_is_rejected() {
        let gate = CategoryFixPairGate::wildlife_default();
        let residual = Vector3::new(4.0, 0.0, 0.0);
        // 16 / (2 * 0.25) = 32 > 9.21.
        assert!(fix_pair_gate_rejects(&gate, T0_NS, T0_NS - 500_000_000, &residual, Some(&isotropic(0.25))));
        // Same residual after a 2 s silence: the hop-tolerant legacy gate decides.
        assert!(!fix_pair_gate_rejects(&gate, T0_NS, T0_NS - 2_000_000_000, &residual, Some(&isotropic(0.25))));
        // Without a covariance there is no 2R.
        assert!(!fix_pair_gate_rejects(&gate, T0_NS, T0_NS, &residual, None));
    }

    #[test]
    fn the_floor_and_consistent_fixes_pass() {
        let gate = CategoryFixPairGate::wildlife_default();
        assert!(!fix_pair_gate_rejects(&gate, T0_NS, T0_NS, &Vector3::new(1.4, 0.0, 9.0), Some(&isotropic(0.01))));
        // 4 / (2 * 1.0) = 2 <= 9.21.
        assert!(!fix_pair_gate_rejects(&gate, T0_NS, T0_NS, &Vector3::new(2.0, 0.0, 0.0), Some(&isotropic(1.0))));
    }

    #[test]
    fn non_positive_fields_are_rejected() {
        let mut gate = CategoryFixPairGate::wildlife_default();
        gate.horizontal_chi2_gate = 0.0;
        assert!(gate.validated().is_err());
        assert!(CategoryFixPairGate::wildlife_default().validated().is_ok());
    }
}
