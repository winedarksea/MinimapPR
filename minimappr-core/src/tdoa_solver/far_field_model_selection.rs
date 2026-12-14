//! Compact-array near-field collapse guard: decides whether a compact array's
//! solved point should be replaced by its plane-wave (bearing-only)
//! projection. Mirrors the reference Python implementation in the MinimapPR repository.
//!
//! Why: four mics of a compact (5 cm tetra) array give three independent
//! TDOAs, which a 3-D point always fits exactly, so the solve finds a point a
//! few centimetres out that "explains" timing noise as wavefront curvature.
//! Wherever a compact array's solve lands, the near-field point is replaced by
//! the best plane-wave projection unless it beats that projection by more than
//! the timing-noise floor: that test is the range-observability question, so
//! no distance cutoff applies (a 4-aperture cutoff let collapses 4-6 apertures
//! out through as refined fixes). Multi-node layouts keep the legacy answer.
//!
//! Noise floor: one interpolated sample (~5 us) is quantisation, not timing
//! noise; live 5 cm GCC-PHAT jitter is 10-50 us, so callers raise the floor
//! with [`curvature_evidence_timing_noise_std_seconds`]. A fix closer than
//! `minimum_near_field_range_apertures` apertures to the centroid (capped at
//! [`COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M`]) is replaced regardless: an
//! exactly determined solve (4 mics in 3-D) always has a
//! zero-residual point near the array, which no residual test can tell from
//! curvature. Thresholds and defaults equal the reference implementation's
//! constants, and outputs are checked against it in parity tests.

use nalgebra::{DVector, Vector3};

use super::levenberg_marquardt_driver::PositionResidualModel;
use super::spatial_constraint_terms::EPSILON;

/// Near-field point must beat the plane wave by this many timing-noise std (RMS).
pub const CURVATURE_EVIDENCE_NOISE_MULTIPLIER: f64 = 1.0;
/// Only arrays at most this wide (metres) are guarded: tetra nodes and stereo
/// phones with margin. Wider layouts observe range; a near/far tie there means
/// inconsistent TDOAs and keeps the legacy low-confidence answer.
pub const COMPACT_ARRAY_MAX_APERTURE_M: f64 = 0.5;
/// Ceiling (metres) on the k-aperture minimum range, so a wide compact array
/// (3 x 0.5 m = 1.5 m) can still fix sources 0.5 m out. Same value as the
/// reference Python constant of the same name.
pub const COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M: f64 = 0.5;
/// Default timing-noise floor (seconds) a near-field fix's wavefront
/// curvature must beat: the measured GCC-PHAT jitter on a live 5 cm array.
/// 0 disables the floor (only one interpolated sample of quantisation).
pub const DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS: f64 = 20.0e-6;
/// Default minimum near-field range, in array apertures, below which a compact
/// array's fix is always replaced by its plane-wave projection. 0 = off.
pub const DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES: f64 = 3.0;

/// The two operator knobs of the guard (timing-noise floor and minimum
/// near-field range in apertures), bundled so callers thread one value from
/// configuration to the solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompactArrayGuardSettings {
    pub curvature_evidence_timing_floor_seconds: f64,
    pub minimum_near_field_range_apertures: f64,
}

impl Default for CompactArrayGuardSettings {
    fn default() -> Self {
        Self {
            curvature_evidence_timing_floor_seconds: DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS,
            minimum_near_field_range_apertures: DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
        }
    }
}

/// A plane-wave projection replacing a collapsed near-field solve.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FarFieldAlternative {
    pub position_m: Vector3<f64>,
    pub residual_rms_seconds: f64,
}

/// Inputs of the near-field collapse check.
pub struct FarFieldGuardInputs<'model> {
    pub centroid_m: Vector3<f64>,
    pub near_field_position_m: Vector3<f64>,
    pub plane_wave_direction: Option<Vector3<f64>>,
    pub residual_model: &'model dyn PositionResidualModel,
    pub near_field_residual_rms_seconds: f64,
    pub timing_noise_std_seconds: f64,
    pub far_field_radius_m: f64,
    pub array_aperture_m: f64,
    /// A compact-array fix closer than this many apertures to the centroid is
    /// replaced whatever its curvature evidence; 0 disables the rule.
    pub minimum_near_field_range_apertures: f64,
}

/// Timing noise the curvature evidence must beat: the measured GCC jitter
/// floor, never less than the interpolated sample quantisation. A NaN operand
/// is ignored (`f64::max`); Python spells the same rule out explicitly.
pub fn curvature_evidence_timing_noise_std_seconds(
    sample_time_std_seconds: f64,
    timing_floor_seconds: f64,
) -> f64 {
    sample_time_std_seconds.max(timing_floor_seconds)
}

fn root_mean_square(values: &DVector<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    (values.dot(values) / values.len() as f64).sqrt()
}

fn unit_or_none(vector: Option<Vector3<f64>>) -> Option<Vector3<f64>> {
    let vector = vector?;
    let norm = vector.norm();
    (norm > EPSILON).then(|| vector / norm)
}

/// `Some` = replace the solve with this plane-wave projection; `None` = keep
/// the near-field solution (not compact, or curvature evidence beats the
/// noise and the fix lies at least `minimum_near_field_range_apertures`
/// apertures from the centroid).
pub fn far_field_alternative_if_curvature_unsupported(
    inputs: &FarFieldGuardInputs<'_>,
) -> Option<FarFieldAlternative> {
    // `!(a <= b)` so a NaN aperture also leaves the solve untouched (Python
    // uses the same negated comparison).
    if !(inputs.array_aperture_m <= COMPACT_ARRAY_MAX_APERTURE_M) {
        return None;
    }
    let near_offset = inputs.near_field_position_m - inputs.centroid_m;
    // Plain `<` as in Python: a NaN threshold never forces the replacement.
    let mut minimum_near_field_range_m =
        inputs.minimum_near_field_range_apertures * inputs.array_aperture_m;
    // Conditional, not `f64::min` (which would turn a NaN threshold into the cap).
    if minimum_near_field_range_m > COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M {
        minimum_near_field_range_m = COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_CAP_M;
    }
    let inside_minimum_near_field_range = near_offset.norm() < minimum_near_field_range_m;
    let mut best: Option<FarFieldAlternative> = None;
    // Order matters for exact ties: near-offset direction first, as in Python.
    for direction in [
        unit_or_none(Some(near_offset)),
        unit_or_none(inputs.plane_wave_direction),
    ]
    .into_iter()
    .flatten()
    {
        // A fixed far-field radius is a plane wave for a compact array; an
        // unbounded radial search can run off on an asymptotic cost.
        let projected_position_m = inputs.centroid_m + direction * inputs.far_field_radius_m;
        let residual_rms_s =
            root_mean_square(&inputs.residual_model.residuals(&projected_position_m));
        if !residual_rms_s.is_finite() {
            continue;
        }
        if best.is_none_or(|current| {
            residual_rms_s < current.residual_rms_seconds
        }) {
            best = Some(FarFieldAlternative {
                position_m: projected_position_m,
                residual_rms_seconds: residual_rms_s,
            });
        }
    }
    let best = best?;
    if inside_minimum_near_field_range {
        return Some(best);
    }
    let curvature_evidence_s = best.residual_rms_seconds - inputs.near_field_residual_rms_seconds;
    if curvature_evidence_s > CURVATURE_EVIDENCE_NOISE_MULTIPLIER * inputs.timing_noise_std_seconds
    {
        return None;
    }
    Some(best)
}
