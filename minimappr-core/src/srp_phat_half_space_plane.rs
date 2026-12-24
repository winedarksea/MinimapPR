//! Which side of a planar array a half-space solve keeps, and whether the
//! half-space decides it at all.
//!
//! `Upper` / `Lower` mean the source is above / below the horizontal through
//! the array. The TDOAs leave a solve and its mirror image across the array's
//! own plane. On a level board those are one above and one below, so the grid
//! is clamped to the kept side. On a tilted board both images can lie above
//! (or below) the horizontal: the half-space decides only when exactly one of
//! them is on the kept side. Otherwise the solve stands as an unconstrained
//! one, mirror covariance included. A wall-mounted board needs no rule of its
//! own: its images share one height, so nothing is ever decided.
//!
//! Twin of Python `core/array_half_space_fold.py` (same thresholds).

use nalgebra::{Matrix3, Vector3};

use super::{
    HalfSpace, LocalizationCandidate, PLANAR_ARRAY_COPLANAR_TOLERANCE_M, PLANAR_SOLVE_MINIMUM_IN_PLANE_SPREAD_M,
};
use crate::dsp_math::{array_spans_at_least_2d, is_coplanar};
use crate::tdoa_plane_mirror_covariance::layout_axes;

/// Up in a frame whose z axis is vertical (the site frame).
pub const WORLD_UP_DIRECTION: [f32; 3] = [0.0, 0.0, 1.0];
/// Up to here the level grid clamp is off by less than the bearing noise. Off
/// the whole degrees people enter, where rounding would split the two engines.
pub const LEVEL_PLANE_MAXIMUM_TILT_DEG: f64 = 1.25;
/// An image this far past the horizontal still counts as on the kept side: a
/// board-sized array's elevation is no better, and ruling out the wrong image
/// is a confident error of up to 180 degrees.
pub const HALF_SPACE_HORIZON_MARGIN_DEG: f64 = 2.0;

/// Centroid and unit normal of a planar array; `None` for a volumetric or collinear one.
fn array_plane(sensor_positions_m: &[[f32; 3]]) -> Option<(Vector3<f64>, Vector3<f64>)> {
    if !is_coplanar(sensor_positions_m, PLANAR_ARRAY_COPLANAR_TOLERANCE_M)
        || !array_spans_at_least_2d(sensor_positions_m, PLANAR_SOLVE_MINIMUM_IN_PLANE_SPREAD_M)
    {
        return None;
    }
    let positions: Vec<Vector3<f64>> =
        sensor_positions_m.iter().map(|position_m| Vector3::from(position_m.map(f64::from))).collect();
    let layout = layout_axes(&positions);
    Some((layout.centroid_m, layout.axes[0]))
}

/// How one solve applies its half-space.
#[derive(Clone, Copy, Debug)]
pub(super) enum SolveHalfSpace {
    /// The near-field grid's z clamp keeps the side (`None`: unconstrained).
    GridClamp(HalfSpace),
    /// The whole box is searched and the solve compared with its mirror image.
    CompareImages { centroid_m: Vector3<f64>, normal: Vector3<f64>, kept_direction: Vector3<f64> },
}

impl SolveHalfSpace {
    /// `up_direction` is up in the frame of `mic_positions_m`.
    pub(super) fn resolve(
        active_channels: &[usize],
        mic_positions_m: &[[f32; 3]],
        requested: HalfSpace,
        up_direction: [f32; 3],
    ) -> Self {
        let up = Vector3::from(up_direction.map(f64::from));
        let kept_direction = match requested {
            HalfSpace::None => return Self::GridClamp(HalfSpace::None),
            HalfSpace::Upper => up,
            HalfSpace::Lower => -up,
        };
        let positions_m: Vec<[f32; 3]> =
            active_channels.iter().map(|&channel| mic_positions_m[channel]).collect();
        // Not a plane: the z clamp as it always was.
        let Some((centroid_m, normal)) = array_plane(&positions_m) else {
            return Self::GridClamp(requested);
        };
        let level = LEVEL_PLANE_MAXIMUM_TILT_DEG.to_radians().cos();
        if normal.dot(&up).abs() >= level && normal.z.abs() >= level {
            // A body frame can be upside down: clamp the side that is up in the world.
            return Self::GridClamp(if kept_direction.z > 0.0 { HalfSpace::Upper } else { HalfSpace::Lower });
        }
        Self::CompareImages { centroid_m, normal, kept_direction }
    }

    /// The z clamp for the near-field grid.
    pub(super) fn grid_clamp(&self) -> HalfSpace {
        match self {
            Self::GridClamp(side) => *side,
            Self::CompareImages { .. } => HalfSpace::None,
        }
    }

    /// The image of `candidate` the half-space leaves, and whether it ruled the
    /// other one out; undecided, the solver's own pick is kept.
    pub(super) fn fold(&self, candidate: LocalizationCandidate) -> (LocalizationCandidate, bool) {
        let (centroid_m, normal, kept_direction) = match self {
            Self::GridClamp(side) => return (candidate, *side != HalfSpace::None),
            Self::CompareImages { centroid_m, normal, kept_direction } => (centroid_m, normal, kept_direction),
        };
        let offset_m = Vector3::from(candidate.position_m.map(f64::from)) - centroid_m;
        let mirrored_offset_m = offset_m - normal * (2.0 * offset_m.dot(normal));
        let lowest_kept_sine = -HALF_SPACE_HORIZON_MARGIN_DEG.to_radians().sin();
        // Both images are equally far from the centroid.
        let is_kept_side = |offset: Vector3<f64>| offset.dot(kept_direction) >= lowest_kept_sine * offset_m.norm();
        match (is_kept_side(offset_m), is_kept_side(mirrored_offset_m)) {
            (true, false) => (candidate, true),
            (false, true) => (mirrored(candidate, centroid_m + mirrored_offset_m, normal), true),
            _ => (candidate, false),
        }
    }
}

fn mirrored(
    mut candidate: LocalizationCandidate,
    mirrored_position_m: Vector3<f64>,
    normal: &Vector3<f64>,
) -> LocalizationCandidate {
    let reflection = Matrix3::identity() - normal * normal.transpose() * 2.0;
    let direction = Vector3::from(candidate.steering_direction.map(f64::from));
    let covariance_m2 = Matrix3::from_fn(|row, column| f64::from(candidate.position_covariance_m2[row][column]));
    let mirrored_covariance_m2 = reflection * covariance_m2 * reflection.transpose();
    let as_f32 = |vector: Vector3<f64>| [vector.x as f32, vector.y as f32, vector.z as f32];
    candidate.position_m = as_f32(mirrored_position_m);
    candidate.steering_direction = as_f32(reflection * direction);
    candidate.position_covariance_m2 =
        std::array::from_fn(|row| std::array::from_fn(|column| mirrored_covariance_m2[(row, column)] as f32));
    candidate
}

#[cfg(test)]
#[path = "srp_phat_half_space_plane_tests.rs"]
mod srp_phat_half_space_plane_tests;
