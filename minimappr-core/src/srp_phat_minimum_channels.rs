//! How many active channels an SRP-PHAT solve needs, from the array's geometry.
//!
//! Four channels fix a 3-D direction in general. A planar array can do with
//! three: its TDOAs never see the plane normal's sign (any mic layout in one
//! plane is mirror-symmetric across it), so a fourth coplanar mic adds no
//! up/down information, and a declared [`HalfSpace`] supplies the sign instead.
//!
//! The decision is made on the whole configured array, not the active subset:
//! any three points are coplanar, so a tetra with one dropped channel must
//! still degrade (its mirror twin is a real, unresolved alternative), while a
//! planar board with channels dropped loses nothing the half-space did not
//! already cover.

use super::{
    add, aperture, directional_covariance, magnitude, scale, sub, HalfSpace, LocalizationCandidate,
    SrpPhatConfig,
};
use crate::dsp_math::{array_spans_at_least_2d, is_coplanar};
use crate::range_projection::{bearing_cone_radial_std_with_floor_m, far_field_bearing_mode};

/// Channels a general (non-planar or unconstrained) array needs.
pub const GENERAL_ARRAY_MINIMUM_SOLVING_CHANNELS: usize = 4;
/// Channels a planar array with a declared half-space needs.
pub const PLANAR_HALF_SPACE_MINIMUM_SOLVING_CHANNELS: usize = 3;

/// Root-sum-square out-of-plane mic offset (`dsp_math::array_out_of_plane_extent_m`)
/// still treated as planar: PCB placement tolerance, and 5x under the
/// 16 kHz x 4-interp lag step's 5.4 mm path difference, so a fourth mic this
/// far off the plane could not resolve the mirror anyway. Same value as the
/// Python FOA coplanarity check (`spatial_audio/geometry.py`). The Sirith
/// tetra's extent is ~2-3 cm.
pub const PLANAR_ARRAY_COPLANAR_TOLERANCE_M: f32 = 1.0e-3;

/// The active mics must also span the plane (not lie on a line, whose
/// ambiguity is a cone the half-space cannot fold). Same 5 mm second-axis
/// spread the sidecar's array gate requires of a >4-mic array.
pub const PLANAR_SOLVE_MINIMUM_IN_PLANE_SPREAD_M: f32 = 5.0e-3;

/// Minimum active channels for a solve over `active_channels`.
/// `mic_positions_m` is every configured channel; with
/// `array_index_by_channel` the array is the channels sharing an array index
/// with an active channel, else all of `mic_positions_m`.
pub fn minimum_solving_channels(
    active_channels: &[usize],
    mic_positions_m: &[[f32; 3]],
    array_index_by_channel: Option<&[usize]>,
    half_space: HalfSpace,
) -> usize {
    if half_space == HalfSpace::None {
        return GENERAL_ARRAY_MINIMUM_SOLVING_CHANNELS;
    }
    let array_positions_m: Vec<[f32; 3]> = match array_index_by_channel {
        Some(array_index) => {
            let channel_count = mic_positions_m.len().min(array_index.len());
            (0..channel_count)
                .filter(|&channel| {
                    active_channels
                        .iter()
                        .any(|&active| array_index.get(active) == Some(&array_index[channel]))
                })
                .map(|channel| mic_positions_m[channel])
                .collect()
        }
        None => mic_positions_m.to_vec(),
    };
    let active_positions_m: Vec<[f32; 3]> = active_channels
        .iter()
        .filter_map(|&channel| mic_positions_m.get(channel).copied())
        .collect();
    let planar_array = is_coplanar(&array_positions_m, PLANAR_ARRAY_COPLANAR_TOLERANCE_M);
    let active_span_plane =
        array_spans_at_least_2d(&active_positions_m, PLANAR_SOLVE_MINIMUM_IN_PLANE_SPREAD_M);
    if planar_array && active_span_plane {
        PLANAR_HALF_SPACE_MINIMUM_SOLVING_CHANNELS
    } else {
        GENERAL_ARRAY_MINIMUM_SOLVING_CHANNELS
    }
}

/// Reference TDOAs a 3-D point needs; fewer (a planar half-space solve on
/// three mics has two) fix only a curve.
pub(super) const POINT_DETERMINING_REFERENCE_TDOAS: usize = 3;

/// The solve's geometry, for [`underdetermined_bearing_candidate`].
pub(super) struct UnderdeterminedSolveGeometry<'a> {
    pub(super) active_channels: &'a [usize],
    pub(super) mic_positions_m: &'a [[f32; 3]],
    pub(super) centroid_m: [f32; 3],
    pub(super) sample_rate_hz: u32,
    pub(super) sound_speed_mps: f32,
    pub(super) single_array: bool,
}

/// Two TDOAs leave the grid argmax anywhere on a curve of equal fit, so its
/// range (and the refined-looking covariance) is arbitrary; only the direction
/// from the centroid is kept, reported like a far-field bearing (the Python
/// 3-sensor planar path likewise never claims a range). The angular std is the
/// looser of the grid point's angular quantisation and one interpolated lag
/// across the aperture.
pub(super) fn underdetermined_bearing_candidate(
    candidate: LocalizationCandidate,
    geometry: &UnderdeterminedSolveGeometry<'_>,
    config: SrpPhatConfig,
) -> LocalizationCandidate {
    let grid_offset_m = sub(candidate.position_m, geometry.centroid_m);
    let grid_range_m = magnitude(grid_offset_m).max(config.grid_resolution_m.max(f32::EPSILON));
    let aperture_m = aperture(geometry.active_channels, geometry.mic_positions_m).max(f32::EPSILON);
    let lag_step_seconds =
        1.0 / (geometry.sample_rate_hz.max(1) as f32 * config.interp_factor.max(1) as f32);
    let angular_std_rad = (0.5 * config.grid_resolution_m / grid_range_m)
        .max(geometry.sound_speed_mps * lag_step_seconds / aperture_m);
    let projection_range_m = config
        .range_prior_m
        .unwrap_or(config.far_field_default_range_m);
    let prior_radial_std_m = config.range_prior_std_m.unwrap_or(projection_range_m);
    let radial_std_m = bearing_cone_radial_std_with_floor_m(
        f64::from(projection_range_m),
        f64::from(prior_radial_std_m),
        f64::from(config.cone_radial_std_floor_m),
    ) as f32;
    let lateral_std_m = projection_range_m * angular_std_rad;
    LocalizationCandidate {
        position_m: add(
            geometry.centroid_m,
            scale(candidate.steering_direction, projection_range_m),
        ),
        position_covariance_m2: directional_covariance(
            candidate.steering_direction,
            lateral_std_m,
            radial_std_m,
        ),
        range_observability: Some(0.0),
        range_projection_mode: Some(far_field_bearing_mode(geometry.single_array)),
        bearing_cone_covariance: true,
        is_boundary_clamped: false,
        ..candidate
    }
}
