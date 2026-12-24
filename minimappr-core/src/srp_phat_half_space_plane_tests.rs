//! World-up / world-down side of level, tilted, upside-down and wall-mounted planar arrays.
//! Python runs the same `half_space_fold_parity_cases.json` (`tests/test_half_space_fold_parity.py`).

use super::super::{
    centroid, dot, estimate_tetrahedral_steering, euclidean_distance, magnitude, normalize_or_zero, scale, sub,
    SrpPhatConfig, SrpPhatDegradation, SrpPhatLocalization,
};
use super::*;
use crate::sensor_world_position::{
    body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg, body_to_world_rotation_matrix, sensor_world_position_m,
};
use crate::sirith_array_geometry::{SIRITH_MIC_POSITIONS_M, SIRITH_PLANAR_MIC_OFFSETS_M};

const SAMPLE_RATE_HZ: u32 = 48_000;
const WINDOW_SAMPLES: usize = 4_096;
const SOUND_SPEED_MPS: f32 = 343.2;
const NODE_POSITION_M: [f64; 3] = [12.0, -7.0, 3.0];
const CHANNELS: [usize; 5] = [0, 1, 2, 3, 4];
/// The rejected mirror twin is at least 60 deg off in every scene here.
const BEARING_TOLERANCE_DEG: f32 = 15.0;

fn mounted_planar_array(yaw_deg: f64, pitch_deg: f64, roll_deg: f64) -> Vec<[f32; 3]> {
    let rotation = body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg(yaw_deg, pitch_deg, roll_deg);
    SIRITH_PLANAR_MIC_OFFSETS_M
        .iter()
        .map(|offset_m| {
            sensor_world_position_m(NODE_POSITION_M, Some(rotation), offset_m.map(f64::from)).map(|axis| axis as f32)
        })
        .collect()
}

/// White noise from a far source, delayed per mic by linear interpolation.
fn far_source_windows(direction: [f32; 3], mics_m: &[[f32; 3]]) -> Vec<Vec<f32>> {
    const LEAD_SAMPLES: usize = 64;
    let array_centre_m = centroid(&CHANNELS, mics_m);
    let source_m: [f32; 3] = std::array::from_fn(|axis| array_centre_m[axis] + 30.0 * direction[axis]);
    let mut state = 0x1234_5678_u32;
    let source: Vec<f32> = (0..WINDOW_SAMPLES + 2 * LEAD_SAMPLES)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state as i32 as f32 / i32::MAX as f32
        })
        .collect();
    let distances_m: Vec<f32> = mics_m.iter().map(|mic_m| euclidean_distance(source_m, *mic_m)).collect();
    let nearest_m = distances_m.iter().copied().fold(f32::INFINITY, f32::min);
    distances_m
        .iter()
        .map(|distance_m| {
            let delay_samples = (distance_m - nearest_m) / SOUND_SPEED_MPS * SAMPLE_RATE_HZ as f32;
            (0..WINDOW_SAMPLES)
                .map(|index| {
                    let read_at = (index + LEAD_SAMPLES) as f32 - delay_samples;
                    let fraction = read_at.fract();
                    let lower = read_at as usize;
                    source[lower] * (1.0 - fraction) + source[lower + 1] * fraction
                })
                .collect()
        })
        .collect()
}

fn solve(mics_m: &[[f32; 3]], direction: [f32; 3], half_space: HalfSpace) -> SrpPhatLocalization {
    estimate_tetrahedral_steering(
        &far_source_windows(direction, mics_m),
        &CHANNELS,
        mics_m,
        SAMPLE_RATE_HZ,
        SOUND_SPEED_MPS,
        SrpPhatConfig { half_space, ..SrpPhatConfig::default() },
    )
    .localization
}

fn error_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
    dot(normalize_or_zero(a), normalize_or_zero(b)).clamp(-1.0, 1.0).acos().to_degrees()
}

fn mount_rotation(yaw_deg: f64, pitch_deg: f64, roll_deg: f64) -> [[f64; 3]; 3] {
    body_to_world_rotation_matrix(body_to_world_quaternion_wxyz_from_yaw_pitch_roll_deg(yaw_deg, pitch_deg, roll_deg))
}

fn direction_at(azimuth_deg: f32, elevation_deg: f32) -> [f32; 3] {
    let (azimuth, elevation) = (azimuth_deg.to_radians(), elevation_deg.to_radians());
    [elevation.cos() * azimuth.cos(), elevation.cos() * azimuth.sin(), elevation.sin()]
}

/// `error` in standard deviations of `covariance_m2`.
fn mahalanobis(error_m: [f32; 3], covariance_m2: [[f32; 3]; 3]) -> f64 {
    let error = Vector3::from(error_m.map(f64::from));
    let covariance = Matrix3::from_fn(|row, column| f64::from(covariance_m2[row][column]));
    (error.transpose() * covariance.try_inverse().expect("positive covariance") * error)[(0, 0)].sqrt()
}

#[test]
fn a_source_in_front_of_the_board_lands_on_the_world_side_whatever_the_tilt() {
    for (yaw_deg, pitch_deg, roll_deg) in [
        (0.0, 0.0, 0.0),
        (70.0, 0.0, 0.0),
        (0.0, 0.0, 180.0),
        (30.0, 25.0, 0.0),
        (0.0, 0.0, 155.0),
        (0.0, 60.0, 0.0),
        (0.0, 80.0, 0.0),
    ] {
        let mics_m = mounted_planar_array(yaw_deg, pitch_deg, roll_deg);
        let rotation = mount_rotation(yaw_deg, pitch_deg, roll_deg);
        let toward_sky = rotation[2][2].signum();
        let normal = rotation.map(|row| (row[2] * toward_sky) as f32);
        for (half_space, up) in [(HalfSpace::Upper, 1.0), (HalfSpace::Lower, -1.0)] {
            let direction = normalize_or_zero([up * (normal[0] + 0.15), up * (normal[1] + 0.1), up * normal[2]]);
            let solved = solve(&mics_m, direction, half_space);
            let context = format!("yaw {yaw_deg} pitch {pitch_deg} roll {roll_deg} {half_space:?}: {solved:?}");
            assert!(solved.half_space_applied, "{context}");
            assert!(error_deg(solved.steering_direction, direction) < BEARING_TOLERANCE_DEG, "{context}");
            let from_node_m = sub(solved.position_m.unwrap(), centroid(&CHANNELS, &mics_m));
            assert!(error_deg(from_node_m, direction) < BEARING_TOLERANCE_DEG, "{context}");
        }
    }
}

#[test]
fn a_side_that_fits_both_images_or_neither_solves_as_if_unconstrained() {
    // Pitch 80: this source is at elevation 5, its mirror image at 22.
    for (pitch_deg, direction) in [(80.0, direction_at(150.0, 5.0)), (90.0, direction_at(0.0, -17.0))] {
        let mics_m = mounted_planar_array(0.0, pitch_deg, 0.0);
        let unconstrained = solve(&mics_m, direction, HalfSpace::None);
        for half_space in [HalfSpace::Upper, HalfSpace::Lower] {
            let solved = solve(&mics_m, direction, half_space);
            assert!(!solved.half_space_applied, "{solved:?}");
            // Debug prints floats exactly (shortest round trip).
            assert_eq!(format!("{solved:?}"), format!("{unconstrained:?}"));
        }
        let solved_m = sub(unconstrained.position_m.unwrap(), centroid(&CHANNELS, &mics_m));
        // A compact array has no range: judge the bearing, at the solve's own distance.
        let true_bearing_m = scale(direction, magnitude(solved_m));
        let sigmas = mahalanobis(sub(true_bearing_m, solved_m), unconstrained.position_covariance_m2.unwrap());
        assert!(sigmas < 3.0, "the truth must stay inside the stated error, got {sigmas} sigma");
    }
}

#[test]
fn a_decided_side_is_never_the_wrong_image_even_near_the_horizon_and_the_vertical() {
    let mut decided_count = 0;
    for pitch_deg in [30.0, 60.0, 80.0, 85.0, 88.0, 89.5] {
        let mics_m = mounted_planar_array(0.0, pitch_deg, 0.0);
        for azimuth_deg in (0..360).step_by(45) {
            for elevation_deg in [2.0, 10.0, 45.0] {
                let direction = direction_at(azimuth_deg as f32, elevation_deg);
                let solved = solve(&mics_m, direction, HalfSpace::Upper);
                if solved.half_space_applied {
                    decided_count += 1;
                    let error = error_deg(solved.steering_direction, direction);
                    assert!(error < 25.0, "pitch {pitch_deg} az {azimuth_deg} el {elevation_deg}: {error} deg");
                }
            }
        }
    }
    assert!(decided_count > 20, "the side still has to decide something, got {decided_count}");
}

#[test]
fn a_side_that_does_not_decide_cannot_stand_in_for_the_fourth_channel() {
    let mics_m = mounted_planar_array(0.0, 80.0, 0.0);
    let solve_three = |direction: [f32; 3]| {
        let config = SrpPhatConfig { half_space: HalfSpace::Upper, ..SrpPhatConfig::default() };
        let windows = far_source_windows(direction, &mics_m);
        estimate_tetrahedral_steering(&windows, &[0, 1, 2], &mics_m, SAMPLE_RATE_HZ, SOUND_SPEED_MPS, config).localization
    };
    assert!(solve_three(direction_at(0.0, 12.0)).half_space_applied);
    assert_eq!(solve_three(direction_at(150.0, 5.0)).degradation(), Some(SrpPhatDegradation::PartialArray));
}

#[test]
fn level_and_volumetric_arrays_keep_the_grid_clamp() {
    for positions_m in [mounted_planar_array(40.0, 1.0, 0.0), SIRITH_MIC_POSITIONS_M.to_vec()] {
        let channels: Vec<usize> = (0..positions_m.len()).collect();
        for requested in [HalfSpace::Upper, HalfSpace::Lower, HalfSpace::None] {
            let resolved = SolveHalfSpace::resolve(&channels, &positions_m, requested, WORLD_UP_DIRECTION);
            assert!(matches!(resolved, SolveHalfSpace::GridClamp(side) if side == requested), "{resolved:?}");
        }
    }
}

#[test]
fn a_body_frame_solve_decides_as_the_world_frame_solve_does() {
    let body_mics_m = SIRITH_PLANAR_MIC_OFFSETS_M.to_vec();
    for (yaw_deg, pitch_deg, roll_deg) in
        [(15.0, 0.0, 0.0), (15.0, 0.0, 180.0), (15.0, 35.0, 0.0), (0.0, 80.0, 0.0), (40.0, 0.0, 140.0), (0.0, 90.0, 0.0)]
    {
        let world_mics_m = mounted_planar_array(yaw_deg, pitch_deg, roll_deg);
        let rotation = mount_rotation(yaw_deg, pitch_deg, roll_deg);
        for (azimuth_deg, elevation_deg) in [(10.0, 50.0), (150.0, 5.0), (150.0, 30.0), (260.0, 70.0)] {
            let direction = direction_at(azimuth_deg, elevation_deg);
            let config = SrpPhatConfig {
                half_space: HalfSpace::Upper,
                half_space_up_direction: rotation[2].map(|axis| axis as f32),
                ..SrpPhatConfig::default()
            };
            let windows = far_source_windows(direction, &world_mics_m);
            let in_body =
                estimate_tetrahedral_steering(&windows, &CHANNELS, &body_mics_m, SAMPLE_RATE_HZ, SOUND_SPEED_MPS, config)
                    .localization;
            let in_world = solve(&world_mics_m, direction, HalfSpace::Upper);
            let context = format!("({yaw_deg}, {pitch_deg}, {roll_deg}) az {azimuth_deg} el {elevation_deg}");
            assert_eq!(in_body.half_space_applied, in_world.half_space_applied, "{context}");
            if in_body.half_space_applied {
                let body = Vector3::from(in_body.steering_direction.map(f64::from));
                let world = rotation.map(|row| Vector3::from(row).dot(&body) as f32);
                assert!(error_deg(world, direction) < BEARING_TOLERANCE_DEG, "{context}");
            }
        }
    }
}

const FOLD_PARITY_CASES_JSON: &str = include_str!("../../tests/fixtures/half_space_fold_parity_cases.json");

#[derive(serde::Deserialize)]
struct FoldCases {
    cases: Vec<FoldCase>,
}

#[derive(serde::Deserialize)]
struct FoldCase {
    name: String,
    yaw_pitch_roll_deg: [f64; 3],
    half_space: String,
    offset_m: [f64; 3],
    covariance_m2: [[f64; 3]; 3],
    expected: ExpectedFold,
}

#[derive(serde::Deserialize)]
struct ExpectedFold {
    half_space_applied: bool,
    offset_m: [f64; 3],
    covariance_m2: [[f64; 3]; 3],
}

#[test]
fn shared_fold_cases_in_the_world_and_the_body_frame() {
    let parsed: FoldCases = serde_json::from_str(FOLD_PARITY_CASES_JSON).unwrap();
    let matrix = |rows: [[f64; 3]; 3]| Matrix3::from_fn(|row, column| rows[row][column]);
    for case in &parsed.cases {
        let [yaw_deg, pitch_deg, roll_deg] = case.yaw_pitch_roll_deg;
        let world_from_body = matrix(mount_rotation(yaw_deg, pitch_deg, roll_deg));
        let world_mics_m = mounted_planar_array(yaw_deg, pitch_deg, roll_deg);
        let body_mics_m = SIRITH_PLANAR_MIC_OFFSETS_M.to_vec();
        for (frame, mics_m, frame_from_world) in
            [("world", &world_mics_m, Matrix3::identity()), ("body", &body_mics_m, world_from_body.transpose())]
        {
            let context = format!("{} ({frame})", case.name);
            let vector_f32 = |vector: Vector3<f64>| [vector.x as f32, vector.y as f32, vector.z as f32];
            let rotate = |vector: [f64; 3]| frame_from_world * Vector3::from(vector);
            let rotate_covariance = |rows| frame_from_world * matrix(rows) * frame_from_world.transpose();
            let centroid_m = Vector3::from(centroid(&CHANNELS, mics_m).map(f64::from));
            let covariance_m2 = rotate_covariance(case.covariance_m2);
            let up_direction = vector_f32(rotate([0.0, 0.0, 1.0]));
            let candidate = LocalizationCandidate {
                position_m: vector_f32(centroid_m + rotate(case.offset_m)),
                steering_direction: normalize_or_zero(vector_f32(rotate(case.offset_m))),
                position_covariance_m2: std::array::from_fn(|row| {
                    std::array::from_fn(|column| covariance_m2[(row, column)] as f32)
                }),
                range_observability: None,
                range_projection_mode: None,
                bearing_cone_covariance: false,
                is_boundary_clamped: false,
                timing_resolution_seconds: 0.0,
                residual_rms_seconds: 0.0,
                contrast_score: 1.0,
            };
            let half_space = HalfSpace::from_wire_str(&case.half_space);
            let resolved = SolveHalfSpace::resolve(&CHANNELS, mics_m, half_space, up_direction);
            assert!(matches!(resolved, SolveHalfSpace::CompareImages { .. }), "{context}: {resolved:?}");
            let (folded, applied) = resolved.fold(candidate);
            assert_eq!(applied, case.expected.half_space_applied, "{context}");
            let expected_offset_m = rotate(case.expected.offset_m);
            let offset_m = Vector3::from(folded.position_m.map(f64::from)) - centroid_m;
            assert!((offset_m - expected_offset_m).norm() < 1e-2, "{context}: {offset_m} vs {expected_offset_m}");
            assert!(error_deg(folded.steering_direction, vector_f32(expected_offset_m)) < 0.1, "{context}");
            let expected_covariance_m2 = rotate_covariance(case.expected.covariance_m2);
            for row in 0..3 {
                for column in 0..3 {
                    let (actual, expected) =
                        (f64::from(folded.position_covariance_m2[row][column]), expected_covariance_m2[(row, column)]);
                    assert!((actual - expected).abs() < 1e-2, "{context} [{row}][{column}]: {actual} vs {expected}");
                }
            }
        }
    }
}
