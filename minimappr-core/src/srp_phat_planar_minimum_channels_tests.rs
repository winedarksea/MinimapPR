//! Geometry-derived minimum solving channels: a 3-mic planar triangle with a
//! half-space solves; without one, or as 3 of a tetra's 4, it degrades.

use super::*;

const SAMPLE_RATE_HZ: u32 = 16_000;
const WINDOW_SAMPLES: usize = 1_024;
const SOUND_SPEED_MPS: f32 = 343.2;
/// Equilateral triangle, 5 cm sides, level at z = 0.
const TRIANGLE_MICS_M: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.025, 0.0433, 0.0]];
const TETRA_MICS_M: [[f32; 3]; 4] = [
    [0.0, 0.050, 0.0],
    [0.0433, 0.025, 0.0],
    [0.0, 0.0, 0.0],
    [0.02165, 0.025, 0.04082],
];

fn white_noise(mut seed: u32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 as f32) / (i32::MAX as f32)
        })
        .collect()
}

/// Broadband point source; each channel is the source delayed (linear
/// interpolation) by its path length relative to the nearest mic.
fn point_source_windows(source_position_m: [f32; 3], mics_m: &[[f32; 3]]) -> Vec<Vec<f32>> {
    let delays_samples: Vec<f32> = mics_m
        .iter()
        .map(|mic| {
            euclidean_distance(source_position_m, *mic) / SOUND_SPEED_MPS * SAMPLE_RATE_HZ as f32
        })
        .collect();
    let earliest = delays_samples.iter().copied().fold(f32::INFINITY, f32::min);
    let source = white_noise(0x1234_5678, WINDOW_SAMPLES + 64);
    delays_samples
        .iter()
        .map(|delay| {
            let relative_delay = delay - earliest;
            (0..WINDOW_SAMPLES)
                .map(|index| {
                    let source_index = index as f32 + 32.0 - relative_delay;
                    let lower = source_index.floor() as usize;
                    let fraction = source_index - lower as f32;
                    source[lower] * (1.0 - fraction) + source[lower + 1] * fraction
                })
                .collect()
        })
        .collect()
}

fn angle_between_deg(a: [f32; 3], b: [f32; 3]) -> f32 {
    let cosine = dot(normalize_or_zero(a), normalize_or_zero(b)).clamp(-1.0, 1.0);
    cosine.acos().to_degrees()
}

fn solve_triangle(source_position_m: [f32; 3], half_space: HalfSpace) -> SrpPhatEvaluation {
    let windows = point_source_windows(source_position_m, &TRIANGLE_MICS_M);
    estimate_tetrahedral_steering(
        &windows,
        &[0, 1, 2],
        &TRIANGLE_MICS_M,
        SAMPLE_RATE_HZ,
        SOUND_SPEED_MPS,
        SrpPhatConfig {
            half_space,
            ..SrpPhatConfig::default()
        },
    )
}

#[test]
fn planar_triangle_with_half_space_solves_the_bearing() {
    for source_position_m in [[1.2, 0.8, 0.9], [8.0, 6.0, 4.0]] {
        assert_planar_triangle_bearing(source_position_m);
    }
}

fn assert_planar_triangle_bearing(source_position_m: [f32; 3]) {
    let evaluation = solve_triangle(source_position_m, HalfSpace::Upper);
    let localization = &evaluation.localization;
    assert_eq!(localization.resolved_algorithm, SRP_PHAT_ALGORITHM);
    assert!(localization.degradation().is_none());
    assert!(localization.confidence > 0.0);
    let position_m = localization
        .position_m
        .expect("planar solve yields a position");
    assert!(
        position_m[2] >= 0.0,
        "half-space upper keeps z >= 0: {position_m:?}"
    );
    let array_centroid_m = centroid(&[0, 1, 2], &TRIANGLE_MICS_M);
    let true_direction = sub(source_position_m, array_centroid_m);
    let error_deg = angle_between_deg(localization.steering_direction, true_direction);
    assert!(
        error_deg < 10.0,
        "bearing error {error_deg:.2} deg, steering {:?}",
        localization.steering_direction
    );
    let azimuth = |v: [f32; 3]| v[1].atan2(v[0]).to_degrees();
    let azimuth_error_deg =
        (azimuth(localization.steering_direction) - azimuth(true_direction)).abs();
    assert!(
        azimuth_error_deg < 5.0,
        "azimuth error {azimuth_error_deg:.2} deg"
    );
    // Two TDOAs fix a curve, not a point: a single array's bearing only.
    assert_eq!(
        localization.range_projection_mode.as_deref(),
        Some(RANGE_ASYMPTOTIC)
    );
    assert!(localization.confidence <= confidence_cap_for_mode(Some(RANGE_ASYMPTOTIC)).unwrap());
}

#[test]
fn planar_triangle_without_half_space_stays_partial_array() {
    let evaluation = solve_triangle([1.2, 0.8, 0.9], HalfSpace::None);
    assert_eq!(
        evaluation.localization.degradation(),
        Some(SrpPhatDegradation::PartialArray)
    );
    assert!(evaluation.localization.position_m.is_none());
    assert_eq!(evaluation.pair_tdoas.len(), 3);
}

#[test]
fn three_of_a_tetra_stay_partial_array_even_with_a_half_space() {
    let windows = point_source_windows([0.20, 0.10, 0.15], &TETRA_MICS_M);
    let evaluation = estimate_tetrahedral_steering(
        &windows,
        &[0, 1, 2],
        &TETRA_MICS_M,
        SAMPLE_RATE_HZ,
        SOUND_SPEED_MPS,
        SrpPhatConfig {
            half_space: HalfSpace::Upper,
            ..SrpPhatConfig::default()
        },
    );
    assert_eq!(
        evaluation.localization.degradation(),
        Some(SrpPhatDegradation::PartialArray)
    );
}

#[test]
fn minimum_follows_the_full_array_not_the_active_subset() {
    // Five coplanar mics (pentagon, 4 cm radius) with two dropped: still planar.
    let pentagon_m: Vec<[f32; 3]> = (0..5)
        .map(|index| {
            let angle = index as f32 * std::f32::consts::TAU / 5.0;
            [0.04 * angle.cos(), 0.04 * angle.sin(), 1.5]
        })
        .collect();
    assert_eq!(
        minimum_solving_channels(&[0, 2, 3], &pentagon_m, None, HalfSpace::Lower),
        PLANAR_HALF_SPACE_MINIMUM_SOLVING_CHANNELS
    );
    assert_eq!(
        minimum_solving_channels(&[0, 2, 3], &pentagon_m, None, HalfSpace::None),
        GENERAL_ARRAY_MINIMUM_SOLVING_CHANNELS
    );
    assert_eq!(
        minimum_solving_channels(&[0, 1, 2], &TETRA_MICS_M, None, HalfSpace::Upper),
        GENERAL_ARRAY_MINIMUM_SOLVING_CHANNELS
    );
    // A collinear active trio cannot fold its cone with a half-space.
    let line_plus_one_m = [
        [0.0, 0.0, 0.0],
        [0.02, 0.0, 0.0],
        [0.04, 0.0, 0.0],
        [0.02, 0.04, 0.0],
    ];
    assert_eq!(
        minimum_solving_channels(&[0, 1, 2], &line_plus_one_m, None, HalfSpace::Upper),
        GENERAL_ARRAY_MINIMUM_SOLVING_CHANNELS
    );
    // With array indices, only the active channels' own array counts: a planar
    // node next to a tetra in one buffer still solves on three.
    let mut mixed_m = TRIANGLE_MICS_M.to_vec();
    mixed_m.extend_from_slice(&TETRA_MICS_M.map(|mic| [mic[0] + 5.0, mic[1], mic[2]]));
    let array_index = [0, 0, 0, 1, 1, 1, 1];
    assert_eq!(
        minimum_solving_channels(&[0, 1, 2], &mixed_m, Some(&array_index), HalfSpace::Upper),
        PLANAR_HALF_SPACE_MINIMUM_SOLVING_CHANNELS
    );
    assert_eq!(
        minimum_solving_channels(&[0, 1, 2], &mixed_m, None, HalfSpace::Upper),
        GENERAL_ARRAY_MINIMUM_SOLVING_CHANNELS
    );
}
