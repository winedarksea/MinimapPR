//! `SrpPhatConfig::cone_radial_std_floor_m` sets the bearing-cone radial std
//! floor of a far-field (range-unobservable) single-array SRP solve.

use minimappr_core::range_projection::CONE_RADIAL_STD_RANGE_MULTIPLIER;
use minimappr_core::srp_phat::{estimate_tetrahedral_steering, SrpPhatConfig};

const SAMPLE_RATE_HZ: u32 = 48_000;
const SOUND_SPEED_MPS: f32 = 343.2;
const WINDOW_SAMPLES: usize = 4_096;
const MICS_M: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]];

fn pseudo_random(len: usize) -> Vec<f64> {
    let mut seed = 0x2468_ace1_u32;
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f64::from(seed as i32) / f64::from(i32::MAX)
        })
        .collect()
}

/// `source` delayed by `delay_samples` (fractional) via a windowed-sinc kernel.
fn delayed(source: &[f64], delay_samples: f64) -> Vec<f32> {
    const HALF_TAPS: isize = 32;
    (0..source.len())
        .map(|index| {
            let centre = index as f64 - delay_samples;
            let base = centre.floor() as isize;
            let mut sum = 0.0;
            for tap in (base - HALF_TAPS)..=(base + HALF_TAPS) {
                if tap < 0 || tap as usize >= source.len() {
                    continue;
                }
                let x = centre - tap as f64;
                let sinc = if x.abs() < 1e-12 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
                let window = 0.5 * (1.0 + (std::f64::consts::PI * x / (HALF_TAPS as f64 + 1.0)).cos());
                sum += source[tap as usize] * sinc * window;
            }
            sum as f32
        })
        .collect()
}

fn far_source_channels() -> Vec<Vec<f32>> {
    let source = pseudo_random(WINDOW_SAMPLES);
    let direction = {
        let raw = [0.8_f64, -0.5, 0.33];
        let norm = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
        raw.map(|component| component / norm)
    };
    // Plane wave from 400 m: each mic hears it earlier by d·u / c.
    MICS_M
        .iter()
        .map(|mic| {
            let lead_s = (f64::from(mic[0]) * direction[0] + f64::from(mic[1]) * direction[1] + f64::from(mic[2]) * direction[2])
                / f64::from(SOUND_SPEED_MPS);
            delayed(&source, 40.0 - lead_s * f64::from(SAMPLE_RATE_HZ))
        })
        .collect()
}

fn largest_std_m(covariance: [[f32; 3]; 3]) -> f32 {
    // The cone is tight laterally and wide radially: the largest diagonal
    // bound is at most the radial std, and the trace is dominated by it.
    (covariance[0][0] + covariance[1][1] + covariance[2][2]).sqrt()
}

struct ConeSolve {
    range_projection_mode: Option<String>,
    fitted_range_m: f32,
    radial_std_m: f32,
}

fn solve(cone_radial_std_floor_m: f32) -> ConeSolve {
    solve_with(cone_radial_std_floor_m, SrpPhatConfig::default())
}

fn solve_with(cone_radial_std_floor_m: f32, mut config: SrpPhatConfig) -> ConeSolve {
    config.grid_resolution_m = 0.05;
    config.search_padding_m = 0.3;
    // A tight prior, so only the fitted range and the floor can set the std.
    config.range_prior_m = Some(5.0);
    config.range_prior_std_m = Some(10.0);
    config.cone_radial_std_floor_m = cone_radial_std_floor_m;
    let evaluation = estimate_tetrahedral_steering(&far_source_channels(), &[0, 1, 2, 3], &MICS_M, SAMPLE_RATE_HZ, SOUND_SPEED_MPS, config);
    let localization = evaluation.localization;
    let position_m = localization.position_m.expect("far-field position");
    let from_centroid_m: Vec<f32> = (0..3)
        .map(|axis| position_m[axis] - MICS_M.iter().map(|mic| mic[axis]).sum::<f32>() / MICS_M.len() as f32)
        .collect();
    ConeSolve {
        range_projection_mode: localization.range_projection_mode,
        fitted_range_m: from_centroid_m.iter().map(|offset| offset * offset).sum::<f32>().sqrt(),
        radial_std_m: largest_std_m(localization.position_covariance_m2.expect("far-field cone covariance")),
    }
}

/// The fitted range of a 400 m source seen by a 5 cm array is noise anywhere up to
/// `far_field_max_range_m`, so no fixed std holds for the default floor: each floor is
/// checked against the documented "loosest term" of the range that was fitted.
#[test]
fn the_configured_floor_sets_the_far_field_cone_radial_std() {
    let default_config = SrpPhatConfig::default();
    let largest_range_term_m = CONE_RADIAL_STD_RANGE_MULTIPLIER as f32 * default_config.far_field_max_range_m;
    let floor_above_range_term_m = largest_range_term_m + 500.0;
    for floor_m in [30.0, default_config.cone_radial_std_floor_m, floor_above_range_term_m] {
        let solved = solve(floor_m);
        assert_eq!(solved.range_projection_mode.as_deref(), Some("range_asymptotic"));
        let expected_std_m = floor_m.max(CONE_RADIAL_STD_RANGE_MULTIPLIER as f32 * solved.fitted_range_m);
        assert!(
            (solved.radial_std_m - expected_std_m).abs() < 0.01 * expected_std_m,
            "floor {floor_m} m, fitted range {} m: std {} m, expected {expected_std_m} m",
            solved.fitted_range_m,
            solved.radial_std_m
        );
    }
    // Above every possible range term, the floor alone sets the std.
    let floored_std_m = solve(floor_above_range_term_m).radial_std_m;
    assert!((floored_std_m - floor_above_range_term_m).abs() < 0.01 * floor_above_range_term_m, "floored std {floored_std_m}");
}

/// The noisy fitted range above can hide any floor below it. Capping the range at 5 m
/// leaves the floor as the loosest term, so a lowered floor must lower the std.
#[test]
fn each_floor_sets_the_std_when_the_range_term_is_small() {
    assert_eq!(SrpPhatConfig::default().cone_radial_std_floor_m, 200.0);
    for floor_m in [30.0, 200.0, 1500.0] {
        // `SrpPhatConfig` is `#[non_exhaustive]`: start from the default.
        let mut config = SrpPhatConfig::default();
        // The larger of the two is the effective maximum.
        config.far_field_default_range_m = 5.0;
        config.far_field_max_range_m = 5.0;
        let solved = solve_with(floor_m, config);
        assert_eq!(solved.range_projection_mode.as_deref(), Some("range_asymptotic"));
        assert!((solved.radial_std_m - floor_m).abs() < 0.01 * floor_m, "floor {floor_m} m: std {} m", solved.radial_std_m);
    }
}
