//! `SrpPhatConfig::cone_radial_std_floor_m` sets the bearing-cone radial std
//! floor of a far-field (range-unobservable) single-array SRP solve.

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

fn solve(cone_radial_std_floor_m: f32) -> (Option<String>, f32) {
    // `SrpPhatConfig` is `#[non_exhaustive]`: start from the default.
    let mut config = SrpPhatConfig::default();
    config.grid_resolution_m = 0.05;
    config.search_padding_m = 0.3;
    // A short amplitude-style projection with a 10 m std: the default 200 m
    // floor is then the loosest term.
    config.range_prior_m = Some(5.0);
    config.range_prior_std_m = Some(10.0);
    config.cone_radial_std_floor_m = cone_radial_std_floor_m;
    let evaluation = estimate_tetrahedral_steering(&far_source_channels(), &[0, 1, 2, 3], &MICS_M, SAMPLE_RATE_HZ, SOUND_SPEED_MPS, config);
    let localization = evaluation.localization;
    let covariance = localization.position_covariance_m2.expect("far-field cone covariance");
    (localization.range_projection_mode, largest_std_m(covariance))
}

#[test]
fn the_configured_floor_sets_the_far_field_cone_radial_std() {
    let (default_mode, default_std_m) = solve(SrpPhatConfig::default().cone_radial_std_floor_m);
    let (lowered_mode, lowered_std_m) = solve(30.0);
    assert_eq!(default_mode.as_deref(), Some("range_asymptotic"));
    assert_eq!(lowered_mode, default_mode);
    assert!((default_std_m - 200.0).abs() < 1.0, "default floor std {default_std_m}");
    // Below 200 m the 4x fitted-range term takes over, never under the floor.
    assert!(lowered_std_m >= 30.0 - 1.0 && lowered_std_m < default_std_m - 10.0, "lowered floor std {lowered_std_m}");
}
