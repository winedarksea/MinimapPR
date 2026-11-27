//! Synthetic couple geometry: broadside, end-fire, 45°, near field.

use super::*;

const SOUND_SPEED_MPS: f64 = 343.0;
const BASELINE_M: f64 = 1.5;
/// Pick σ of a clean onset (one 24 kHz sample is 41.7 µs).
const TDOA_SIGMA_S: f64 = 30e-6;
const BASELINE_SIGMA_M: f64 = 0.02;
const ANGLE_TOLERANCE_RAD: f64 = 1e-9;

/// Node A at (−d/2, 0), B at (+d/2, 0): exact τ = (|x − A| − |x − B|) / c.
fn exact_tdoa_s(source: [f64; 2]) -> f64 {
    let a = [-BASELINE_M / 2.0, 0.0];
    let b = [BASELINE_M / 2.0, 0.0];
    let distance = |p: [f64; 2]| (source[0] - p[0]).hypot(source[1] - p[1]);
    (distance(a) - distance(b)) / SOUND_SPEED_MPS
}

fn far_source(angle_from_axis_rad: f64) -> [f64; 2] {
    let range_m = 1.0e6;
    [range_m * angle_from_axis_rad.cos(), range_m * angle_from_axis_rad.sin()]
}

fn cone(tdoa_s: f64) -> CoupleCone {
    cone_from_tdoa(tdoa_s, TDOA_SIGMA_S, BASELINE_M, BASELINE_SIGMA_M, SOUND_SPEED_MPS, &CoupleBearingConfig::default()).expect("cone")
}

#[test]
fn broadside_call_is_ninety_degrees_with_no_nearer_end() {
    let result = cone(exact_tdoa_s(far_source(std::f64::consts::FRAC_PI_2)));
    assert!((result.cone_angle_rad - std::f64::consts::FRAC_PI_2).abs() < 1e-6);
    assert_eq!(result.nearer_end, None, "τ within σ of zero: either end fits");
    // dθ/dτ = c / d at broadside.
    let expected_sigma = SOUND_SPEED_MPS * TDOA_SIGMA_S / BASELINE_M;
    assert!((result.cone_sigma_rad - expected_sigma).abs() < 1e-6);
}

#[test]
fn forty_five_degrees_toward_b_and_toward_a() {
    let toward_b = cone(exact_tdoa_s(far_source(std::f64::consts::FRAC_PI_4)));
    assert!((toward_b.cone_angle_rad - std::f64::consts::FRAC_PI_4).abs() < 1e-5);
    assert_eq!(toward_b.nearer_end, Some(CoupleEnd::NodeB));
    let toward_a = cone(exact_tdoa_s(far_source(3.0 * std::f64::consts::FRAC_PI_4)));
    assert!((toward_a.cone_angle_rad - 3.0 * std::f64::consts::FRAC_PI_4).abs() < 1e-5);
    assert_eq!(toward_a.nearer_end, Some(CoupleEnd::NodeA));
}

#[test]
fn end_fire_is_on_the_axis_with_a_bounded_sigma_and_noise_past_the_end_is_clamped() {
    let end_fire = cone(BASELINE_M / SOUND_SPEED_MPS);
    assert!(end_fire.cone_angle_rad.abs() < ANGLE_TOLERANCE_RAD);
    assert_eq!(end_fire.nearer_end, Some(CoupleEnd::NodeB));
    assert!(end_fire.cone_sigma_rad.is_finite() && end_fire.cone_sigma_rad < 0.3, "σ {}", end_fire.cone_sigma_rad);
    let slightly_past = cone((BASELINE_M + 0.01) / SOUND_SPEED_MPS);
    assert!(slightly_past.cone_angle_rad.abs() < ANGLE_TOLERANCE_RAD);
    let config = CoupleBearingConfig::default();
    let impossible = cone_from_tdoa((2.0 * BASELINE_M) / SOUND_SPEED_MPS, TDOA_SIGMA_S, BASELINE_M, BASELINE_SIGMA_M, SOUND_SPEED_MPS, &config);
    assert!(impossible.is_err(), "a TDOA twice the baseline is a wrong pick, not an end-fire call");
}

#[test]
fn near_field_hyperbola_passes_through_the_true_source_and_the_far_field_angle_is_its_asymptote() {
    for source in [[1.2, 1.4], [-0.9, 0.7], [0.3, 2.5], [2.0, 0.2]] {
        let tdoa_s = exact_tdoa_s(source);
        let path_difference_m = SOUND_SPEED_MPS * tdoa_s;
        let range_m = source[0].hypot(source[1]);
        let point = couple_frame_hyperbola_point(path_difference_m, BASELINE_M, range_m).expect("on branch");
        assert!((point[0] - source[0]).abs() < 1e-9 && (point[1] - source[1]).abs() < 1e-9, "{point:?} vs {source:?}");
        let far = couple_frame_hyperbola_point(path_difference_m, BASELINE_M, 1.0e7).expect("far");
        let asymptote = far[1].atan2(far[0]);
        assert!((asymptote - cone(tdoa_s).cone_angle_rad).abs() < 1e-6);
    }
}

#[test]
fn robust_combination_drops_an_echo_pick_and_floors_sigma() {
    let config = CoupleBearingConfig::default();
    let mut picks: Vec<PairTdoaPick> = [1.00e-3, 1.01e-3, 0.99e-3, 1.02e-3].iter().map(|&tdoa_s| PairTdoaPick::unambiguous(tdoa_s, 0.8)).collect();
    picks.push(PairTdoaPick::unambiguous(-2.5e-3, 0.5));
    picks.push(PairTdoaPick::unambiguous(0.0, config.minimum_pair_peak_value / 2.0));
    let combined = combine_pair_picks(&picks, &config).expect("combined");
    let (tdoa_s, sigma_s, count) = (combined.tdoa_s, combined.sigma_s, combined.contributing_onset_frames);
    assert_eq!(count, 4);
    assert!((tdoa_s - 1.005e-3).abs() < 1e-6);
    assert!(sigma_s >= config.pick_sigma_floor_s);
    assert!(combine_pair_picks(&[], &config).is_none());
}
