use super::*;
use crate::gcc_phat::pair_max_tau_s;

/// Shared with `tests/test_pair_search_window.py`: both languages reproduce
/// every case (Rust in f32).
const CASES_JSON: &str = include_str!("../../tests/fixtures/pair_search_window_cases.json");
const RELATIVE_TOLERANCE: f64 = 1.0e-6;

fn cases() -> Vec<serde_json::Value> {
    let parsed: serde_json::Value = serde_json::from_str(CASES_JSON).expect("cases JSON");
    parsed["cases"].as_array().expect("cases array").clone()
}

fn number(case: &serde_json::Value, key: &str) -> f64 {
    case[key].as_f64().unwrap_or_else(|| panic!("{key} is a number"))
}

#[test]
fn pair_max_tau_matches_the_shared_cases() {
    for case in cases() {
        let margin_seconds = case["clock_margin_sigma"].as_f64().map_or(0.0, |sigma| {
            CrossNodeClockSearchMargin {
                clock_margin_sigma: sigma as f32,
                clock_margin_max_seconds: number(&case, "clock_margin_max_seconds") as f32,
            }
            .margin_seconds(number(&case, "pair_clock_uncertainty_seconds") as f32)
        });
        let window_seconds = pair_max_tau_s(
            [0.0, 0.0, 0.0],
            [number(&case, "baseline_m") as f32, 0.0, 0.0],
            number(&case, "sample_rate_hz") as u32,
            number(&case, "sound_speed_mps") as f32,
            margin_seconds,
        );
        let expected = number(&case, "expected_max_tau_seconds");
        assert!(
            (f64::from(window_seconds) - expected).abs() <= RELATIVE_TOLERANCE * expected,
            "{}: rust {window_seconds} vs python {expected}",
            case["name"]
        );
    }
}

#[test]
fn margin_needs_two_clocks() {
    let clock_index_by_channel = [0, 0, 1, 1];
    let clock_offset_std_seconds = [0.002, 0.002];
    let margins = ChannelPairClockMargins {
        clocks: Some(ChannelClockOffsets {
            clock_index_by_channel: &clock_index_by_channel,
            clock_offset_std_seconds: &clock_offset_std_seconds,
        }),
        margin: CrossNodeClockSearchMargin::default(),
    };
    assert_eq!(margins.seconds(0, 1), 0.0);
    let expected = 3.0 * 0.002_f32.hypot(0.002);
    assert!((margins.seconds(1, 2) - expected).abs() < 1e-9);
    let without_clocks = ChannelPairClockMargins { clocks: None, ..margins };
    assert_eq!(without_clocks.seconds(1, 2), 0.0);
}

#[test]
fn margin_is_capped() {
    let margin = CrossNodeClockSearchMargin::default();
    assert_eq!(margin.margin_seconds(0.05), DEFAULT_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS);
    assert_eq!(margin.margin_seconds(f32::NAN), 0.0);
    assert_eq!(margin.margin_seconds(-1.0), 0.0);
}

/// Two single-mic nodes 10 m apart; node 1's clock reads 4 ms late (1.4
/// sigma of two 2 ms clocks), so the measured lag is past `baseline / c`.
fn two_clock_solve_lag_seconds(margin: CrossNodeClockSearchMargin) -> (f32, f32) {
    use crate::srp_phat::{
        estimate_tetrahedral_steering_with_solve_constraints, SolveChannelConstraints,
        SrpPhatConfig,
    };
    const SAMPLE_RATE_HZ: u32 = 16_000;
    const SOUND_SPEED_MPS: f32 = 343.0;
    const BASELINE_M: f32 = 10.0;
    const CLOCK_OFFSET_SECONDS: f32 = 0.004;
    let delay_samples =
        ((BASELINE_M / SOUND_SPEED_MPS + CLOCK_OFFSET_SECONDS) * SAMPLE_RATE_HZ as f32).round() as usize;
    let mut seed = 0x1234_5678_u32;
    let source: Vec<f32> = (0..SAMPLE_RATE_HZ as usize + delay_samples)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect();
    let early = source[delay_samples..].to_vec();
    let late = source[..SAMPLE_RATE_HZ as usize].to_vec();
    let clock_index_by_channel = [0, 1];
    let clock_offset_std_seconds = [0.002, 0.002];
    let evaluation = estimate_tetrahedral_steering_with_solve_constraints(
        &[early, late],
        &[0, 1],
        &[[0.0, 0.0, 0.0], [BASELINE_M, 0.0, 0.0]],
        SAMPLE_RATE_HZ,
        SOUND_SPEED_MPS,
        SrpPhatConfig {
            cross_node_clock_search_margin: margin,
            ..SrpPhatConfig::default()
        },
        SolveChannelConstraints {
            channel_clock_offsets: Some(ChannelClockOffsets {
                clock_index_by_channel: &clock_index_by_channel,
                clock_offset_std_seconds: &clock_offset_std_seconds,
            }),
            array_index_by_channel: Some(&clock_index_by_channel),
            ..SolveChannelConstraints::default()
        },
    );
    let measured = evaluation.pair_tdoas[0].tdoa.lag_seconds.abs();
    (measured, delay_samples as f32 / SAMPLE_RATE_HZ as f32)
}

#[test]
fn srp_solve_finds_a_clock_shifted_lag_inside_the_margin() {
    let (with_margin, offset_lag) = two_clock_solve_lag_seconds(CrossNodeClockSearchMargin::default());
    assert!((with_margin - offset_lag).abs() < 0.5 / 16_000.0, "{with_margin} vs {offset_lag}");
    let (physical_only, _) = two_clock_solve_lag_seconds(CrossNodeClockSearchMargin {
        clock_margin_sigma: 0.0,
        ..CrossNodeClockSearchMargin::default()
    });
    assert!(physical_only <= 10.0 / 343.0 + 1.0 / 16_000.0 + 1e-6, "{physical_only}");
    assert!((physical_only - offset_lag).abs() > 0.003);
}
