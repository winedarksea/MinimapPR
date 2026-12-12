//! Joint-coverage pair rule and coverage weights (`dsp_solve_pair_coverage.rs`).
//! Layout (see `dsp_solve_pair_admission_tests`): tetra-a 0-1, point-b 2,
//! point-c 3 (1 cm from point-b: pair 2-3 baseline-excluded), point-d 4
//! (rate-mismatched, layout-excluded).

use minimappr_core::localization_sensor_entry::SolveExclusionReason;

use super::super::dsp_solve_pair_admission_tests::{
    exclusions, gps_locked_clocks, layout, ALL_RATE_MATCHED,
};
use super::*;

const RATE_HZ: u32 = 16_000;
const WINDOW_SAMPLES: usize = 1_600;

fn state(gaps: &[(usize, usize)]) -> LocalizationChannelState {
    LocalizationChannelState {
        coverage_mask: (0..WINDOW_SAMPLES)
            .map(|index| {
                !gaps
                    .iter()
                    .any(|(start, length)| (*start..start + length).contains(&index))
            })
            .collect(),
        window: vec![0.0; WINDOW_SAMPLES],
        ..LocalizationChannelState::default()
    }
}

/// Channels 0-3 with the given gaps; channel 4 (layout-excluded) has no window.
fn channel_states(gaps_by_channel: [&[(usize, usize)]; 4]) -> Vec<LocalizationChannelState> {
    let mut states: Vec<LocalizationChannelState> =
        gaps_by_channel.iter().map(|gaps| state(gaps)).collect();
    states.push(LocalizationChannelState::default());
    states
}

fn admission_after_rule(
    states: &[LocalizationChannelState],
    config: &LocalizationSolveConfig,
) -> SolvePairAdmission {
    let mut admission = SolvePairAdmission::compute(
        &layout("tetra-a"),
        &ALL_RATE_MATCHED,
        &gps_locked_clocks(),
        config,
    );
    admission.exclude_low_joint_coverage_pairs(&layout("tetra-a"), states, config, RATE_HZ);
    admission
}

#[test]
fn a_gapless_solve_keeps_its_admission_and_unit_weights() {
    let config = LocalizationSolveConfig::default();
    let before = SolvePairAdmission::compute(
        &layout("tetra-a"),
        &ALL_RATE_MATCHED,
        &gps_locked_clocks(),
        &config,
    );
    let after = admission_after_rule(&channel_states([&[], &[], &[], &[]]), &config);
    assert_eq!(after, before);
    assert_eq!(after.pair_weight(0, 2), 1.0);
    assert_eq!(after.pair_coverage_counts(), None);
}

#[test]
fn disjoint_gaps_that_each_pass_alone_exclude_their_pair_and_weight_the_rest() {
    // Channels 0 and 2 each keep 90 %; together only 80 %.
    let states = channel_states([&[(100, 160)], &[], &[(900, 160)], &[]]);
    let admission = admission_after_rule(&states, &LocalizationSolveConfig::default());
    assert_eq!(
        exclusions(&admission),
        [
            (2, 3, SolveExclusionReason::PairBaselineBelowMinimum),
            (0, 2, SolveExclusionReason::CoverageBelowThreshold),
        ]
    );
    assert_eq!(admission.solve_sensor_indices(), [0, 1, 2, 3]);
    assert_eq!(admission.pair_weight(0, 1), 0.9);
    assert_eq!(admission.pair_weight(1, 2), 0.9);
    assert_eq!(admission.pair_weight(1, 3), 1.0);
    // Down-weighted: 0-1, 0-3, 1-2 (0.9 each); 2-3 is baseline-excluded.
    assert_eq!(admission.pair_coverage_counts(), Some((1, 3)));
}

#[test]
fn dilation_can_disconnect_a_sensor_from_the_solve() {
    // Point-b keeps 92.5 % alone, but its three 40-sample gaps dilated by 20 ms
    // (320 samples) cover 1080 of 1600 samples; its only other pair (2-3)
    // is baseline-excluded, so it leaves the connected solve.
    let states = channel_states([&[], &[], &[(0, 40), (600, 40), (1200, 40)], &[]]);
    let config = LocalizationSolveConfig {
        localization_pair_coverage_gap_dilation_seconds: 0.02,
        ..LocalizationSolveConfig::default()
    };
    let admission = admission_after_rule(&states, &config);
    assert_eq!(
        exclusions(&admission),
        [
            (2, 3, SolveExclusionReason::PairBaselineBelowMinimum),
            (0, 2, SolveExclusionReason::CoverageBelowThreshold),
            (1, 2, SolveExclusionReason::CoverageBelowThreshold),
        ]
    );
    assert_eq!(admission.solve_sensor_indices(), [0, 1, 3]);
}

#[test]
fn the_pair_floor_is_configurable_apart_from_the_channel_gate() {
    let states = channel_states([&[(100, 160)], &[], &[(900, 160)], &[]]);
    let config = LocalizationSolveConfig {
        localization_pair_min_covered_fraction: 0.75,
        ..LocalizationSolveConfig::default()
    };
    let admission = admission_after_rule(&states, &config);
    assert!(admission.admits_pair(0, 2));
    assert_eq!(admission.pair_weight(0, 2), 0.8);
}

#[test]
fn a_reporter_channel_left_without_any_admitted_pair_leaves_the_solve() {
    // Reporter channel 0's gap is disjoint from the shared gap of 1-3:
    // every pair of 0 keeps 80 %, the others 90 %.
    let shared_gap: &[(usize, usize)] = &[(900, 160)];
    let states = channel_states([&[(100, 160)], shared_gap, shared_gap, shared_gap]);
    let admission = admission_after_rule(&states, &LocalizationSolveConfig::default());
    assert!(!admission.admits_pair(0, 1) && !admission.admits_pair(0, 3));
    assert_eq!(admission.solve_sensor_indices(), [1, 2, 3]);
}

#[test]
fn a_zero_floor_still_refuses_a_pair_sharing_no_audio() {
    let states = channel_states([&[(0, 800)], &[(800, 800)], &[], &[]]);
    let config = LocalizationSolveConfig {
        localization_pair_min_covered_fraction: 0.0,
        ..LocalizationSolveConfig::default()
    };
    let admission = admission_after_rule(&states, &config);
    assert!(!admission.admits_pair(0, 1));
    assert!(admission.admits_pair(0, 2));
    assert_eq!(admission.pair_weight(0, 2), 0.5);
}
