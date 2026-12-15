//! Clock pair weights through a step holdoff: tetra-b rejoins after a
//! timestamp step onto a wrong time (a persistent offset its re-anchor
//! followed), so its cross-node lags are biased until a true recovery.

use super::super::dsp_solve_pair_admission_tests::{
    assessment, clocks, point_source_windows_with_clock_offsets, two_tetra_layout, BOTH_TETRAS,
    RATE_HZ, SOUND_SPEED_MPS,
};
use super::*;
use crate::{
    dsp_worker::{NodeClockAssessments, SolveSensorLayout},
    localization_solve_config::LocalizationSolveConfig,
    srp_phat::{
        estimate_tetrahedral_steering_with_solve_constraints, SolveChannelConstraints,
        SrpPhatConfig, SrpPhatEvaluation, SrpPhatLocalization,
    },
};
use minimappr_core::localization_sensor_entry::NodeTimeQuality;

const INTERPOLATION_FACTOR: usize = 4;
const NODE_SPREAD_M: f64 = 8.0;
const SOURCE_M: [f32; 3] = [5.0, 1.5, 0.8];
const GPS_SIGMA_S: f64 = 1.0e-6;
/// `localization_clock_ntp_disciplined_uncertainty_seconds` default.
const NTP_SIGMA_S: f64 = 2.0e-3;
/// The wrong step: tetra-b's packet time sits this far from true time.
const PERSISTENT_OFFSET_S: f32 = 0.003;
/// Step penalty = step size, held for the recovery holdoff.
const STEP_PENALTY_SIGMA_S: f64 = 0.003;

fn weighting_config(enabled: bool) -> LocalizationSolveConfig {
    LocalizationSolveConfig {
        localization_clock_pair_weighting_enabled: enabled,
        ..LocalizationSolveConfig::default()
    }
}

fn clocks_with_tetra_b_sigma(tetra_b_sigma_s: f64) -> NodeClockAssessments {
    clocks(&[
        assessment("tetra-a", NodeTimeQuality::GpsLocked, GPS_SIGMA_S, false),
        assessment("tetra-b", NodeTimeQuality::GpsLocked, tetra_b_sigma_s, false),
    ])
}

/// Two tetras on NTP: tetra-a steady at the class default, tetra-b at
/// `tetra_b_sigma_s` (the default, or a step penalty above it).
fn ntp_clocks_with_tetra_b_sigma(tetra_b_sigma_s: f64) -> NodeClockAssessments {
    clocks(&[
        assessment("tetra-a", NodeTimeQuality::NtpDisciplined, NTP_SIGMA_S, false),
        assessment("tetra-b", NodeTimeQuality::NtpDisciplined, tetra_b_sigma_s, false),
    ])
}

fn layout() -> SolveSensorLayout {
    two_tetra_layout("tetra-a", NODE_SPREAD_M)
}

fn admission(node_clock: &NodeClockAssessments, weighting_enabled: bool) -> SolvePairAdmission {
    SolvePairAdmission::compute(
        &layout(),
        &BOTH_TETRAS,
        node_clock,
        &weighting_config(weighting_enabled),
    )
}

/// The sidecar's SRP call (`dsp_compute_srp_solve.rs`) on synthetic windows.
fn solve(admission: &SolvePairAdmission, tetra_b_clock_offset_s: f32) -> SrpPhatLocalization {
    let clock_pair_weights = admission.clock_pair_weights(RATE_HZ, INTERPOLATION_FACTOR);
    let pair_weight =
        |a: usize, b: usize| admission.solve_pair_weight(clock_pair_weights.as_ref(), a, b);
    evaluate(admission, tetra_b_clock_offset_s, Some(&pair_weight)).localization
}

fn evaluate(
    admission: &SolvePairAdmission,
    tetra_b_clock_offset_s: f32,
    pair_weight: Option<&dyn Fn(usize, usize) -> f32>,
) -> SrpPhatEvaluation {
    let layout = layout();
    let clock_offsets_s: Vec<f32> = layout
        .sensors
        .iter()
        .map(|sensor| {
            if sensor.node_id == "tetra-b" {
                tetra_b_clock_offset_s
            } else {
                0.0
            }
        })
        .collect();
    let windows =
        point_source_windows_with_clock_offsets(SOURCE_M, &layout.positions_m, &clock_offsets_s);
    let admits_pair = |a: usize, b: usize| admission.admits_pair(a, b);
    estimate_tetrahedral_steering_with_solve_constraints(
        &windows,
        admission.solve_sensor_indices(),
        &layout.positions_m,
        RATE_HZ,
        SOUND_SPEED_MPS,
        {
            let mut config = SrpPhatConfig::default();
            config.interp_factor = INTERPOLATION_FACTOR;
            config
        },
        SolveChannelConstraints {
            admitted_pair_filter: Some(&admits_pair),
            channel_clock_offsets: Some(admission.channel_clock_offsets()),
            channel_node_position_std: Some(admission.channel_node_position_std()),
            array_index_by_channel: Some(admission.sensor_node_indices()),
            pair_weight,
        },
    )
}

fn position_error_m(localization: &SrpPhatLocalization) -> f32 {
    let position_m = localization.position_m.expect("a position");
    (0..3)
        .map(|axis| (position_m[axis] - SOURCE_M[axis]).powi(2))
        .sum::<f32>()
        .sqrt()
}

fn covariance_trace_m2(localization: &SrpPhatLocalization) -> f32 {
    let covariance = localization.position_covariance_m2.expect("a covariance");
    covariance[0][0] + covariance[1][1] + covariance[2][2]
}

#[test]
fn the_flag_off_solve_has_no_clock_weights() {
    let admission = admission(&clocks_with_tetra_b_sigma(STEP_PENALTY_SIGMA_S), false);
    assert_eq!(admission.clock_pair_weights(RATE_HZ, INTERPOLATION_FACTOR), None);
}

#[test]
fn a_step_penalty_weights_only_the_suspect_nodes_cross_node_pairs_down_until_the_holdoff_clears() {
    let during_holdoff = admission(&clocks_with_tetra_b_sigma(STEP_PENALTY_SIGMA_S), true)
        .clock_pair_weights(RATE_HZ, INTERPOLATION_FACTOR)
        .expect("weights");
    let after_holdoff = admission(&clocks_with_tetra_b_sigma(GPS_SIGMA_S), true)
        .clock_pair_weights(RATE_HZ, INTERPOLATION_FACTOR)
        .expect("weights");
    // Intra-array pairs of both nodes, the suspect's included, keep full weight.
    for (a, b) in [(0, 1), (2, 3), (4, 5), (6, 7)] {
        assert_eq!(during_holdoff.weight(a, b), 1.0);
        assert_eq!(after_holdoff.weight(a, b), 1.0);
    }
    let cross_during = during_holdoff.weight(0, 4);
    let cross_after = after_holdoff.weight(0, 4);
    let reference_std_s = solver_reference_time_std_seconds(RATE_HZ, INTERPOLATION_FACTOR);
    // Relative to the network's nominal (both GPS-locked at the default).
    let expected_during = (cross_node_clock_pair_weight(GPS_SIGMA_S, STEP_PENALTY_SIGMA_S, reference_std_s)
        / cross_node_clock_pair_weight(GPS_SIGMA_S, GPS_SIGMA_S, reference_std_s))
        as f32;
    assert_eq!(cross_during, expected_during);
    assert!(cross_during < 1.0e-4, "{cross_during}");
    assert_eq!(cross_after, 1.0);
}

#[test]
fn equal_clocks_on_point_nodes_weigh_every_pair_exactly_one() {
    // Every pair cross-node, steady at the class default: normalised to the
    // network's nominal, the solve is the unweighted one bit for bit.
    let admission = SolvePairAdmission::compute(
        &super::super::dsp_solve_pair_admission_tests::layout("point-b"),
        &[2, 4],
        &clocks(&[
            assessment("point-b", NodeTimeQuality::NtpDisciplined, 0.002, false),
            assessment("point-d", NodeTimeQuality::NtpDisciplined, 0.002, false),
        ]),
        &weighting_config(true),
    );
    let weights = admission
        .clock_pair_weights(RATE_HZ, INTERPOLATION_FACTOR)
        .expect("weights");
    assert_eq!(weights.weight(2, 4), 1.0);
}

#[test]
fn a_huge_clock_sigma_never_rounds_a_weight_to_zero() {
    let admission = admission(&clocks_with_tetra_b_sigma(1.0e30), true);
    let weights = admission
        .clock_pair_weights(RATE_HZ, INTERPOLATION_FACTOR)
        .expect("weights");
    assert!(weights.weight(0, 4) > 0.0);
    assert_eq!(admission.solve_sensor_indices(), BOTH_TETRAS);
}

#[test]
fn a_residual_over_the_limit_keeps_the_node_and_its_intra_array_pairs_when_weighted() {
    let node_clock = clocks(&[
        assessment("tetra-a", NodeTimeQuality::GpsLocked, GPS_SIGMA_S, false),
        assessment("tetra-b", NodeTimeQuality::GpsLocked, 0.012, true),
    ]);
    let dropped = admission(&node_clock, false);
    assert_eq!(dropped.solve_sensor_indices(), [0, 1, 2, 3]);
    let weighted = admission(&node_clock, true);
    assert_eq!(weighted.solve_sensor_indices(), BOTH_TETRAS);
    assert!(weighted.admits_pair(0, 4) && weighted.admits_pair(4, 5));
    let weights = weighted
        .clock_pair_weights(RATE_HZ, INTERPOLATION_FACTOR)
        .expect("weights");
    assert!(weights.weight(0, 4) < 1.0e-5);
    // The render still cannot delay-align tetra-b.
    assert_eq!(weighted.render_excluded_sensor_indices(&layout()), [4, 5, 6, 7]);
}

#[test]
fn a_persistent_offset_biases_the_unweighted_fix_but_not_the_clock_weighted_one() {
    let during_holdoff_clock = clocks_with_tetra_b_sigma(STEP_PENALTY_SIGMA_S);
    let unweighted = solve(&admission(&during_holdoff_clock, false), PERSISTENT_OFFSET_S);
    let weighted = solve(&admission(&during_holdoff_clock, true), PERSISTENT_OFFSET_S);
    let unweighted_error_m = position_error_m(&unweighted);
    let weighted_error_m = position_error_m(&weighted);
    eprintln!(
        "offset {PERSISTENT_OFFSET_S} s during holdoff: unweighted error {unweighted_error_m:.3} m \
         (trace {:.3} m2), weighted error {weighted_error_m:.3} m (trace {:.3} m2)",
        covariance_trace_m2(&unweighted),
        covariance_trace_m2(&weighted),
    );
    assert!(
        weighted_error_m < unweighted_error_m,
        "weighted {weighted_error_m} m vs unweighted {unweighted_error_m} m"
    );
}

#[test]
fn a_true_recovery_restores_the_cross_node_fix_and_narrows_the_published_uncertainty() {
    let during = solve(
        &admission(&clocks_with_tetra_b_sigma(STEP_PENALTY_SIGMA_S), true),
        PERSISTENT_OFFSET_S,
    );
    let after = solve(&admission(&clocks_with_tetra_b_sigma(GPS_SIGMA_S), true), 0.0);
    let during_trace_m2 = covariance_trace_m2(&during);
    let after_trace_m2 = covariance_trace_m2(&after);
    let after_error_m = position_error_m(&after);
    eprintln!(
        "during holdoff trace {during_trace_m2:.4} m2 error {:.3} m; after recovery trace \
         {after_trace_m2:.4} m2 error {after_error_m:.3} m",
        position_error_m(&during)
    );
    assert!(after_trace_m2 < during_trace_m2);
    assert!(after_error_m < 0.5, "{after_error_m} m");
}

#[test]
fn the_flag_off_solve_is_bit_identical_to_a_solve_without_pair_weights() {
    let admission = admission(&clocks_with_tetra_b_sigma(STEP_PENALTY_SIGMA_S), false);
    let clock_pair_weights = admission.clock_pair_weights(RATE_HZ, INTERPOLATION_FACTOR);
    let production_pair_weight =
        |a: usize, b: usize| admission.solve_pair_weight(clock_pair_weights.as_ref(), a, b);
    let weighted = evaluate(&admission, PERSISTENT_OFFSET_S, Some(&production_pair_weight));
    let unweighted = evaluate(&admission, PERSISTENT_OFFSET_S, None);
    assert_eq!(format!("{weighted:?}"), format!("{unweighted:?}"));
}

#[test]
fn two_steady_ntp_tetras_solve_bit_identically_with_the_flag_on() {
    // Same-node pairs (1) and cross-node pairs (~3e-5 raw) must not be mixed
    // at their absolute ratio: steady equal clocks normalise to exactly 1.
    let node_clock = ntp_clocks_with_tetra_b_sigma(NTP_SIGMA_S);
    let weighted_admission = admission(&node_clock, true);
    let weights = weighted_admission
        .clock_pair_weights(RATE_HZ, INTERPOLATION_FACTOR)
        .expect("weights");
    for a in BOTH_TETRAS {
        for b in BOTH_TETRAS {
            assert_eq!(weights.weight(a, b), 1.0, "pair ({a}, {b})");
        }
    }
    let flag_on = solve(&weighted_admission, 0.0);
    let flag_off = solve(&admission(&node_clock, false), 0.0);
    assert_eq!(format!("{flag_on:?}"), format!("{flag_off:?}"));
}

#[test]
fn a_stepped_ntp_tetra_weighs_its_cross_node_pairs_down_against_the_network_nominal() {
    let node_clock = ntp_clocks_with_tetra_b_sigma(STEP_PENALTY_SIGMA_S);
    let weighted_admission = admission(&node_clock, true);
    let weights = weighted_admission
        .clock_pair_weights(RATE_HZ, INTERPOLATION_FACTOR)
        .expect("weights");
    let reference_std_s = solver_reference_time_std_seconds(RATE_HZ, INTERPOLATION_FACTOR);
    let expected_relative = (cross_node_clock_pair_weight(NTP_SIGMA_S, STEP_PENALTY_SIGMA_S, reference_std_s)
        / cross_node_clock_pair_weight(NTP_SIGMA_S, NTP_SIGMA_S, reference_std_s))
        as f32;
    assert_eq!(weights.weight(0, 4), expected_relative);
    assert!(expected_relative < 0.7, "{expected_relative}");
    for (a, b) in [(0, 1), (4, 5)] {
        assert_eq!(weights.weight(a, b), 1.0);
    }
    let unweighted = solve(&admission(&node_clock, false), PERSISTENT_OFFSET_S);
    let weighted = solve(&weighted_admission, PERSISTENT_OFFSET_S);
    // The absolute weighting, for comparison: cross-node pairs at ~2e-5.
    let raw_pair_weight = |a: usize, b: usize| {
        let node_a = weighted_admission.sensor_node_indices()[a];
        let node_b = weighted_admission.sensor_node_indices()[b];
        if node_a == node_b {
            return 1.0;
        }
        // Node 0 is tetra-a (first seen in the layout), node 1 tetra-b.
        let sigma = |node: usize| if node == 0 { NTP_SIGMA_S } else { STEP_PENALTY_SIGMA_S };
        cross_node_clock_pair_weight(sigma(node_a), sigma(node_b), reference_std_s) as f32
    };
    let absolute = evaluate(&weighted_admission, PERSISTENT_OFFSET_S, Some(&raw_pair_weight)).localization;
    eprintln!(
        "two NTP tetras, tetra-b offset {PERSISTENT_OFFSET_S} s: flag off error {:.3} m (trace \
         {:.3}), nominal-normalised error {:.3} m (trace {:.3}), absolute error {:.3} m (trace {:.3})",
        position_error_m(&unweighted),
        covariance_trace_m2(&unweighted),
        position_error_m(&weighted),
        covariance_trace_m2(&weighted),
        position_error_m(&absolute),
        covariance_trace_m2(&absolute),
    );
    assert!(position_error_m(&weighted) <= position_error_m(&unweighted));
}
