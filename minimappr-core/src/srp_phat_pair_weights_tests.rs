//! Per-pair weights of the SRP-PHAT solve: unit weights are the unweighted
//! solve bit for bit, and a lowered weight reaches the solve.

use super::super::*;
use super::WeightedMeanSquare;
use crate::tdoa_node_position_covariance::SensorNodePositionStd;

const SAMPLE_RATE_HZ: u32 = 16_000;
const WINDOW_SAMPLES: usize = 4_096;
const SOUND_SPEED_MPS: f32 = 343.2;
const SOURCE_POSITION_M: [f32; 3] = [-2.0, 5.0, 2.0];
const TETRA_OFFSETS_M: [[f32; 3]; 4] = [
    [-0.016238, 0.025000, -0.010205],
    [0.027063, 0.000000, -0.010205],
    [-0.016238, -0.025000, -0.010205],
    [0.005413, 0.000000, 0.030615],
];
const ARRAY_INDEX_BY_CHANNEL: [usize; 6] = [0, 0, 0, 0, 1, 2];
const CLOCK_OFFSET_STD_SECONDS: [f64; 3] = [0.0, 1.0e-4, 2.0e-3];
const NODE_POSITION_STD_M: [f64; 3] = [0.0, 0.3, 0.1];

/// Tetra at the origin plus two point nodes, every channel on its own clock
/// and position error, so every weighted term (grid, fit, covariance, clock,
/// node position) is exercised.
fn mics() -> Vec<[f32; 3]> {
    let mut mics = TETRA_OFFSETS_M.to_vec();
    mics.push([4.0, 0.0, 0.0]);
    mics.push([0.5, -4.0, 0.5]);
    mics
}

fn noise(len: usize) -> Vec<f32> {
    let mut seed = 0x1357_9bdf_u32;
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed as i32 as f32) / (i32::MAX as f32)
        })
        .collect()
}

fn point_source_windows(mics: &[[f32; 3]]) -> Vec<Vec<f32>> {
    let delays: Vec<f32> = mics
        .iter()
        .map(|mic| {
            magnitude(sub(SOURCE_POSITION_M, *mic)) / SOUND_SPEED_MPS * SAMPLE_RATE_HZ as f32
        })
        .collect();
    let earliest = delays.iter().copied().fold(f32::INFINITY, f32::min);
    let latest = delays.iter().copied().fold(0.0_f32, f32::max);
    let source = noise(WINDOW_SAMPLES + (latest - earliest).ceil() as usize + 2);
    delays
        .iter()
        .map(|delay| {
            let shift = delay - earliest;
            (0..WINDOW_SAMPLES)
                .map(|index| {
                    let position = index as f32 - shift;
                    if position < 0.0 {
                        return 0.0;
                    }
                    let lower = position.floor() as usize;
                    let fraction = position - lower as f32;
                    source[lower] * (1.0 - fraction) + source[lower + 1] * fraction
                })
                .collect()
        })
        .collect()
}

fn solve(pair_weight: Option<ChannelPairWeight<'_>>) -> SrpPhatEvaluation {
    let mics = mics();
    let windows = point_source_windows(&mics);
    estimate_tetrahedral_steering_with_solve_constraints(
        &windows,
        &[0, 1, 2, 3, 4, 5],
        &mics,
        SAMPLE_RATE_HZ,
        SOUND_SPEED_MPS,
        SrpPhatConfig {
            grid_resolution_m: 0.25,
            ..SrpPhatConfig::default()
        },
        SolveChannelConstraints {
            channel_clock_offsets: Some(ChannelClockOffsets {
                clock_index_by_channel: &ARRAY_INDEX_BY_CHANNEL,
                clock_offset_std_seconds: &CLOCK_OFFSET_STD_SECONDS,
            }),
            channel_node_position_std: Some(SensorNodePositionStd {
                node_index_by_sensor: &ARRAY_INDEX_BY_CHANNEL,
                node_position_std_m: &NODE_POSITION_STD_M,
            }),
            array_index_by_channel: Some(&ARRAY_INDEX_BY_CHANNEL),
            pair_weight,
            ..SolveChannelConstraints::default()
        },
    )
}

/// Every published float, bit for bit (Debug prints f32 round-trip exact).
fn published(evaluation: &SrpPhatEvaluation) -> String {
    format!("{:?} {:?}", evaluation.localization, evaluation.pair_tdoas)
}

#[test]
fn unit_pair_weights_reproduce_the_unweighted_solve_bit_for_bit() {
    let unit_weight = |_: usize, _: usize| 1.0_f32;
    let unweighted = solve(None);
    assert_eq!(unweighted.localization.resolved_algorithm, "srp_phat");
    assert_eq!(
        published(&solve(Some(&unit_weight))),
        published(&unweighted)
    );
}

#[test]
fn a_lowered_pair_weight_changes_the_solve_but_keeps_its_bearing() {
    // A gapped point node: its cross-node pairs keep 60 % of the window.
    let gapped_node_weight = |ch_a: usize, ch_b: usize| {
        if ch_a == 5 || ch_b == 5 {
            0.6_f32
        } else {
            1.0
        }
    };
    let unweighted = solve(None);
    let weighted = solve(Some(&gapped_node_weight));
    assert_eq!(weighted.localization.resolved_algorithm, "srp_phat");
    assert_ne!(published(&weighted), published(&unweighted));
    let position_m = weighted.localization.position_m.expect("solved position");
    let bearing_dot = dot(
        normalize_or_zero(position_m),
        normalize_or_zero(SOURCE_POSITION_M),
    );
    assert!(bearing_dot > 0.95, "bearing off: {position_m:?}");
}

#[test]
fn unit_weighted_mean_square_is_the_plain_mean_square() {
    let errors = [3.0e-5_f32, -1.25e-4, 7.5e-6, 2.0e-6, -9.0e-5];
    let mut weighted = WeightedMeanSquare::default();
    let mut plain = 0.0_f32;
    for error in errors {
        weighted.add(error, 1.0);
        plain += error * error;
    }
    assert_eq!(
        weighted.value().to_bits(),
        (plain / errors.len() as f32).to_bits()
    );
    assert!(WeightedMeanSquare::default().value().is_infinite());
}

#[test]
fn weighted_mean_square_divides_by_the_measurement_count_not_the_weight_sum() {
    // Variance sigma0^2 / w per pair: sum(w e^2) / n estimates sigma0^2.
    let mut weighted = WeightedMeanSquare::default();
    weighted.add(2.0, 0.5);
    weighted.add(1.0, 1.0);
    assert_eq!(weighted.value(), (0.5 * 4.0 + 1.0) / 2.0);
}
