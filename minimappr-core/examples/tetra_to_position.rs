//! From raw tetrahedral-array audio to a bearing per array and a position.
//!
//! A broadband point source is rendered (fractional delays, no simulator)
//! onto four 5 cm tetrahedral arrays a few tens of metres apart. Then:
//!
//! 1. each array alone gives a bearing with SRP-PHAT;
//! 2. all 16 channels together give a position with SRP-PHAT, told which
//!    array each channel is on (`array_index_by_channel`);
//! 3. pairwise GCC-PHAT TDOAs between one mic per array give a second
//!    position through the Cartesian TDOA solver.
//!
//! Frame: local east/north/up metres. Run with
//! `cargo run -p minimappr-core --example tetra_to_position --release`.

use std::collections::BTreeMap;

use minimappr_core::gcc_phat::gcc_phat;
use minimappr_core::nalgebra::Vector3;
use minimappr_core::srp_phat::{
    estimate_tetrahedral_steering_with_solve_constraints, SolveChannelConstraints, SrpPhatConfig,
};
use minimappr_core::tdoa_solver::cartesian_tdoa_solve::{
    solve_cartesian_tdoa, CartesianTdoaSolveRequest,
};
use minimappr_core::tdoa_solver::measurement_types::PairTdoaMeasurement;

const SOUND_SPEED_MPS: f32 = 343.2;
const SAMPLE_RATE_HZ: u32 = 16_000;
/// 0.5 s: holds the widest inter-array lag (~30 m / c ≈ 90 ms) with room to spare.
const WINDOW_SAMPLES: usize = 8_000;
/// Mic offsets of a 5 cm-edge tetrahedral array, centroid at the origin.
const TETRA_OFFSETS_M: [[f32; 3]; 4] = [
    [-0.016238, 0.025000, -0.010205],
    [0.027063, 0.000000, -0.010205],
    [-0.016238, -0.025000, -0.010205],
    [0.005413, 0.000000, 0.030615],
];
/// Array centres. Heights differ so the arrays are not coplanar, which would
/// leave the source height mirror-ambiguous for the TDOA solve.
const ARRAY_CENTRES_M: [[f32; 3]; 4] = [
    [0.0, 0.0, 1.0],
    [20.0, 1.0, 1.5],
    [19.0, 21.0, 3.0],
    [-1.0, 19.0, 2.0],
];
const SOURCE_M: [f32; 3] = [8.0, 12.0, 4.0];

/// Generous acceptance bounds: this is a demonstration, not a benchmark.
const MAX_AZIMUTH_ERROR_DEG: f32 = 5.0;
const MAX_POSITION_ERROR_M: f32 = 1.5;

/// Deterministic broadband noise from a small LCG (no extra dependencies).
fn lcg_noise(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// One window per mic of the point source, delayed by `distance / c` with
/// linear interpolation and aligned so the earliest arrival is sample 0.
fn render_point_source(mics: &[[f32; 3]], source: [f32; 3]) -> Vec<Vec<f32>> {
    let delays_samples: Vec<f32> = mics
        .iter()
        .map(|mic| norm(sub(source, *mic)) / SOUND_SPEED_MPS * SAMPLE_RATE_HZ as f32)
        .collect();
    let earliest = delays_samples.iter().copied().fold(f32::INFINITY, f32::min);
    let latest = delays_samples.iter().copied().fold(0.0_f32, f32::max);
    let signal = lcg_noise(WINDOW_SAMPLES + (latest - earliest).ceil() as usize + 2, 12_345);
    delays_samples
        .iter()
        .map(|delay| {
            let shift = delay - earliest;
            (0..WINDOW_SAMPLES)
                .map(|index| {
                    let position = index as f32 - shift;
                    if position < 0.0 {
                        return 0.0;
                    }
                    let base = position.floor() as usize;
                    let fraction = position - base as f32;
                    signal[base] * (1.0 - fraction) + signal[base + 1] * fraction
                })
                .collect()
        })
        .collect()
}

fn azimuth_elevation_deg(direction: [f32; 3]) -> (f32, f32) {
    let horizontal = (direction[0] * direction[0] + direction[1] * direction[1]).sqrt();
    (
        direction[1].atan2(direction[0]).to_degrees(),
        direction[2].atan2(horizontal).to_degrees(),
    )
}

fn wrapped_angle_difference_deg(a: f32, b: f32) -> f32 {
    let difference = (a - b).rem_euclid(360.0);
    difference.min(360.0 - difference)
}

fn main() {
    // Absolute mic positions, channel order array by array.
    let mut mic_positions_m = Vec::new();
    let mut array_index_by_channel = Vec::new();
    for (array_index, centre) in ARRAY_CENTRES_M.iter().enumerate() {
        for offset in TETRA_OFFSETS_M {
            mic_positions_m.push([centre[0] + offset[0], centre[1] + offset[1], centre[2] + offset[2]]);
            array_index_by_channel.push(array_index);
        }
    }
    let windows = render_point_source(&mic_positions_m, SOURCE_M);
    // `SrpPhatConfig` is `#[non_exhaustive]`: start from the default.
    let mut config = SrpPhatConfig::default();
    config.interp_factor = 4;

    // 1. One bearing per array. Each array is solved in its own body frame
    //    (offsets only), so the steering direction is relative to its centre.
    println!("Per-array SRP-PHAT bearings (source at {SOURCE_M:?} m):");
    let tetra_offsets = TETRA_OFFSETS_M.to_vec();
    let array_channels: Vec<usize> = (0..TETRA_OFFSETS_M.len()).collect();
    for (array_index, centre) in ARRAY_CENTRES_M.iter().enumerate() {
        let first_channel = array_index * TETRA_OFFSETS_M.len();
        let array_windows = &windows[first_channel..first_channel + TETRA_OFFSETS_M.len()];
        let evaluation = estimate_tetrahedral_steering_with_solve_constraints(
            array_windows,
            &array_channels,
            &tetra_offsets,
            SAMPLE_RATE_HZ,
            SOUND_SPEED_MPS,
            config,
            SolveChannelConstraints::default(),
        );
        let localization = evaluation.localization;
        assert_eq!(localization.resolved_algorithm, "srp_phat", "array {array_index} degraded");
        let (azimuth_deg, elevation_deg) = azimuth_elevation_deg(localization.steering_direction);
        let (true_azimuth_deg, true_elevation_deg) = azimuth_elevation_deg(sub(SOURCE_M, *centre));
        let azimuth_error_deg = wrapped_angle_difference_deg(azimuth_deg, true_azimuth_deg);
        println!(
            "  array {array_index}: azimuth {azimuth_deg:7.2} deg (true {true_azimuth_deg:7.2}, error {azimuth_error_deg:5.2}), \
             elevation {elevation_deg:6.2} deg (true {true_elevation_deg:6.2}), confidence {:.2}",
            localization.confidence
        );
        assert!(
            azimuth_error_deg < MAX_AZIMUTH_ERROR_DEG,
            "array {array_index} azimuth error {azimuth_error_deg:.2} deg"
        );
    }

    // 2. Position from SRP-PHAT over every channel; `array_index_by_channel`
    //    gives intra-array and cross-array pairs their own band and taper.
    let all_channels: Vec<usize> = (0..mic_positions_m.len()).collect();
    let evaluation = estimate_tetrahedral_steering_with_solve_constraints(
        &windows,
        &all_channels,
        &mic_positions_m,
        SAMPLE_RATE_HZ,
        SOUND_SPEED_MPS,
        config,
        SolveChannelConstraints {
            array_index_by_channel: Some(&array_index_by_channel),
            ..SolveChannelConstraints::default()
        },
    );
    let srp_position_m = evaluation
        .localization
        .position_m
        .expect("multi-array SRP-PHAT returned no position");
    let srp_error_m = norm(sub(srp_position_m, SOURCE_M));
    println!(
        "Multi-array SRP-PHAT position: [{:.2}, {:.2}, {:.2}] m, error {srp_error_m:.3} m ({})",
        srp_position_m[0], srp_position_m[1], srp_position_m[2], evaluation.localization.resolved_algorithm
    );
    assert!(srp_error_m < MAX_POSITION_ERROR_M, "SRP position error {srp_error_m:.3} m");

    // 3. Position from pairwise GCC-PHAT TDOAs between the first mic of each
    //    array, solved by the Cartesian TDOA solver. GCC-PHAT's `lag_seconds`
    //    is arrival(ch1) - arrival(ch2), the solver's `tdoa_seconds` for
    //    sensor_a = ch1, sensor_b = ch2.
    let sensor_channels: Vec<(String, usize)> = (0..ARRAY_CENTRES_M.len())
        .map(|array_index| (format!("array{array_index}"), array_index * TETRA_OFFSETS_M.len()))
        .collect();
    let sensor_positions: BTreeMap<String, Vector3<f64>> = sensor_channels
        .iter()
        .map(|(id, channel)| {
            let p = mic_positions_m[*channel];
            (id.clone(), Vector3::new(p[0] as f64, p[1] as f64, p[2] as f64))
        })
        .collect();
    let max_lag_samples = |a: usize, b: usize| {
        let baseline_m = norm(sub(mic_positions_m[a], mic_positions_m[b]));
        (baseline_m / SOUND_SPEED_MPS * SAMPLE_RATE_HZ as f32).ceil() as usize + 2
    };
    let mut measurements = Vec::new();
    for (index, (id_a, channel_a)) in sensor_channels.iter().enumerate() {
        for (id_b, channel_b) in &sensor_channels[index + 1..] {
            let result = gcc_phat(
                &windows[*channel_a],
                &windows[*channel_b],
                SAMPLE_RATE_HZ,
                max_lag_samples(*channel_a, *channel_b),
            );
            measurements.push(PairTdoaMeasurement {
                sensor_a: id_a.clone(),
                sensor_b: id_b.clone(),
                tdoa_seconds: result.lag_seconds as f64,
                correlation_peak: result.confidence as f64,
                weight: 1.0,
            });
        }
    }
    let (reference_id, _) = sensor_channels[0].clone();
    // arrival(sensor) - arrival(reference): the pairs measured as (reference, sensor), negated.
    let reference_tdoa_s: BTreeMap<String, f64> = measurements
        .iter()
        .filter(|measurement| measurement.sensor_a == reference_id)
        .map(|measurement| (measurement.sensor_b.clone(), -measurement.tdoa_seconds))
        .collect();
    let request = CartesianTdoaSolveRequest::with_defaults(
        sensor_positions,
        measurements,
        SOUND_SPEED_MPS as f64,
        SAMPLE_RATE_HZ,
        4,
        reference_id,
        reference_tdoa_s,
    );
    let solve = solve_cartesian_tdoa(&request).expect("Cartesian TDOA solve failed");
    let truth = Vector3::new(SOURCE_M[0] as f64, SOURCE_M[1] as f64, SOURCE_M[2] as f64);
    let tdoa_error_m = (solve.position_m - truth).norm() as f32;
    println!(
        "GCC-PHAT + Cartesian TDOA position: [{:.2}, {:.2}, {:.2}] m, error {tdoa_error_m:.3} m, GDOP {:.2}",
        solve.position_m.x, solve.position_m.y, solve.position_m.z, solve.gdop
    );
    assert!(tdoa_error_m < MAX_POSITION_ERROR_M, "TDOA position error {tdoa_error_m:.3} m");
}
