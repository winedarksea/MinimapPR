//! `SrpPhatConfig::search_height_above_mics_m` lets the near-field grid reach
//! a source tens of metres above a near-level point network.
//!
//! Scene: the km-range e2e point network (`tests/range_matrix_cells.py`
//! `point_network_km`): five single-mic nodes on a 1.06 km square plus its
//! centre, 0-25 m of height relief, and a source 300 m from the centroid at
//! 10 deg elevation (63.6 m up). With the default grid (mic heights +- 2 m)
//! the solve is right horizontally but tens of metres low in z: every
//! cross-node TDOA is nearly flat in z near the node plane, so a low seed
//! refines sideways, not up.

use minimappr_core::srp_phat::{
    estimate_tetrahedral_steering_with_solve_constraints, SolveChannelConstraints, SrpPhatConfig,
};

const SAMPLE_RATE_HZ: u32 = 8_000;
const SOUND_SPEED_MPS: f32 = 343.2;
const NETWORK_SIDE_M: f32 = 1_060.0;
const ANCHOR_M: [f32; 3] = [20.0, -10.0, 1.5];
const NODE_OFFSETS_M: [[f32; 3]; 5] = [
    [0.0, 0.0, 0.0],
    [NETWORK_SIDE_M, 0.0, 3.0],
    [0.0, NETWORK_SIDE_M, 8.0],
    [NETWORK_SIDE_M, NETWORK_SIDE_M, 14.0],
    [0.5 * NETWORK_SIDE_M, 0.5 * NETWORK_SIDE_M, 25.0],
];
const SOURCE_RANGE_M: f32 = 300.0;
const SOURCE_AZIMUTH_DEG: f32 = 35.0;
const SOURCE_ELEVATION_DEG: f32 = 10.0;
/// Covers the source's 52 m above the centroid with room to spare.
const SEARCH_HEIGHT_ABOVE_MICS_M: f32 = 70.0;

fn lcg_noise(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect()
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn mics_and_source() -> (Vec<[f32; 3]>, [f32; 3]) {
    let mics: Vec<[f32; 3]> = NODE_OFFSETS_M
        .iter()
        .map(|offset| [ANCHOR_M[0] + offset[0], ANCHOR_M[1] + offset[1], ANCHOR_M[2] + offset[2]])
        .collect();
    let centroid = mics.iter().fold([0.0_f32; 3], |sum, mic| [sum[0] + mic[0], sum[1] + mic[1], sum[2] + mic[2]]);
    let centroid = centroid.map(|component| component / mics.len() as f32);
    let (azimuth, elevation) = (SOURCE_AZIMUTH_DEG.to_radians(), SOURCE_ELEVATION_DEG.to_radians());
    let direction = [elevation.cos() * azimuth.cos(), elevation.cos() * azimuth.sin(), elevation.sin()];
    let source = [0, 1, 2].map(|axis| centroid[axis] + SOURCE_RANGE_M * direction[axis]);
    (mics, source)
}

/// One window per mic of a point noise source; the earliest arrival at sample 0.
fn point_source_windows(mics: &[[f32; 3]], source: [f32; 3]) -> Vec<Vec<f32>> {
    let delays: Vec<f32> =
        mics.iter().map(|mic| distance(source, *mic) / SOUND_SPEED_MPS * SAMPLE_RATE_HZ as f32).collect();
    let earliest = delays.iter().copied().fold(f32::INFINITY, f32::min);
    let latest = delays.iter().copied().fold(0.0_f32, f32::max);
    let window_samples = (latest - earliest).ceil() as usize + SAMPLE_RATE_HZ as usize;
    let signal = lcg_noise(window_samples + (latest - earliest).ceil() as usize + 2, 777);
    delays
        .iter()
        .map(|delay| {
            let shift = delay - earliest;
            (0..window_samples)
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

fn solve(search_height_above_mics_m: f32) -> ([f32; 3], [[f32; 3]; 3], [f32; 3]) {
    let (mics, source) = mics_and_source();
    let windows = point_source_windows(&mics, source);
    let active: Vec<usize> = (0..mics.len()).collect();
    let array_index_by_channel: Vec<usize> = (0..mics.len()).collect();
    // `SrpPhatConfig` is `#[non_exhaustive]`: start from the default.
    let mut config = SrpPhatConfig::default();
    config.search_height_above_mics_m = search_height_above_mics_m;
    let evaluation = estimate_tetrahedral_steering_with_solve_constraints(
        &windows,
        &active,
        &mics,
        SAMPLE_RATE_HZ,
        SOUND_SPEED_MPS,
        config,
        SolveChannelConstraints {
            array_index_by_channel: Some(&array_index_by_channel),
            ..SolveChannelConstraints::default()
        },
    );
    let localization = evaluation.localization;
    (
        localization.position_m.expect("a fix"),
        localization.position_covariance_m2.expect("a covariance"),
        source,
    )
}

#[test]
fn a_raised_search_ceiling_finds_a_source_above_a_point_network() {
    let (default_fix, default_covariance, source) = solve(0.0);
    let (raised_fix, raised_covariance, _) = solve(SEARCH_HEIGHT_ABOVE_MICS_M);
    let horizontal_error = |fix: [f32; 3]| ((fix[0] - source[0]).powi(2) + (fix[1] - source[1]).powi(2)).sqrt();
    let height_error = |fix: [f32; 3]| (fix[2] - source[2]).abs();
    eprintln!(
        "truth {source:?}\n default {default_fix:?} z std {:.2} m\n raised  {raised_fix:?} z std {:.2} m",
        default_covariance[2][2].sqrt(),
        raised_covariance[2][2].sqrt()
    );
    // Both are right horizontally; only the raised grid gets the height.
    assert!(horizontal_error(default_fix) < 5.0 && horizontal_error(raised_fix) < 5.0);
    assert!(height_error(raised_fix) < 2.0, "raised grid height error {}", height_error(raised_fix));
    assert!(height_error(default_fix) > 10.0, "the default grid was expected to miss the height");
}
