use super::*;

const TETRA_M: [[f32; 3]; 4] = [
    [-0.016238, 0.025000, -0.010205],
    [0.027063, 0.000000, -0.010205],
    [-0.016238, -0.025000, -0.010205],
    [0.005413, 0.000000, 0.030615],
];

#[test]
fn distance_table_matches_per_point_distances_bit_for_bit() {
    let config = SrpPhatConfig::default();
    let mut cache = SrpPhatGeometryCache::new();
    let geometry = cache.geometry(&[0, 1, 2, 3], &TETRA_M, &config);
    assert!(!geometry.grid.is_empty());
    for channel in 0..4 {
        for (point_m, distance_m) in geometry.grid.iter().zip(geometry.distances_m(channel)) {
            let expected_m = euclidean_distance(*point_m, TETRA_M[channel]) + EPSILON;
            assert_eq!(distance_m.to_bits(), expected_m.to_bits());
        }
    }
}

#[test]
fn cache_reuses_a_layout_and_evicts_the_least_recently_used() {
    let config = SrpPhatConfig::default();
    let mut cache = SrpPhatGeometryCache::with_capacity(2);
    let mut moved = TETRA_M;
    moved[0][0] += 1.0e-6;
    let first_grid = cache.geometry(&[0, 1, 2, 3], &TETRA_M, &config).grid.as_ptr();
    assert_eq!(cache.geometry(&[0, 1, 2, 3], &TETRA_M, &config).grid.as_ptr(), first_grid);
    assert_eq!(cache.len(), 1);
    // A moved mic, a channel subset and a grid-config change are new layouts.
    cache.geometry(&[0, 1, 2, 3], &moved, &config);
    assert_eq!(cache.len(), 2);
    cache.geometry(&[0, 1, 2, 3], &TETRA_M, &config);
    cache.geometry(&[1, 2, 3], &TETRA_M, &config);
    assert_eq!(cache.len(), 2);
    // `moved` was least recently used, so it is the one evicted.
    assert_eq!(cache.geometry(&[0, 1, 2, 3], &TETRA_M, &config).grid.as_ptr(), first_grid);
    let finer = SrpPhatConfig { grid_resolution_m: 0.25, ..config };
    assert!(cache.geometry(&[0, 1, 2, 3], &TETRA_M, &finer).grid.len() > 1000);
    cache.clear();
    assert!(cache.is_empty());
}

fn shifted_noise_windows(shifts: [usize; 4], seed: u32) -> Vec<Vec<f32>> {
    let mut state = seed;
    let noise: Vec<f32> = (0..1_400)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        })
        .collect();
    shifts.iter().map(|shift| noise[*shift..*shift + 1_280].to_vec()).collect()
}

#[test]
fn cached_solves_match_the_uncached_solve_exactly() {
    use super::super::{
        estimate_tetrahedral_steering_with_geometry_cache,
        estimate_tetrahedral_steering_with_solve_constraints, SolveChannelConstraints,
    };
    let config = SrpPhatConfig::default();
    let cases = [([0, 2, 1, 3], 11_u32), ([3, 0, 2, 1], 12), ([1, 1, 0, 2], 13)];
    // Capacity 1 with two layouts forces a miss and an eviction each time.
    let mut cache = SrpPhatGeometryCache::with_capacity(1);
    let mut moved = TETRA_M;
    moved[3][2] += 0.01;
    for layout in [TETRA_M, moved, TETRA_M] {
        for (shifts, seed) in cases {
            let windows = shifted_noise_windows(shifts, seed);
            let uncached = estimate_tetrahedral_steering_with_solve_constraints(
                &windows, &[0, 1, 2, 3], &layout, 16_000, 343.2, config,
                SolveChannelConstraints::default(),
            );
            let cached = estimate_tetrahedral_steering_with_geometry_cache(
                &windows, &[0, 1, 2, 3], &layout, 16_000, 343.2, config,
                SolveChannelConstraints::default(), &mut cache,
            );
            assert_eq!(uncached.localization.resolved_algorithm, "srp_phat");
            assert_eq!(format!("{:?}", cached.localization), format!("{:?}", uncached.localization));
        }
    }
}
