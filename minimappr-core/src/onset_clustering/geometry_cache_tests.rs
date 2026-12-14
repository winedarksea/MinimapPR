//! A shared cache must give exactly the uncached result, window after window,
//! across geometry changes, grid kinds and evictions.

use super::super::pipeline::{localize_onset_clusters, localize_onset_clusters_with_cache};
use super::super::scenario_tests::{window, BIRD_M, NODE_ORIGINS_M};
use super::super::OnsetClusteringConfig;
use super::OnsetClusteringGeometryCache;

#[test]
fn cached_windows_match_uncached_bit_for_bit() {
    let spatial = OnsetClusteringConfig::default();
    let pooled = OnsetClusteringConfig {
        srp_pool_pair_curves_over_grid_cells: true,
        ..OnsetClusteringConfig::default()
    };
    let moved_bird = [BIRD_M[0] + 3.0, BIRD_M[1] - 4.0, BIRD_M[2]];
    let windows = [
        (window(&NODE_ORIGINS_M, BIRD_M), &spatial),
        (window(&NODE_ORIGINS_M, moved_bird), &spatial),
        (window(&NODE_ORIGINS_M[..1], BIRD_M), &spatial),
        (window(&NODE_ORIGINS_M, BIRD_M), &pooled),
        (window(&NODE_ORIGINS_M, moved_bird), &spatial),
        (window(&NODE_ORIGINS_M[..1], moved_bird), &spatial),
    ];
    // Capacity 1 forces evictions; the default capacity keeps hits.
    for mut cache in [OnsetClusteringGeometryCache::default(), OnsetClusteringGeometryCache::new(1, 0)] {
        for (input, config) in &windows {
            let fresh = localize_onset_clusters(input, config);
            let cached = localize_onset_clusters_with_cache(input, config, &mut cache);
            assert!(!fresh.clusters.is_empty());
            // Debug prints round-trip floats, so equal text is equal bits.
            assert_eq!(format!("{fresh:?}"), format!("{cached:?}"));
        }
        assert!(cache.cached_geometry_count() >= 1);
    }
}

#[test]
fn pair_table_budget_bounds_memory_kept_after_a_window() {
    let input = window(&NODE_ORIGINS_M, BIRD_M);
    let config = OnsetClusteringConfig::default();
    let mut unbounded = OnsetClusteringGeometryCache::new(1, usize::MAX);
    localize_onset_clusters_with_cache(&input, &config, &mut unbounded);
    let built = unbounded.geometries[0].lag_tables.pair_table_value_count();
    assert!(built > 0, "the window should build pair tables");
    // A budget below what the window built: nothing over budget is retained,
    // even though this geometry is never hit again.
    let mut bounded = OnsetClusteringGeometryCache::new(1, built - 1);
    localize_onset_clusters_with_cache(&input, &config, &mut bounded);
    assert_eq!(bounded.geometries[0].lag_tables.pair_table_value_count(), 0);
}
