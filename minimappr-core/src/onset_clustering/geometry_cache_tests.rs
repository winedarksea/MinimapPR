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
