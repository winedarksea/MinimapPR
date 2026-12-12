//! Seed-only fallback modes of `refinement` (split out to keep the module under 500 lines).

use super::*;
use crate::range_projection::RANGE_BEARING_PROJECTED;
use crate::onset_clustering::types::FramePeak;

fn one_peak_cluster() -> OnsetCluster {
    OnsetCluster::with_peak(FramePeak {
        frame_index: 0,
        position_m: [30.0, 40.0, 0.0],
        direction: [0.6, 0.8, 0.0],
        range_m: 50.0,
        value: 0.9,
        weight: 1.0,
        is_frame_primary: true,
        grid_point_index: 0,
    })
}

#[test]
fn single_array_seed_fallback_is_bearing_only() {
    let result = seed_only_result(&[30.0, 40.0, 0.0], &one_peak_cluster(), true, true, "a:ch0", 0.01);
    assert_eq!(result.range_projection_mode, RANGE_ASYMPTOTIC);
    assert_eq!(result.confidence, UNOBSERVABLE_CONFIDENCE);
    assert_eq!(result.range_observability, Some(UNOBSERVABLE_RANGE_OBSERVABILITY));
}

#[test]
fn network_seed_fallback_still_projects() {
    let result = seed_only_result(&[30.0, 40.0, 0.0], &one_peak_cluster(), true, false, "a:ch0", 0.01);
    assert_eq!(result.range_projection_mode, RANGE_BEARING_PROJECTED);
    assert!((result.confidence - 0.9).abs() < 1e-12);
    assert_eq!(result.range_observability, Some(BEARING_PROJECTED_RANGE_OBSERVABILITY));
    let refined = seed_only_result(&[30.0, 40.0, 0.0], &one_peak_cluster(), false, true, "a:ch0", 0.01);
    assert_eq!(refined.range_projection_mode, RANGE_REFINED);
    assert_eq!(refined.range_observability, None);
}
