//! Layout SRP beyond the default 200 m polar grid (plan 2.3).
//!
//! `PolarGridConfig::outer_radius_m` (200 m) puts every source past it on
//! the far-field bearing ring; `source_height_above_ground_range_m` (0-35 m)
//! caps the near cells' height. A ~250 m point network resolves range well
//! past 200 m, so on the default grid a 350-600 m source is reported only as
//! a bearing. Raising both limits places it.

mod srp_layout_support;

use minimappr_core::srp_layout::{LayoutSrpConfig, UncertaintyDisplay};
use srp_layout_support::*;

/// Loud enough (a crow / gunshot class call) to clear ambient at 600 m.
const FAR_CALL_LEVEL_DB_SPL_AT_1M: f64 = 115.0;
/// Pentagon of tetras, ~250 m across, small height relief.
const NETWORK_POSITIONS_M: [[f64; 3]; 5] =
    [[0.0, 0.0, 1.5], [240.0, 20.0, 3.0], [260.0, 230.0, 2.0], [110.0, 300.0, 6.0], [-60.0, 160.0, 1.5]];
const EXTENDED_OUTER_RADIUS_M: f64 = 1_500.0;
const EXTENDED_SOURCE_HEIGHT_RANGE_M: [f64; 2] = [0.0, 80.0];

fn network() -> Vec<minimappr_sim::scenario::DeviceConfig> {
    NETWORK_POSITIONS_M.iter().enumerate().map(|(index, position)| tetra(&format!("tetra-{index}"), *position)).collect()
}

fn centroid_xy() -> [f64; 2] {
    let count = NETWORK_POSITIONS_M.len() as f64;
    [
        NETWORK_POSITIONS_M.iter().map(|p| p[0]).sum::<f64>() / count,
        NETWORK_POSITIONS_M.iter().map(|p| p[1]).sum::<f64>() / count,
    ]
}

struct Outcome {
    horizontal_error_m: f64,
    bearing_error_deg: f64,
    is_far_field: bool,
    is_fan: bool,
}

fn localize_far(source: [f64; 3], variant: usize, extended: bool) -> Outcome {
    let mut scenario = scene(network(), source, variant, 500 + variant as u64);
    scenario.sources[0].calls[0].level_db_spl_at_1m = FAR_CALL_LEVEL_DB_SPL_AT_1M;
    let rendered = render(&scenario);
    let mut config: LayoutSrpConfig = config_for(&rendered.plan);
    if extended {
        config.grid.outer_radius_m = EXTENDED_OUTER_RADIUS_M;
        config.grid.source_height_above_ground_range_m = EXTENDED_SOURCE_HEIGHT_RANGE_M;
    }
    let result = localize_with(&rendered, &layout_nodes(&rendered.plan), &config);
    let outcome = Outcome {
        horizontal_error_m: horizontal_error_m(result.estimate.position_m, source),
        bearing_error_deg: bearing_error_deg(result.estimate.world_azimuth_rad, result.frame.origin_xy_m, source),
        is_far_field: result.estimate.is_far_field,
        is_fan: matches!(result.display, UncertaintyDisplay::BearingFan(_)),
    };
    eprintln!(
        "source {source:?} extended {extended}: estimate {:?} horiz err {:.1} m, bearing err {:.2} deg, far {}, fan {}",
        result.estimate.position_m.map(|v| v.round()),
        outcome.horizontal_error_m,
        outcome.bearing_error_deg,
        outcome.is_far_field,
        outcome.is_fan
    );
    outcome
}

fn far_sources() -> Vec<[f64; 3]> {
    let centre = centroid_xy();
    [(350.0, 20.0, 10.0), (450.0, 150.0, 40.0), (600.0, 260.0, 20.0)]
        .iter()
        .map(|(range, azimuth_deg, height)| {
            let azimuth = f64::to_radians(*azimuth_deg);
            [centre[0] + range * azimuth.cos(), centre[1] + range * azimuth.sin(), *height]
        })
        .collect()
}

#[test]
fn an_extended_polar_grid_places_sources_past_200_m() {
    for (variant, source) in far_sources().into_iter().enumerate() {
        // Default grid: measured (printed for the TODO.md record), not gated.
        let _default_grid_outcome = localize_far(source, variant, false);
        let extended = localize_far(source, variant, true);
        // Extended grid: a near-cell fix with the bearing at least as good.
        assert!(!extended.is_far_field, "extended grid still reports the far ring");
        assert!(extended.bearing_error_deg < 5.0);
        assert!(extended.horizontal_error_m < 0.1 * 600.0, "horizontal error {}", extended.horizontal_error_m);
    }
}
