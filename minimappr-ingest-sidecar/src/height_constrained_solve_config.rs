//! Three-point-node height-constrained solve settings, forwarded from Python
//! (`minimappr/core/height_constrained_localization_settings.py`; Settings key
//! `localization_height_constrained_foo` arrives as env
//! `MINIMAPPR_LOCALIZATION_HEIGHT_CONSTRAINED_FOO`). Defaults equal the Python
//! defaults; the clap literals stay greppable for the Python parity test.
//!
//! Off by default: with it off no gate, solve or manifest changes, because a
//! buffer of three single-mic nodes keeps its pre-existing omni handling.

use minimappr_core::height_constrained::geometry::HeightConstrainedSolverConfig;

use crate::dsp_worker::{SolveSensorLayout, MIN_SRP_CHANNEL_COUNT};

/// Exactly three solve sensors, one per node: two independent TDOAs.
pub(crate) const HEIGHT_CONSTRAINED_SENSOR_COUNT: usize = 3;

#[derive(Clone, Debug, PartialEq)]
pub struct HeightConstrainedSolveConfig {
    pub enabled: bool,
    /// Assumed source height band, site-frame z (m).
    pub source_z_min_m: f64,
    pub source_z_max_m: f64,
    /// Radial 1-sigma / max(range, aperture) above which range is not claimed.
    pub max_radial_std_fraction: f64,
    /// Bearing 1-sigma (deg) above which the outcome is heard only.
    pub max_bearing_std_deg: f64,
}

impl Default for HeightConstrainedSolveConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            source_z_min_m: 0.0,
            source_z_max_m: 10.0,
            max_radial_std_fraction: 0.25,
            max_bearing_std_deg: 10.0,
        }
    }
}

impl HeightConstrainedSolveConfig {
    /// The core solver config; range ceiling and bearing projection distance
    /// are the worker's far-field settings, as the Python adapter uses.
    pub(crate) fn solver_config(
        &self,
        far_field_max_range_m: f32,
        far_field_default_range_m: f32,
    ) -> HeightConstrainedSolverConfig {
        HeightConstrainedSolverConfig::with_defaults(
            self.source_z_min_m,
            self.source_z_max_m,
            self.max_radial_std_fraction,
            self.max_bearing_std_deg.to_radians(),
            f64::from(far_field_max_range_m),
            f64::from(far_field_default_range_m),
        )
    }

    /// True when `layout` is three solve sensors on three distinct nodes and
    /// the solve is on: the only sub-SRP layout this solve may run on.
    pub(crate) fn admits_three_point_nodes(&self, layout: &SolveSensorLayout) -> bool {
        if !self.enabled || layout.solve_eligible_sensor_count() != HEIGHT_CONSTRAINED_SENSOR_COUNT {
            return false;
        }
        let mut node_ids: Vec<&str> = layout.solve_eligible_node_ids().collect();
        node_ids.sort_unstable();
        node_ids.dedup();
        node_ids.len() == HEIGHT_CONSTRAINED_SENSOR_COUNT
    }

    /// Whether a layout may run a localization solve at all: SRP's minimum,
    /// or (flag on) three point nodes.
    pub(crate) fn layout_can_solve(&self, layout: &SolveSensorLayout) -> bool {
        layout.solve_eligible_sensor_count() >= MIN_SRP_CHANNEL_COUNT || self.admits_three_point_nodes(layout)
    }
}

#[derive(clap::Args, Clone, Debug)]
pub struct HeightConstrainedSolveArgs {
    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_HEIGHT_CONSTRAINED_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    localization_height_constrained_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_HEIGHT_CONSTRAINED_SOURCE_Z_MIN_M",
        default_value_t = 0.0,
        allow_negative_numbers = true
    )]
    localization_height_constrained_source_z_min_m: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_HEIGHT_CONSTRAINED_SOURCE_Z_MAX_M",
        default_value_t = 10.0,
        allow_negative_numbers = true
    )]
    localization_height_constrained_source_z_max_m: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_HEIGHT_CONSTRAINED_MAX_RADIAL_STD_FRACTION",
        default_value_t = 0.25
    )]
    localization_height_constrained_max_radial_std_fraction: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_HEIGHT_CONSTRAINED_MAX_BEARING_STD_DEG",
        default_value_t = 10.0
    )]
    localization_height_constrained_max_bearing_std_deg: f64,
}

impl HeightConstrainedSolveArgs {
    pub fn into_config(self) -> HeightConstrainedSolveConfig {
        HeightConstrainedSolveConfig {
            enabled: self.localization_height_constrained_enabled,
            source_z_min_m: self.localization_height_constrained_source_z_min_m,
            source_z_max_m: self.localization_height_constrained_source_z_max_m,
            max_radial_std_fraction: self.localization_height_constrained_max_radial_std_fraction,
            max_bearing_std_deg: self.localization_height_constrained_max_bearing_std_deg,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct HeightConstrainedCli {
        #[command(flatten)]
        args: HeightConstrainedSolveArgs,
    }

    #[test]
    fn cli_defaults_equal_config_defaults() {
        let cli = HeightConstrainedCli::try_parse_from(["sidecar"]).unwrap();
        assert_eq!(cli.args.into_config(), HeightConstrainedSolveConfig::default());
    }

    #[test]
    fn flags_parse_including_a_negative_band_floor() {
        let cli = HeightConstrainedCli::try_parse_from([
            "sidecar",
            "--localization-height-constrained-enabled",
            "true",
            "--localization-height-constrained-source-z-min-m",
            "-2.5",
            "--localization-height-constrained-source-z-max-m",
            "4",
        ])
        .unwrap();
        let config = cli.args.into_config();
        assert!(config.enabled);
        assert_eq!((config.source_z_min_m, config.source_z_max_m), (-2.5, 4.0));
    }
}
