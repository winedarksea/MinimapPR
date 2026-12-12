//! Configuration of the perched wildlife tracker. Defaults are the server's
//! (`TrackingConfig` with wildlife in `stationary_hold`, species log-odds on,
//! and the wildlife stale time).
//!
//! The tracker only sees wildlife fixes, so the per-category Settings are
//! resolved for wildlife once ([`PerchedTrackerConfig::with_wildlife_category_settings`]):
//! its `tracking_mode_by_category` mode and its fix-pair gate, if any.

use super::constant_velocity_filter::ConstantVelocityFilterConfig;
use super::fix_pair_gate::CategoryFixPairGate;
use super::nearest_neighbor_association::NearestNeighborAssociationConfig;
use super::perched_concurrency::ConcurrentPerchGuardConfig;
use super::perched_filter::{PerchedFilterConfig, DEFAULT_RELOCATION_SNAP_MIN_MAHALANOBIS_SQUARED};
use super::perched_relocation::RelocationGateConfig;
use super::species_association_gate::SpeciesAssociationGateConfig;
use super::species_log_odds::SpeciesBeliefConfig;
use super::tracking_mode::{TrackingMode, TrackingModeConfig, WILDLIFE_CATEGORY};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerchedTrackerConfig {
    /// Wildlife's `tracking_mode_by_category` mode.
    pub tracking_mode: TrackingMode,
    /// Wildlife's fix-pair association gate; None when not gated.
    pub fix_pair_gate: Option<CategoryFixPairGate>,
    pub association: NearestNeighborAssociationConfig,
    pub perched_filter: PerchedFilterConfig,
    /// Dynamics of a `continuous_motion` wildlife track.
    pub constant_velocity_filter: ConstantVelocityFilterConfig,
    pub relocation: RelocationGateConfig,
    pub concurrent_perch_guard: ConcurrentPerchGuardConfig,
    pub species_association_gate: SpeciesAssociationGateConfig,
    pub species_belief: SpeciesBeliefConfig,
    /// Seconds without a detection before a track coasts (server
    /// `track_stale_seconds_wildlife`).
    pub track_stale_seconds: f64,
    /// Dropped after `stale × drop_multiplier`, forgotten after `stale × reap_multiplier`.
    pub track_drop_multiplier: f64,
    pub track_reap_multiplier: f64,
    /// Detections needed to confirm a track.
    pub confirm_threshold: u32,
}

/// Server defaults for the knobs several sub-configs share.
pub const DEFAULT_ASSOCIATION_DISTANCE_M: f64 = 8.0;
pub const DEFAULT_RELOCATION_SNAP_DISTANCE_M: f64 = 6.0;
pub const DEFAULT_RELOCATION_MIN_SILENCE_SECONDS: f64 = 2.0;

impl Default for PerchedTrackerConfig {
    fn default() -> Self {
        Self {
            tracking_mode: TrackingMode::StationaryHold,
            fix_pair_gate: Some(CategoryFixPairGate::wildlife_default()),
            association: NearestNeighborAssociationConfig {
                association_distance_m: DEFAULT_ASSOCIATION_DISTANCE_M,
                ..NearestNeighborAssociationConfig::default()
            },
            perched_filter: PerchedFilterConfig {
                relocation_snap_distance_m: DEFAULT_RELOCATION_SNAP_DISTANCE_M,
                relocation_snap_min_mahalanobis_squared: DEFAULT_RELOCATION_SNAP_MIN_MAHALANOBIS_SQUARED,
                ..PerchedFilterConfig::default()
            },
            constant_velocity_filter: ConstantVelocityFilterConfig::default(),
            relocation: RelocationGateConfig {
                association_distance_m: DEFAULT_ASSOCIATION_DISTANCE_M,
                relocation_min_silence_seconds: DEFAULT_RELOCATION_MIN_SILENCE_SECONDS,
                ..RelocationGateConfig::default()
            },
            concurrent_perch_guard: ConcurrentPerchGuardConfig {
                snap_distance_m: DEFAULT_RELOCATION_SNAP_DISTANCE_M,
                min_silence_seconds: DEFAULT_RELOCATION_MIN_SILENCE_SECONDS,
                ..ConcurrentPerchGuardConfig::default()
            },
            species_association_gate: SpeciesAssociationGateConfig::default(),
            species_belief: SpeciesBeliefConfig::default(),
            track_stale_seconds: 120.0,
            track_drop_multiplier: 3.0,
            track_reap_multiplier: 5.0,
            confirm_threshold: 2,
        }
    }
}

impl PerchedTrackerConfig {
    /// Resolve the per-category Settings for wildlife: its tracking mode and its
    /// entry of the fix-pair gate map (`gates_by_category`, normalised
    /// categories; None or a missing entry = ungated).
    pub fn with_wildlife_category_settings(
        mut self,
        tracking_modes: &TrackingModeConfig,
        fix_pair_gates_by_category: Option<&std::collections::BTreeMap<String, CategoryFixPairGate>>,
    ) -> Self {
        self.tracking_mode = tracking_modes.mode_for_category(WILDLIFE_CATEGORY);
        self.fix_pair_gate = fix_pair_gates_by_category.and_then(|gates| gates.get(WILDLIFE_CATEGORY).copied());
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wildlife_settings_resolve_mode_and_gate() {
        let modes = TrackingModeConfig::from_category_modes([("wildlife", "continuous_motion"), ("default", "none")]).unwrap();
        let config = PerchedTrackerConfig::default().with_wildlife_category_settings(&modes, None);
        assert_eq!(config.tracking_mode, TrackingMode::ContinuousMotion);
        assert_eq!(config.fix_pair_gate, None);
        let defaults = PerchedTrackerConfig::default();
        assert_eq!(defaults.tracking_mode, TrackingMode::StationaryHold);
        assert_eq!(defaults.fix_pair_gate, Some(CategoryFixPairGate::wildlife_default()));
    }
}
