//! Entity contour, fix covariance calibration and entity tracking.

use crate::mesh::MeshMilliseconds;

/// The likelihood contour sent with a pinpointed entity: a polygon on the
/// published horizontal covariance (the calibrated fix covariance plus the
/// map anchor's error, `fix_contour`) at `contour_sigma_multiplier`.
/// The multiplier is the Gaussian one, not a fit: a regular 12-gon at 2.465σ
/// holds 94.5 % of a 2-D Gaussian (the calibration target inside the
/// 90–98 % gate band). What was fitted (0.52 until closeout C3) absorbed an
/// overstated LM covariance and so also shrank the honest anchor term; that
/// misstatement now lives in [`FixCovarianceCalibrationConfig`].
#[derive(Debug, Clone, PartialEq)]
pub struct EntityContourConfig {
    pub contour_sigma_multiplier: f64,
    pub contour_point_count: usize,
}

impl Default for EntityContourConfig {
    fn default() -> Self {
        Self {
            contour_sigma_multiplier: 2.465,
            contour_point_count: 12,
        }
    }
}

/// σ scale applied to every mesh `CallFix` covariance (variance × scale²),
/// fitted by `minimappr-sim-gates`' `calibrate_region_parameters` so end-to-end
/// Layer 2 fixes are covered ~94.5 % by the Gaussian contour. Split by
/// geometry because one scalar cannot do both (closeout C3: inside the
/// layout the LM σ is ~1.5× the error, outside ~3×, from conservative node
/// σ and the full source-height band on long baselines). A fix is "inside"
/// when it lies within the circumradius of its contributing nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct FixCovarianceCalibrationConfig {
    pub inside_layout_sigma_scale: f64,
    pub outside_layout_sigma_scale: f64,
}

impl Default for FixCovarianceCalibrationConfig {
    fn default() -> Self {
        Self { inside_layout_sigma_scale: 0.695, outside_layout_sigma_scale: 0.315 }
    }
}

/// Server-track entity tracking on the host (W4-port-server-track): every
/// localized or unlocalized call goes through the perched tracker and the
/// bird-entity registry, so one bird keeps one entity id across bouts.
/// Disabled = one entity update per call (the W3 behaviour).
#[derive(Debug, Clone, PartialEq)]
pub struct EntityTrackingConfig {
    pub enabled: bool,
    pub tracker: crate::wildlife_tracking::tracker_config::PerchedTrackerConfig,
    pub entity: crate::bird_entity::config::BirdEntityConfig,
    /// How often entities follow their tracks, step back and expire.
    pub maintenance_interval_ms: MeshMilliseconds,
    /// A fix whose used nodes' minor/major horizontal spread is below this is
    /// mirror-ambiguous (near-collinear nodes): it never places an entity.
    /// The ratio is of standard deviations (sqrt of the eigenvalue ratio):
    /// 0.2 flags a 5-phone single-file trail with GNSS jitter (~0.05) and a
    /// 20 m triangle whose apex is < ~3.5 m off the baseline, not a ring (~1).
    pub collinear_mirror_max_aspect_ratio: f64,
    /// Per-call entity outcomes kept for revert re-pointing and inspection
    /// (oldest dropped first; at least one is kept). Must cover the calls of
    /// one relocation ghost window.
    pub max_retained_call_outcomes: usize,
}

impl Default for EntityTrackingConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            tracker: Default::default(),
            entity: Default::default(),
            maintenance_interval_ms: 1_000,
            collinear_mirror_max_aspect_ratio: 0.2,
            max_retained_call_outcomes: 4_096,
        }
    }
}
