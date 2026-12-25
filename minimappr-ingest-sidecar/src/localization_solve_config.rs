//! Localization-overhaul settings forwarded from Python. Settings key
//! `localization_foo` arrives as env `MINIMAPPR_LOCALIZATION_FOO`
//! (`minimappr/ingest_sidecar_runtime.py`); defaults here must equal the
//! Python `Settings` defaults (the clap literals stay greppable for the
//! Python parity tests, and `cli_defaults_equal_config_defaults` keeps them
//! equal to `Default`).

use std::collections::BTreeMap;

use minimappr_core::localization_sensor_entry::SiteGeometryPush;
use minimappr_core::srp_phat::HalfSpace;

/// Per-`time_quality` 1-sigma clock offset defaults (seconds). GPS/PPS is
/// microsecond-class; NTP is millisecond-class; a free-running clock is only
/// bounded by how long ago it was last set, so it gets a deliberately wide
/// default that still admits its pairs (weak clocks widen, never exclude).
const DEFAULT_CLOCK_CLASS_UNCERTAINTY_JSON: &str =
    r#"{"gps_locked":1e-6,"gps_holdover":1e-4,"ntp_disciplined":0.002,"free_running":0.05}"#;

#[derive(Clone, Debug, PartialEq)]
pub struct ClockClassUncertaintySeconds(pub BTreeMap<String, f64>);

#[derive(Clone, Debug, PartialEq)]
pub struct LocalizationSolveConfig {
    pub localization_max_solve_sensors: usize,
    pub localization_min_pair_baseline_m: f32,
    /// Joint-coverage pair rule (`dsp_solve_pair_coverage.rs`): a pair whose
    /// two windows hold real audio together for less than this fraction is
    /// excluded. Separate from the whole-channel `min_coverage_ratio`.
    pub localization_pair_min_covered_fraction: f64,
    /// Each gap is extended this long past its end before the joint fraction.
    pub localization_pair_coverage_gap_dilation_seconds: f64,
    pub localization_cross_node_max_timeline_residual_seconds: f64,
    /// Frames of per-frame timeline residual the node clock tracker keeps;
    /// the reported residual is a percentile over them, so one jittery frame
    /// cannot flip the hard-limit gate.
    pub localization_timeline_residual_window_frames: usize,
    /// Percentile (0-100, nearest rank) of the windowed |residual|; 50 is the median.
    pub localization_timeline_residual_percentile: f64,
    /// Hysteresis: once over the hard limit, the flag clears only when the
    /// windowed residual falls to `limit * ratio` (in 0-1; 1 = no hysteresis).
    pub localization_timeline_residual_over_limit_clear_ratio: f64,
    /// Replaces (does not merge with) the defaults; a class missing from the
    /// map uses `localization_clock_unknown_uncertainty_seconds`.
    pub localization_clock_class_uncertainty_seconds: ClockClassUncertaintySeconds,
    pub localization_clock_unknown_uncertainty_seconds: f64,
    pub localization_timestamp_step_threshold_seconds: f64,
    pub localization_timestamp_step_recovery_holdoff_seconds: f64,
    /// C3: weight cross-node SRP pairs by their clocks' inverse variance
    /// (`dsp_solve_clock_pair_weights.rs`), and keep a node whose timeline
    /// residual is over the hard limit in the solve at that weight instead of
    /// dropping its cross-node pairs. Off = equal weights and the drop.
    pub localization_clock_pair_weighting_enabled: bool,
    /// Re-anchor a node's buffer timeline on a confirmed timestamp step
    /// (`minimappr_core::timeline_discipline`); off keeps the pre-2026-11-25
    /// behaviour (residual stays, the hard-limit gate drops the node's pairs).
    pub localization_timeline_step_reanchor_enabled: bool,
    /// Frames on the stepped clock (flagged frame included) before re-anchoring;
    /// a frame back on the old timeline first cancels it as jitter.
    pub localization_timestamp_step_confirm_frames: usize,
    /// Seconds of consecutive time-placed audio older than a whole sensor
    /// buffer before it is a backward clock step (re-anchor) rather than late
    /// stragglers (dropped, buffer kept); `SensorStreamBuffer`.
    pub localization_late_frame_reanchor_stale_seconds: f64,
    /// Drift slew once the windowed residual passes this fraction of
    /// `localization_cross_node_max_timeline_residual_seconds`; 0 disables.
    pub localization_timeline_drift_slew_fraction: f64,
    /// Fit each node's sample rate against its packet clock and time its
    /// buffers on the fitted line (`minimappr_core::timeline_rate_fit`, plan
    /// 4F); the drift slew stays as a safety net. Off = nominal rate.
    pub localization_timeline_rate_fit_enabled: bool,
    pub localization_trigger_noise_floor_relative_enabled: bool,
    pub localization_trigger_noise_floor_relative_db: f32,
    /// Also judge each frame's loudest `localization_trigger_short_block_seconds`
    /// block against the node floor (OR'd; only with the relative trigger on),
    /// so a call shorter than a frame is not diluted by its quiet remainder.
    pub localization_trigger_short_block_excess_enabled: bool,
    pub localization_trigger_short_block_seconds: f64,
    /// The relative trigger's floor and decision follow the median channel, so
    /// a raindrop on one microphone does not lift them.
    pub localization_trigger_median_channel_level_enabled: bool,
    /// A frame loud enough to trigger must also be the same sound on the
    /// reporting node's microphones (`dsp_same_sound_gate.rs`).
    pub localization_trigger_cross_channel_similarity_enabled: bool,
    /// Reference-channel RMS floor relative to the node's tracked noise floor.
    /// Kept under the relative trigger's margin so a window the trigger admits
    /// is not then rejected by the solver.
    pub localization_solver_floor_relative_db: f32,
    pub localization_sensor_registry_stale_seconds: f64,
    /// Geometry-derived event span (`minimappr_core::localization_event_timing`):
    /// the coverage wait holds for the cross-node lag plus this delivery skew.
    pub localization_coverage_delivery_margin_seconds: f64,
    /// The span grows by this many sigma of the worst cross-node pair's clock uncertainty.
    pub localization_event_span_clock_margin_sigma: f64,
    /// Memory/latency safety bound on the derived cross-node lag.
    pub localization_event_span_max_cross_node_lag_seconds: f64,
    /// Event solves parked at once per cluster buffer; the oldest is
    /// dispatched (superseded) when one more arrives.
    pub localization_coverage_max_pending_per_buffer: usize,
    /// Cross-clock pairs search `baseline / c` plus this many sigma of the
    /// pair's combined clock uncertainty (`minimappr_core::pair_search_window`).
    pub localization_cross_node_clock_margin_sigma: f32,
    /// Cap on that margin.
    pub localization_cross_node_clock_margin_max_seconds: f32,
    /// Floor (m) of the bearing-cone radial std of an unobservable-range SRP
    /// solve (`SrpPhatConfig::cone_radial_std_floor_m`).
    pub localization_cone_radial_std_floor_m: f32,
    /// Extra height (m) the SRP near-field grid reaches above the highest
    /// active mic (`SrpPhatConfig::search_height_above_mics_m`); 0 = mic
    /// heights +- search padding (plan 2.3).
    pub localization_search_height_above_sensors_m: f32,
    /// |tau| (s) up to which a pair gets the GCC-PHAT phase-slope refinement
    /// (`LocalizationBandPolicy::phase_slope_max_tau_s`).
    pub localization_phase_slope_max_tau_seconds: f32,
    /// Place nodes from the firmware's `0x0080 position_fix` section (plan 4I,
    /// `crate::dsp_geometry_config::reported_position_fix`); off = legacy header.
    pub reported_position_fix_enabled: bool,
    /// HDOP x this = reported-GPS 1-sigma when the receiver states no accuracy.
    pub position_fix_gps_uere_m: f64,
    /// Floor on a pushed stationary estimate's spread (policy on only).
    pub position_fix_stationary_std_floor_m: f64,
    /// `MINIMAPPR_SITE_GEOMETRY_JSON`: same body as `POST /api/v1/dsp/geometry`.
    pub site_geometry_at_launch: Option<SiteGeometryPush>,
    /// Three point nodes (`height_constrained_solve_config.rs`).
    pub height_constrained: crate::height_constrained_solve_config::HeightConstrainedSolveConfig,
    /// Half-space of a `sirith_planar` node whose packet declares none
    /// (Python `core/planar_half_space.py`).
    pub localization_planar_half_space: HalfSpace,
}

impl Default for LocalizationSolveConfig {
    fn default() -> Self {
        Self {
            localization_max_solve_sensors: 16,
            localization_min_pair_baseline_m: 0.02,
            localization_pair_min_covered_fraction:
                minimappr_core::localization_pair_coverage::DEFAULT_MINIMUM_PAIR_COVERED_FRACTION,
            localization_pair_coverage_gap_dilation_seconds:
                minimappr_core::localization_pair_coverage::DEFAULT_GAP_DILATION_SECONDS,
            localization_cross_node_max_timeline_residual_seconds: 0.010,
            localization_timeline_residual_window_frames: 16,
            localization_timeline_residual_percentile: 50.0,
            localization_timeline_residual_over_limit_clear_ratio: 0.8,
            localization_clock_class_uncertainty_seconds: parse_clock_class_uncertainty_json(
                DEFAULT_CLOCK_CLASS_UNCERTAINTY_JSON,
            )
            .expect("default clock-class uncertainty JSON is valid"),
            localization_clock_unknown_uncertainty_seconds: 0.005,
            localization_timestamp_step_threshold_seconds: 0.002,
            localization_timestamp_step_recovery_holdoff_seconds: 30.0,
            localization_clock_pair_weighting_enabled: false,
            localization_timeline_step_reanchor_enabled: true,
            localization_timestamp_step_confirm_frames: 3,
            localization_late_frame_reanchor_stale_seconds:
                minimappr_core::sensor_stream_buffer::DEFAULT_LATE_FRAME_REANCHOR_STALE_SECONDS,
            localization_timeline_drift_slew_fraction: 0.5,
            localization_timeline_rate_fit_enabled: true,
            localization_trigger_noise_floor_relative_enabled: true,
            localization_trigger_noise_floor_relative_db: 8.0,
            localization_trigger_short_block_excess_enabled: false,
            localization_trigger_short_block_seconds: 0.005,
            localization_trigger_median_channel_level_enabled: true,
            localization_trigger_cross_channel_similarity_enabled: true,
            localization_solver_floor_relative_db: 3.0,
            localization_sensor_registry_stale_seconds: 120.0,
            localization_coverage_delivery_margin_seconds: 1.0,
            localization_event_span_clock_margin_sigma: 3.0,
            localization_event_span_max_cross_node_lag_seconds: 10.0,
            localization_coverage_max_pending_per_buffer: 8,
            localization_cross_node_clock_margin_sigma:
                minimappr_core::pair_search_window::DEFAULT_CROSS_NODE_CLOCK_MARGIN_SIGMA,
            localization_cross_node_clock_margin_max_seconds:
                minimappr_core::pair_search_window::DEFAULT_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS,
            localization_cone_radial_std_floor_m:
                minimappr_core::range_projection::CONE_RADIAL_STD_FLOOR_M as f32,
            localization_search_height_above_sensors_m: 0.0,
            localization_phase_slope_max_tau_seconds:
                minimappr_core::gcc_phat::DEFAULT_PHASE_SLOPE_MAX_TAU_S,
            reported_position_fix_enabled: false,
            position_fix_gps_uere_m: 5.0,
            position_fix_stationary_std_floor_m: 0.5,
            site_geometry_at_launch: None,
            height_constrained: Default::default(),
            localization_planar_half_space: HalfSpace::Upper,
        }
    }
}

#[derive(clap::Args, Clone, Debug)]
pub struct LocalizationSolveArgs {
    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_MAX_SOLVE_SENSORS",
        default_value_t = 16
    )]
    localization_max_solve_sensors: usize,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_MIN_PAIR_BASELINE_M",
        default_value_t = 0.02
    )]
    localization_min_pair_baseline_m: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_PAIR_MIN_COVERED_FRACTION",
        default_value_t = 0.85
    )]
    localization_pair_min_covered_fraction: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_PAIR_COVERAGE_GAP_DILATION_SECONDS",
        default_value_t = 0.0
    )]
    localization_pair_coverage_gap_dilation_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CROSS_NODE_MAX_TIMELINE_RESIDUAL_SECONDS",
        default_value_t = 0.010
    )]
    localization_cross_node_max_timeline_residual_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TIMELINE_RESIDUAL_WINDOW_FRAMES",
        default_value_t = 16
    )]
    localization_timeline_residual_window_frames: usize,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TIMELINE_RESIDUAL_PERCENTILE",
        default_value_t = 50.0
    )]
    localization_timeline_residual_percentile: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TIMELINE_RESIDUAL_OVER_LIMIT_CLEAR_RATIO",
        default_value_t = 0.8
    )]
    localization_timeline_residual_over_limit_clear_ratio: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CLOCK_CLASS_UNCERTAINTY_SECONDS",
        default_value = DEFAULT_CLOCK_CLASS_UNCERTAINTY_JSON,
        value_parser = parse_clock_class_uncertainty_json
    )]
    localization_clock_class_uncertainty_seconds: ClockClassUncertaintySeconds,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CLOCK_UNKNOWN_UNCERTAINTY_SECONDS",
        default_value_t = 0.005
    )]
    localization_clock_unknown_uncertainty_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TIMESTAMP_STEP_THRESHOLD_SECONDS",
        default_value_t = 0.002
    )]
    localization_timestamp_step_threshold_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TIMESTAMP_STEP_RECOVERY_HOLDOFF_SECONDS",
        default_value_t = 30.0
    )]
    localization_timestamp_step_recovery_holdoff_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CLOCK_PAIR_WEIGHTING_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    localization_clock_pair_weighting_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TIMELINE_STEP_REANCHOR_ENABLED",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    localization_timeline_step_reanchor_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TIMESTAMP_STEP_CONFIRM_FRAMES",
        default_value_t = 3
    )]
    localization_timestamp_step_confirm_frames: usize,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_LATE_FRAME_REANCHOR_STALE_SECONDS",
        default_value_t = 0.5
    )]
    localization_late_frame_reanchor_stale_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TIMELINE_DRIFT_SLEW_FRACTION",
        default_value_t = 0.5
    )]
    localization_timeline_drift_slew_fraction: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TIMELINE_RATE_FIT_ENABLED",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    localization_timeline_rate_fit_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TRIGGER_NOISE_FLOOR_RELATIVE_ENABLED",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    localization_trigger_noise_floor_relative_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TRIGGER_NOISE_FLOOR_RELATIVE_DB",
        default_value_t = 8.0
    )]
    localization_trigger_noise_floor_relative_db: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TRIGGER_SHORT_BLOCK_EXCESS_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    localization_trigger_short_block_excess_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TRIGGER_MEDIAN_CHANNEL_LEVEL_ENABLED",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    localization_trigger_median_channel_level_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TRIGGER_CROSS_CHANNEL_SIMILARITY_ENABLED",
        default_value_t = true,
        action = clap::ArgAction::Set
    )]
    localization_trigger_cross_channel_similarity_enabled: bool,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_TRIGGER_SHORT_BLOCK_SECONDS",
        default_value_t = 0.005
    )]
    localization_trigger_short_block_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_SOLVER_FLOOR_RELATIVE_DB",
        default_value_t = 3.0,
        allow_negative_numbers = true
    )]
    localization_solver_floor_relative_db: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_SENSOR_REGISTRY_STALE_SECONDS",
        default_value_t = 120.0
    )]
    localization_sensor_registry_stale_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_COVERAGE_DELIVERY_MARGIN_SECONDS",
        default_value_t = 1.0
    )]
    localization_coverage_delivery_margin_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_EVENT_SPAN_CLOCK_MARGIN_SIGMA",
        default_value_t = 3.0
    )]
    localization_event_span_clock_margin_sigma: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_EVENT_SPAN_MAX_CROSS_NODE_LAG_SECONDS",
        default_value_t = 10.0
    )]
    localization_event_span_max_cross_node_lag_seconds: f64,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_COVERAGE_MAX_PENDING_PER_BUFFER",
        default_value_t = 8
    )]
    localization_coverage_max_pending_per_buffer: usize,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CROSS_NODE_CLOCK_MARGIN_SIGMA",
        default_value_t = 3.0
    )]
    localization_cross_node_clock_margin_sigma: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS",
        default_value_t = 0.1
    )]
    localization_cross_node_clock_margin_max_seconds: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_CONE_RADIAL_STD_FLOOR_M",
        default_value_t = 200.0
    )]
    localization_cone_radial_std_floor_m: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_SEARCH_HEIGHT_ABOVE_SENSORS_M",
        default_value_t = 0.0
    )]
    localization_search_height_above_sensors_m: f32,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_PHASE_SLOPE_MAX_TAU_SECONDS",
        default_value_t = 200e-6
    )]
    localization_phase_slope_max_tau_seconds: f32,

    #[arg(
        long,
        env = "MINIMAPPR_REPORTED_POSITION_FIX_ENABLED",
        default_value_t = false,
        action = clap::ArgAction::Set
    )]
    reported_position_fix_enabled: bool,

    #[arg(long, env = "MINIMAPPR_POSITION_FIX_GPS_UERE_M", default_value_t = 5.0)]
    position_fix_gps_uere_m: f64,

    #[arg(
        long,
        env = "MINIMAPPR_POSITION_FIX_STATIONARY_STD_FLOOR_M",
        default_value_t = 0.5
    )]
    position_fix_stationary_std_floor_m: f64,

    #[arg(long, env = "MINIMAPPR_SITE_GEOMETRY_JSON", value_parser = parse_site_geometry_json)]
    site_geometry_json: Option<SiteGeometryPush>,

    #[command(flatten)]
    height_constrained: crate::height_constrained_solve_config::HeightConstrainedSolveArgs,

    #[arg(
        long,
        env = "MINIMAPPR_LOCALIZATION_PLANAR_HALF_SPACE",
        default_value = "upper",
        value_parser = ["upper", "lower", "none"]
    )]
    localization_planar_half_space: String,
}

impl LocalizationSolveArgs {
    pub fn into_config(self) -> LocalizationSolveConfig {
        LocalizationSolveConfig {
            localization_max_solve_sensors: self.localization_max_solve_sensors,
            localization_min_pair_baseline_m: self.localization_min_pair_baseline_m,
            localization_pair_min_covered_fraction: self.localization_pair_min_covered_fraction,
            localization_pair_coverage_gap_dilation_seconds: self
                .localization_pair_coverage_gap_dilation_seconds,
            localization_cross_node_max_timeline_residual_seconds: self
                .localization_cross_node_max_timeline_residual_seconds,
            localization_timeline_residual_window_frames: self
                .localization_timeline_residual_window_frames,
            localization_timeline_residual_percentile: self
                .localization_timeline_residual_percentile,
            localization_timeline_residual_over_limit_clear_ratio: self
                .localization_timeline_residual_over_limit_clear_ratio,
            localization_clock_class_uncertainty_seconds: self
                .localization_clock_class_uncertainty_seconds,
            localization_clock_unknown_uncertainty_seconds: self
                .localization_clock_unknown_uncertainty_seconds,
            localization_timestamp_step_threshold_seconds: self
                .localization_timestamp_step_threshold_seconds,
            localization_timestamp_step_recovery_holdoff_seconds: self
                .localization_timestamp_step_recovery_holdoff_seconds,
            localization_clock_pair_weighting_enabled: self
                .localization_clock_pair_weighting_enabled,
            localization_timeline_step_reanchor_enabled: self
                .localization_timeline_step_reanchor_enabled,
            localization_timestamp_step_confirm_frames: self
                .localization_timestamp_step_confirm_frames,
            localization_late_frame_reanchor_stale_seconds: self
                .localization_late_frame_reanchor_stale_seconds,
            localization_timeline_drift_slew_fraction: self
                .localization_timeline_drift_slew_fraction,
            localization_timeline_rate_fit_enabled: self.localization_timeline_rate_fit_enabled,
            localization_trigger_noise_floor_relative_enabled: self
                .localization_trigger_noise_floor_relative_enabled,
            localization_trigger_noise_floor_relative_db: self
                .localization_trigger_noise_floor_relative_db,
            localization_trigger_short_block_excess_enabled: self
                .localization_trigger_short_block_excess_enabled,
            localization_trigger_short_block_seconds: self.localization_trigger_short_block_seconds,
            localization_trigger_median_channel_level_enabled: self
                .localization_trigger_median_channel_level_enabled,
            localization_trigger_cross_channel_similarity_enabled: self
                .localization_trigger_cross_channel_similarity_enabled,
            localization_solver_floor_relative_db: self.localization_solver_floor_relative_db,
            localization_sensor_registry_stale_seconds: self
                .localization_sensor_registry_stale_seconds,
            localization_coverage_delivery_margin_seconds: self
                .localization_coverage_delivery_margin_seconds,
            localization_event_span_clock_margin_sigma: self
                .localization_event_span_clock_margin_sigma,
            localization_event_span_max_cross_node_lag_seconds: self
                .localization_event_span_max_cross_node_lag_seconds,
            localization_coverage_max_pending_per_buffer: self
                .localization_coverage_max_pending_per_buffer
                .max(1),
            localization_cross_node_clock_margin_sigma: self
                .localization_cross_node_clock_margin_sigma,
            localization_cross_node_clock_margin_max_seconds: self
                .localization_cross_node_clock_margin_max_seconds,
            localization_cone_radial_std_floor_m: self.localization_cone_radial_std_floor_m,
            localization_search_height_above_sensors_m: self
                .localization_search_height_above_sensors_m,
            localization_phase_slope_max_tau_seconds: self.localization_phase_slope_max_tau_seconds,
            reported_position_fix_enabled: self.reported_position_fix_enabled,
            position_fix_gps_uere_m: self.position_fix_gps_uere_m,
            position_fix_stationary_std_floor_m: self.position_fix_stationary_std_floor_m,
            site_geometry_at_launch: self.site_geometry_json,
            height_constrained: self.height_constrained.into_config(),
            localization_planar_half_space: HalfSpace::from_wire_str(
                &self.localization_planar_half_space,
            ),
        }
    }
}

/// `{"<time_quality>": seconds, ...}`; every value finite and non-negative.
fn parse_clock_class_uncertainty_json(raw: &str) -> Result<ClockClassUncertaintySeconds, String> {
    let by_class: BTreeMap<String, f64> =
        serde_json::from_str(raw).map_err(|error| format!("invalid JSON object: {error}"))?;
    if let Some((class, value)) = by_class
        .iter()
        .find(|(_, value)| !value.is_finite() || **value < 0.0)
    {
        return Err(format!(
            "{class}: uncertainty must be finite and >= 0, got {value}"
        ));
    }
    Ok(ClockClassUncertaintySeconds(by_class))
}

/// A malformed launch geometry fails startup: silently solving in a frame
/// Python did not ask for would publish positions it then rejects.
fn parse_site_geometry_json(raw: &str) -> Result<SiteGeometryPush, String> {
    serde_json::from_str(raw).map_err(|error| format!("invalid site geometry: {error}"))
}

#[cfg(test)]
#[path = "localization_solve_config_tests.rs"]
mod tests;
