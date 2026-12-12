//! Per-node clock evidence one solve uses (shared contract between R5 clock
//! evidence, which produces it, and R7 pair admission, which consumes it).
//!
//! Policy (owner decision): weak clocks never exclude a pair by class; they
//! widen `timing_uncertainty_seconds`. Only a *measured* timeline residual over
//! `localization_cross_node_max_timeline_residual_seconds` drops that node's
//! cross-node pairs (`residual_over_hard_limit`); its own channels still solve
//! its own triggers. A node with no common timebase (audio off packet time,
//! or a FREE_RUNNING / unreported clock skewed past trust) likewise loses its cross-node
//! pairs (`cross_node_clock_untrusted`), as on the Python path
//! (`minimappr/core/cross_node_timing_trust.py`). The flag comes from a windowed residual with hysteresis;
//! with the timeline discipline on, steps are re-anchored and drift slewed
//! before the residual gets there (`NodeTimelineCorrections` below).

use std::collections::BTreeMap;

use minimappr_core::{
    localization_sensor_entry::NodeTimeQuality,
    timeline_discipline::{TimelineCorrection, TimelineCorrectionKind},
    timestamp_step_detector::SampleTimelineMapping,
};

/// Clock assessment of one node at the moment a solve is triggered.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NodeClockAssessment {
    pub(crate) node_id: String,
    pub(crate) time_quality: NodeTimeQuality,
    /// Largest of: clock-class default, reported holdover error, measured
    /// timeline residual, and an active post-step penalty. Never unknown: an
    /// unknown class takes the configured conservative default.
    pub(crate) timing_uncertainty_seconds: f64,
    /// Measured deviation of packet timestamps from the node's own nominal-rate
    /// timeline, as a percentile over its recent frames; `None` until measured
    /// or while its audio is not on packet time.
    pub(crate) timeline_residual_seconds: Option<f64>,
    pub(crate) last_timestamp_step_ns: Option<i64>,
    pub(crate) timestamp_step_count: u32,
    /// Set when the windowed residual exceeds the hard limit; cleared only
    /// below the limit times the configured clear ratio (hysteresis).
    pub(crate) residual_over_hard_limit: bool,
    /// Latest segment off packet time, or a FREE_RUNNING (or unreported) clock skewed from
    /// server time past `max_trusted_node_clock_skew_seconds`: its packet
    /// time cannot be compared with another node's.
    pub(crate) cross_node_clock_untrusted: bool,
    /// Confirmed timestamp steps the node's buffer timeline was re-anchored on.
    pub(crate) timeline_step_reanchor_count: u32,
    /// Drift slews of the node's buffer timeline origin.
    pub(crate) timeline_drift_slew_count: u32,
}

/// Snapshot of every node's assessment, keyed by node id, taken at trigger and
/// carried with the solve (like the sensor layout snapshot).
pub(crate) type NodeClockAssessments = BTreeMap<String, NodeClockAssessment>;

/// Timeline change the worker applies to every buffer channel of the node
/// after one segment (`apply_to_buffer` in `dsp_node_timeline_rate.rs`): the
/// last fitted line of the segment if any, then the origin shifts made after
/// it (summed: each is an origin shift of one mapping).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NodeTimelineCorrections {
    /// Shifts since `fitted_timeline` (or since the segment start).
    pub(crate) origin_shift_ns: i128,
    pub(crate) step_reanchors: u32,
    pub(crate) drift_slews: u32,
    /// Latest rate fit of the segment (use-case plan 4F; flag-gated).
    pub(crate) fitted_timeline: Option<SampleTimelineMapping>,
    pub(crate) rate_fits: u32,
}

impl NodeTimelineCorrections {
    pub(crate) fn add(&mut self, correction: TimelineCorrection) {
        self.origin_shift_ns += correction.origin_shift_ns;
        match correction.kind {
            TimelineCorrectionKind::StepReanchor => self.step_reanchors += 1,
            TimelineCorrectionKind::DriftSlew => self.drift_slews += 1,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.step_reanchors == 0 && self.drift_slews == 0 && self.rate_fits == 0
    }
}

/// A clock class's configured 1-sigma. Unknown class, or a class the
/// configured map leaves out, takes the conservative unknown default:
/// widened, never excluded.
pub(crate) fn class_default_uncertainty_seconds(
    clock_class_uncertainty_seconds: &BTreeMap<String, f64>,
    unknown_uncertainty_seconds: f64,
    time_quality: NodeTimeQuality,
) -> f64 {
    if time_quality == NodeTimeQuality::Unknown {
        return unknown_uncertainty_seconds;
    }
    // The map is keyed by the same spellings the enum serializes to.
    serde_json::to_value(time_quality)
        .ok()
        .and_then(|class| clock_class_uncertainty_seconds.get(class.as_str()?).copied())
        .unwrap_or(unknown_uncertainty_seconds)
}

/// `time_quality`'s class default under `config`: a node's nominal clock
/// sigma before any holdover, residual or step evidence widens it.
pub(crate) fn clock_class_default_uncertainty_seconds(
    config: &crate::localization_solve_config::LocalizationSolveConfig,
    time_quality: NodeTimeQuality,
) -> f64 {
    class_default_uncertainty_seconds(
        &config.localization_clock_class_uncertainty_seconds.0,
        config.localization_clock_unknown_uncertainty_seconds,
        time_quality,
    )
}
