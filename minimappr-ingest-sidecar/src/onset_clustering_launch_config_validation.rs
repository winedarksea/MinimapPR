//! Validation of `MINIMAPPR_ONSET_CLUSTERING_CONFIG_JSON` (plan package 1C).
//!
//! The same rule table as Python's
//! `minimappr/core/onset_clustering_sidecar_config_validation.py`, applied to
//! the raw JSON object so type errors (a bool for a number, a float for a
//! count) are caught by the same rule as Python's, not by serde first. Both
//! languages replay `tests/fixtures/onset_clustering_forwarding_cases.json`.
//!
//! Keys may be missing here (a hand-written launch keeps the defaults for
//! them); Python always forwards the complete dict and rejects a missing key.
//! An unknown key is rejected on both sides: it means the two sides drifted.

use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug)]
enum FieldKind {
    Bool,
    Integer,
    Float,
    /// Rust-only `correlation_band_max_hz`: null or a positive number.
    OptionalFloat,
}

#[derive(Clone, Copy, Debug)]
struct FieldRule {
    kind: FieldKind,
    lower: Option<f64>,
    lower_inclusive: bool,
    upper: Option<f64>,
    upper_inclusive: bool,
}

const fn rule(kind: FieldKind) -> FieldRule {
    FieldRule {
        kind,
        lower: None,
        lower_inclusive: true,
        upper: None,
        upper_inclusive: true,
    }
}
const fn at_least(kind: FieldKind, lower: f64) -> FieldRule {
    FieldRule {
        lower: Some(lower),
        ..rule(kind)
    }
}
const fn above(kind: FieldKind, lower: f64) -> FieldRule {
    FieldRule {
        lower: Some(lower),
        lower_inclusive: false,
        ..rule(kind)
    }
}

const BOOL: FieldRule = rule(FieldKind::Bool);
const FINITE: FieldRule = rule(FieldKind::Float);
const NON_NEGATIVE: FieldRule = at_least(FieldKind::Float, 0.0);
const POSITIVE: FieldRule = above(FieldKind::Float, 0.0);
const UNIT_INTERVAL: FieldRule = FieldRule {
    upper: Some(1.0),
    ..NON_NEGATIVE
};
const COUNT_AT_LEAST_ONE: FieldRule = at_least(FieldKind::Integer, 1.0);
const COUNT_NON_NEGATIVE: FieldRule = at_least(FieldKind::Integer, 0.0);

/// One rule per forwarded key (plus the Rust-only correlation ceiling).
const FIELD_RULES: &[(&str, FieldRule)] = &[
    // --- sidecar launch layer ---
    ("enabled", BOOL),
    ("analysis_pre_trigger_seconds", NON_NEGATIVE),
    ("analysis_post_trigger_seconds", POSITIVE),
    ("buffer_wait_max_seconds", NON_NEGATIVE),
    ("buffer_wait_total_cap_seconds", NON_NEGATIVE),
    ("promote_band_distinct_tentative", BOOL),
    ("dedupe_ttl_seconds", NON_NEGATIVE),
    // --- onset detection ---
    ("subband_count", COUNT_AT_LEAST_ONE),
    ("hop_seconds", POSITIVE),
    ("band_min_hz", POSITIVE),
    ("band_max_hz", POSITIVE),
    ("flux_threshold_mad_multiplier", NON_NEGATIVE),
    ("min_separation_seconds", NON_NEGATIVE),
    ("max_onsets_per_window", COUNT_AT_LEAST_ONE),
    ("active_band_snr_db", FINITE),
    // --- frames and correlation ---
    ("frame_seconds", POSITIVE),
    ("frame_pre_roll_seconds", NON_NEGATIVE),
    ("narrowband_bandwidth_hz", NON_NEGATIVE),
    (
        "frame_max_intra_node_weight_share",
        FieldRule {
            upper: Some(1.0),
            ..POSITIVE
        },
    ),
    (
        "correlation_band_max_hz",
        above(FieldKind::OptionalFloat, 0.0),
    ),
    // Rust-only phone-mesh switches; the server leaves them off.
    ("envelope_correlation_on_all_cross_node_pairs", BOOL),
    // --- SRP grid ---
    ("srp_azimuth_step_deg", POSITIVE),
    ("srp_elevation_step_deg", POSITIVE),
    ("srp_grid_min_range_m", POSITIVE),
    ("srp_grid_max_range_m", POSITIVE),
    ("srp_grid_ring_count", COUNT_AT_LEAST_ONE),
    ("srp_peaks_per_frame", COUNT_AT_LEAST_ONE),
    ("srp_peak_min_relative_height", UNIT_INTERVAL),
    ("srp_node_grid_ring_count", COUNT_NON_NEGATIVE),
    ("srp_node_grid_min_range_m", POSITIVE),
    ("srp_node_grid_max_range_m", POSITIVE),
    ("srp_node_grid_azimuth_step_deg", POSITIVE),
    ("srp_node_grid_elevation_step_deg", POSITIVE),
    ("srp_pool_pair_curves_over_grid_cells", BOOL),
    // --- clustering ---
    ("cluster_radius_m", POSITIVE),
    ("cluster_range_fraction", NON_NEGATIVE),
    ("cluster_angle_deg", POSITIVE),
    ("cluster_min_weight_fraction", UNIT_INTERVAL),
    ("cluster_max_count", COUNT_AT_LEAST_ONE),
    // --- echo, level and persistence checks ---
    ("echo_min_lag_seconds", POSITIVE),
    ("echo_max_lag_seconds", POSITIVE),
    ("echo_min_independent_fraction", UNIT_INTERVAL),
    ("level_consistency_margin_db", NON_NEGATIVE),
    ("persistence_min_independent_onsets", COUNT_NON_NEGATIVE),
    ("near_node_level_tolerance_db", NON_NEGATIVE),
    ("same_source_max_tdoa_difference_seconds", NON_NEGATIVE),
    ("compact_array_max_aperture_m", POSITIVE),
    // --- ground / canopy prior and height twins ---
    ("ground_prior_enabled", BOOL),
    ("node_height_above_ground_m", NON_NEGATIVE),
    ("source_max_height_above_ground_m", POSITIVE),
    ("planar_layout_max_flatness_ratio", NON_NEGATIVE),
    (
        "height_mirror_min_score_ratio",
        at_least(FieldKind::Float, 1.0),
    ),
    // --- range observability profile ---
    ("range_profile_enabled", BOOL),
    ("range_profile_min_range_m", POSITIVE),
    ("range_profile_max_range_m", POSITIVE),
    (
        "range_profile_sample_count",
        at_least(FieldKind::Integer, 2.0),
    ),
    ("range_profile_cone_half_angle_deg", NON_NEGATIVE),
    ("range_profile_cone_step_deg", POSITIVE),
    (
        "range_profile_support_ratio",
        FieldRule {
            upper: Some(1.0),
            upper_inclusive: false,
            ..POSITIVE
        },
    ),
    (
        "range_observable_max_interval_ratio",
        above(FieldKind::Float, 1.0),
    ),
    (
        "range_observable_interval_floor_aperture_fraction",
        NON_NEGATIVE,
    ),
];

/// `(larger, smaller, strictly_greater)`, checked on the parsed config so a
/// missing key compares against its default.
pub(super) const ORDERING_RULES: &[(&str, &str, bool)] = &[
    ("band_max_hz", "band_min_hz", true),
    ("srp_grid_max_range_m", "srp_grid_min_range_m", true),
    (
        "srp_node_grid_max_range_m",
        "srp_node_grid_min_range_m",
        false,
    ),
    ("echo_max_lag_seconds", "echo_min_lag_seconds", true),
    (
        "range_profile_max_range_m",
        "range_profile_min_range_m",
        true,
    ),
    (
        "buffer_wait_total_cap_seconds",
        "buffer_wait_max_seconds",
        false,
    ),
];

#[cfg(test)]
pub(super) fn field_rule_keys() -> impl Iterator<Item = &'static str> {
    FIELD_RULES.iter().map(|(name, _)| *name)
}

const ENABLED_KEY: &str = "enabled";

/// Whether the raw object turns clustering on (absent = the default, off).
pub(super) fn raw_clustering_enabled(raw: &Map<String, Value>) -> bool {
    raw.get(ENABLED_KEY) == Some(&Value::Bool(true))
}

/// Field-level problems of the raw JSON object: unknown keys, wrong types,
/// out-of-range values. Empty = valid. Unknown keys and the `enabled` flag
/// are always checked; every other value only while clustering is enabled
/// (Python: `onset_clustering_forwarded_config_errors`): off, the values are
/// never used and some that `Settings` accepts must not fail launch.
pub(super) fn raw_field_errors(raw: &Map<String, Value>) -> Vec<String> {
    let mut errors: Vec<String> = raw
        .keys()
        .filter(|key| !FIELD_RULES.iter().any(|(name, _)| name == key))
        .map(|key| format!("unknown onset clustering config key: {key}"))
        .collect();
    let check_every_value = raw_clustering_enabled(raw);
    for (name, field_rule) in FIELD_RULES {
        if !check_every_value && *name != ENABLED_KEY {
            continue;
        }
        if let Some(value) = raw.get(*name) {
            if let Some(error) = field_error(name, value, field_rule) {
                errors.push(error);
            }
        }
    }
    errors
}

/// Cross-field ordering problems of the complete (defaults-filled) config.
pub(super) fn ordering_errors(complete: &Map<String, Value>) -> Vec<String> {
    ORDERING_RULES
        .iter()
        .filter_map(|(larger, smaller, strict)| {
            let larger_value = complete.get(*larger)?.as_f64()?;
            let smaller_value = complete.get(*smaller)?.as_f64()?;
            let violated =
                larger_value < smaller_value || (*strict && larger_value == smaller_value);
            violated.then(|| {
                format!(
                    "{larger} must be {} {smaller}",
                    if *strict { ">" } else { ">=" }
                )
            })
        })
        .collect()
}

fn field_error(name: &str, value: &Value, field_rule: &FieldRule) -> Option<String> {
    let number = match field_rule.kind {
        FieldKind::Bool => {
            return (!value.is_boolean()).then(|| format!("{name} must be a bool"));
        }
        FieldKind::Integer => {
            if !(value.is_i64() || value.is_u64()) {
                return Some(format!("{name} must be an integer"));
            }
            value.as_f64()?
        }
        FieldKind::Float => match value.as_f64() {
            Some(number) => number,
            None => return Some(format!("{name} must be a number")),
        },
        FieldKind::OptionalFloat => match value {
            Value::Null => return None,
            other => match other.as_f64() {
                Some(number) => number,
                None => return Some(format!("{name} must be null or a number")),
            },
        },
    };
    if !number.is_finite() {
        return Some(format!("{name} must be finite"));
    }
    if let Some(lower) = field_rule.lower {
        if number < lower || (number == lower && !field_rule.lower_inclusive) {
            let op = if field_rule.lower_inclusive {
                ">="
            } else {
                ">"
            };
            return Some(format!("{name} must be {op} {lower}"));
        }
    }
    if let Some(upper) = field_rule.upper {
        if number > upper || (number == upper && !field_rule.upper_inclusive) {
            let op = if field_rule.upper_inclusive {
                "<="
            } else {
                "<"
            };
            return Some(format!("{name} must be {op} {upper}"));
        }
    }
    None
}
