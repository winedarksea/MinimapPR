"""Validation of the onset clustering config forwarded to the ingest sidecar
(``MINIMAPPR_ONSET_CLUSTERING_CONFIG_JSON``, plan package 1C).

Every forwarded field has exactly one rule here; the sidecar applies the same
table in ``onset_clustering_launch_config_validation.rs``, and both languages
replay ``tests/fixtures/onset_clustering_forwarding_cases.json`` (invalid and
boundary-valid values) so they accept and reject the same configs. The rules
include every ``Settings`` onset check in ``config.py`` and add the fields
Settings leaves unchecked, rejecting only meaningless values (a negative TTL,
wait or margin, a non-finite number), so a bad value fails at sidecar launch
instead of silently running a different policy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class OnsetConfigFieldRule:
    """kind: "bool" | "int" | "float". Bounds are optional; ``*_inclusive``
    says whether the bound itself is allowed."""

    kind: str
    lower: float | None = None
    lower_inclusive: bool = True
    upper: float | None = None
    upper_inclusive: bool = True


_BOOL = OnsetConfigFieldRule("bool")
_FINITE = OnsetConfigFieldRule("float")
_NON_NEGATIVE = OnsetConfigFieldRule("float", lower=0.0)
_POSITIVE = OnsetConfigFieldRule("float", lower=0.0, lower_inclusive=False)
_UNIT_INTERVAL = OnsetConfigFieldRule("float", lower=0.0, upper=1.0)
_COUNT_AT_LEAST_ONE = OnsetConfigFieldRule("int", lower=1)
_COUNT_NON_NEGATIVE = OnsetConfigFieldRule("int", lower=0)

ONSET_CLUSTERING_FORWARDED_FIELD_RULES: dict[str, OnsetConfigFieldRule] = {
    # --- sidecar launch layer ---
    "enabled": _BOOL,
    "analysis_pre_trigger_seconds": _NON_NEGATIVE,
    "analysis_post_trigger_seconds": _POSITIVE,
    "buffer_wait_max_seconds": _NON_NEGATIVE,
    "buffer_wait_total_cap_seconds": _NON_NEGATIVE,
    "dedupe_ttl_seconds": _NON_NEGATIVE,
    "promote_band_distinct_tentative": _BOOL,
    # --- onset detection ---
    "subband_count": _COUNT_AT_LEAST_ONE,
    "hop_seconds": _POSITIVE,
    "band_min_hz": _POSITIVE,
    "band_max_hz": _POSITIVE,
    "flux_threshold_mad_multiplier": _NON_NEGATIVE,
    "min_separation_seconds": _NON_NEGATIVE,
    "max_onsets_per_window": _COUNT_AT_LEAST_ONE,
    "active_band_snr_db": _FINITE,
    # --- frames and correlation ---
    "frame_seconds": _POSITIVE,
    "frame_pre_roll_seconds": _NON_NEGATIVE,
    "narrowband_bandwidth_hz": _NON_NEGATIVE,
    "frame_max_intra_node_weight_share": OnsetConfigFieldRule("float", lower=0.0, lower_inclusive=False, upper=1.0),
    # --- SRP grid ---
    "srp_azimuth_step_deg": _POSITIVE,
    "srp_elevation_step_deg": _POSITIVE,
    "srp_grid_min_range_m": _POSITIVE,
    "srp_grid_max_range_m": _POSITIVE,
    "srp_grid_ring_count": _COUNT_AT_LEAST_ONE,
    "srp_peaks_per_frame": _COUNT_AT_LEAST_ONE,
    "srp_peak_min_relative_height": _UNIT_INTERVAL,
    "srp_node_grid_ring_count": _COUNT_NON_NEGATIVE,
    "srp_node_grid_min_range_m": _POSITIVE,
    "srp_node_grid_max_range_m": _POSITIVE,
    "srp_node_grid_azimuth_step_deg": _POSITIVE,
    "srp_node_grid_elevation_step_deg": _POSITIVE,
    # --- clustering ---
    "cluster_radius_m": _POSITIVE,
    "cluster_range_fraction": _NON_NEGATIVE,
    "cluster_angle_deg": _POSITIVE,
    "cluster_min_weight_fraction": _UNIT_INTERVAL,
    "cluster_max_count": _COUNT_AT_LEAST_ONE,
    # --- echo, level and persistence checks ---
    "echo_min_lag_seconds": _POSITIVE,
    "echo_max_lag_seconds": _POSITIVE,
    "echo_min_independent_fraction": _UNIT_INTERVAL,
    "level_consistency_margin_db": _NON_NEGATIVE,
    "persistence_min_independent_onsets": _COUNT_NON_NEGATIVE,
    "near_node_level_tolerance_db": _NON_NEGATIVE,
    "same_source_max_tdoa_difference_seconds": _NON_NEGATIVE,
    "compact_array_max_aperture_m": _POSITIVE,
    # --- ground / canopy prior and height twins ---
    "ground_prior_enabled": _BOOL,
    "node_height_above_ground_m": _NON_NEGATIVE,
    "source_max_height_above_ground_m": _POSITIVE,
    "planar_layout_max_flatness_ratio": _NON_NEGATIVE,
    "height_mirror_min_score_ratio": OnsetConfigFieldRule("float", lower=1.0),
    # --- range observability profile ---
    "range_profile_enabled": _BOOL,
    "range_profile_min_range_m": _POSITIVE,
    "range_profile_max_range_m": _POSITIVE,
    "range_profile_sample_count": OnsetConfigFieldRule("int", lower=2),
    "range_profile_cone_half_angle_deg": _NON_NEGATIVE,
    "range_profile_cone_step_deg": _POSITIVE,
    "range_profile_support_ratio": OnsetConfigFieldRule(
        "float", lower=0.0, lower_inclusive=False, upper=1.0, upper_inclusive=False
    ),
    "range_observable_max_interval_ratio": OnsetConfigFieldRule("float", lower=1.0, lower_inclusive=False),
    "range_observable_interval_floor_aperture_fraction": _NON_NEGATIVE,
}

# (larger, smaller, strictly_greater): larger must exceed (or, when not
# strict, at least equal) smaller.
ONSET_CLUSTERING_FORWARDED_ORDERING_RULES: tuple[tuple[str, str, bool], ...] = (
    ("band_max_hz", "band_min_hz", True),
    ("srp_grid_max_range_m", "srp_grid_min_range_m", True),
    ("srp_node_grid_max_range_m", "srp_node_grid_min_range_m", False),
    ("echo_max_lag_seconds", "echo_min_lag_seconds", True),
    ("range_profile_max_range_m", "range_profile_min_range_m", True),
    ("buffer_wait_total_cap_seconds", "buffer_wait_max_seconds", False),
)


def _field_error(name: str, value: object, rule: OnsetConfigFieldRule) -> str | None:
    if rule.kind == "bool":
        return None if isinstance(value, bool) else f"{name} must be a bool"
    if rule.kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{name} must be an integer"
        number = float(value)
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{name} must be a number"
        number = float(value)
        if not math.isfinite(number):
            return f"{name} must be finite"
    if rule.lower is not None and (number < rule.lower or (number == rule.lower and not rule.lower_inclusive)):
        return f"{name} must be {'>=' if rule.lower_inclusive else '>'} {rule.lower}"
    if rule.upper is not None and (number > rule.upper or (number == rule.upper and not rule.upper_inclusive)):
        return f"{name} must be {'<=' if rule.upper_inclusive else '<'} {rule.upper}"
    return None


ONSET_CLUSTERING_ENABLED_KEY = "enabled"


def onset_clustering_forwarded_config_errors(config: dict[str, object]) -> list[str]:
    """Every problem with a forwarded config dict (empty = valid). The key set
    must be exactly the rule table's: a key the sidecar does not know, or a
    missing one, means the two sides drifted.

    Values are only checked while clustering is enabled: with it off they are
    never used, and some values ``Settings`` accepts (e.g.
    ``frame_max_intra_node_weight_share = 0``) must not fail sidecar launch.
    The sidecar applies the same rule (``raw_field_errors``)."""
    errors = [f"unknown onset clustering config key: {key}" for key in sorted(set(config) - set(ONSET_CLUSTERING_FORWARDED_FIELD_RULES))]
    errors += [f"missing onset clustering config key: {key}" for key in sorted(set(ONSET_CLUSTERING_FORWARDED_FIELD_RULES) - set(config))]
    enabled_rule = ONSET_CLUSTERING_FORWARDED_FIELD_RULES[ONSET_CLUSTERING_ENABLED_KEY]
    if ONSET_CLUSTERING_ENABLED_KEY in config and (
        error := _field_error(ONSET_CLUSTERING_ENABLED_KEY, config[ONSET_CLUSTERING_ENABLED_KEY], enabled_rule)
    ):
        errors.append(error)
    if errors or config.get(ONSET_CLUSTERING_ENABLED_KEY) is not True:
        return errors
    for name, rule in ONSET_CLUSTERING_FORWARDED_FIELD_RULES.items():
        if (error := _field_error(name, config[name], rule)) is not None:
            errors.append(error)
    if errors:
        return errors
    for larger, smaller, strict in ONSET_CLUSTERING_FORWARDED_ORDERING_RULES:
        larger_value, smaller_value = config[larger], config[smaller]
        if larger_value < smaller_value or (strict and larger_value == smaller_value):
            errors.append(f"{larger} must be {'>' if strict else '>='} {smaller}")
    return errors


def validate_onset_clustering_forwarded_config(config: dict[str, object]) -> None:
    errors = onset_clustering_forwarded_config_errors(config)
    if errors:
        raise ValueError("invalid onset clustering sidecar config: " + "; ".join(errors))
