"""Settings keys added by the localization overhaul: defaults, names, validation.

``Settings`` (config.py) declares the fields; this module owns their default
values, allowed vocabularies and validation so config.py carries no new
operational constants. Keys in ``RUST_FORWARDED_LOCALIZATION_SETTING_KEYS`` are
passed to the ingest sidecar as ``MINIMAPPR_<KEY_UPPER>`` env vars (dict values
as JSON) by ``ingest_sidecar_runtime.py``; the Rust side reads the same names.
"""

from __future__ import annotations

import json
import math

from minimappr.core.position_observation_config import (
    POSITION_OBSERVATION_P5_SETTING_KEYS,
    position_observation_setting_errors,
)
from minimappr.core.track_association_gate_floor import (
    ASSOCIATION_FIX_PAIR_GATE_SETTING_KEYS,
    association_fix_pair_gate_setting_errors,
)
from minimappr.core.tracking_mode_config import (  # noqa: F401  (re-exported vocabulary)
    TRACKING_MODE_DEFAULT_CATEGORY_KEY,
    default_tracking_mode_by_category,
    tracking_mode_by_category_errors,
)
from minimappr.models import TimeQuality

# --- Rust-forwarded defaults ---------------------------------------------------
# Upper bound on sensors in one solve; bounds SRP cost as clusters grow.
DEFAULT_LOCALIZATION_MAX_SOLVE_SENSORS = 16
# Pairs shorter than this carry almost no TDOA information at audio rates.
DEFAULT_LOCALIZATION_MIN_PAIR_BASELINE_M = 0.02
# A node whose measured timeline residual exceeds this is known to be wrong
# (not merely uncertain), so its cross-node pairs are dropped.
DEFAULT_LOCALIZATION_CROSS_NODE_MAX_TIMELINE_RESIDUAL_SECONDS = 0.010
# The residual compared with that limit is a percentile over the node's last
# few frames, with hysteresis on the flag, so one late-stamped frame (jitter)
# cannot drop a node's cross-node pairs for the solve that snapshots it.
DEFAULT_LOCALIZATION_TIMELINE_RESIDUAL_WINDOW_FRAMES = 16
DEFAULT_LOCALIZATION_TIMELINE_RESIDUAL_PERCENTILE = 50.0
# Once over the limit, the flag clears only at limit * ratio.
DEFAULT_LOCALIZATION_TIMELINE_RESIDUAL_OVER_LIMIT_CLEAR_RATIO = 0.8
# Applied when a node reports no recognisable time_quality. Conservative but
# not exclusionary: weak clocks widen the error, they never drop a pair.
DEFAULT_LOCALIZATION_CLOCK_UNKNOWN_UNCERTAINTY_SECONDS = 0.005
DEFAULT_LOCALIZATION_TIMESTAMP_STEP_THRESHOLD_SECONDS = 0.002
DEFAULT_LOCALIZATION_TIMESTAMP_STEP_RECOVERY_HOLDOFF_SECONDS = 30.0
# C3: weight cross-node SRP pairs by their clocks' inverse variance and keep a
# node over the residual hard limit in the solve at that weight instead of
# dropping its cross-node pairs. Off until gated (moves the Rust SRP solve).
DEFAULT_LOCALIZATION_CLOCK_PAIR_WEIGHTING_ENABLED = False
# Timeline discipline (core/timeline_discipline.py, owner decision 2026-11-25):
# a confirmed step re-anchors the node's buffer timeline, and drift is slewed
# once the windowed residual passes half the hard limit, so a 20 ppm crystal
# never reaches it. Three 20-32 ms frames confirm a step (~100 ms); one late
# frame back on the old timeline is jitter and cancels it.
DEFAULT_LOCALIZATION_TIMELINE_STEP_REANCHOR_ENABLED = True
DEFAULT_LOCALIZATION_TIMESTAMP_STEP_CONFIRM_FRAMES = 3
# Seconds of consecutive time-placed audio older than a whole sensor buffer
# before it is treated as a backward wall-clock step (buffer re-anchored)
# rather than late stragglers (dropped, buffer kept). A duration, not a frame
# count, so it means the same at every frame size. Mirrored in
# minimappr-core `DEFAULT_LATE_FRAME_REANCHOR_STALE_SECONDS`.
DEFAULT_LOCALIZATION_LATE_FRAME_REANCHOR_STALE_SECONDS = 0.5
DEFAULT_LOCALIZATION_TIMELINE_DRIFT_SLEW_FRACTION = 0.5
# Plan 4F: time each node's buffer on its fitted packet-clock rate (the slew
# stays as the safety net). On since the 4K drift gate: 20 ppm cross-node lag
# error rms 3050 -> 25 us (Rust), placement rms 2740 -> 4 us (Python).
DEFAULT_LOCALIZATION_TIMELINE_RATE_FIT_ENABLED = True
DEFAULT_LOCALIZATION_TRIGGER_NOISE_FLOOR_RELATIVE_ENABLED = True
# Shared with the Python-ingest ``trigger_noise_floor_relative_snr_db`` so both
# ingest paths admit the same events by default.
DEFAULT_NOISE_FLOOR_RELATIVE_TRIGGER_SNR_DB = 8.0
# Short-block excess candidate (both ingest paths, default off): 5 ms resolves a
# chip inside a 20 ms frame while a block still holds 240 samples at 48 kHz, so
# its noise-RMS spread stays ~0.4 dB (docs/faint_call_admission_results.md).
DEFAULT_TRIGGER_SHORT_BLOCK_SECONDS = 0.005
# The relative trigger only admits windows >= its SNR above the floor, so a
# solver floor 3 dB above the noise floor never rejects an admitted faint event
# while still rejecting dead or muted channels.
DEFAULT_LOCALIZATION_SOLVER_FLOOR_RELATIVE_DB = 3.0
DEFAULT_LOCALIZATION_SENSOR_REGISTRY_STALE_SECONDS = 120.0
# Geometry-derived event span (core/localization_event_timing.py). The coverage
# wait holds for the largest cross-node lag plus this delivery skew between
# nodes; with no cross-node lag it is the old fixed 1 s wait.
DEFAULT_LOCALIZATION_COVERAGE_DELIVERY_MARGIN_SECONDS = 1.0
# The far copy of a sound can also shift by the clocks' error: the span grows
# by this many sigma of the worst cross-node pair's clock uncertainty.
DEFAULT_LOCALIZATION_EVENT_SPAN_CLOCK_MARGIN_SIGMA = 3.0
# Memory/latency safety bound on the derived cross-node lag: ~3.4 km of
# baseline, a 20 s span. The sensor buffer is raised to hold that span.
DEFAULT_LOCALIZATION_EVENT_SPAN_MAX_CROSS_NODE_LAG_SECONDS = 10.0
# Parked event solves per sidecar cluster buffer: on a km network a new
# trigger can open every cooldown (0.8 s) while earlier ones still wait up to
# the safety-bounded lag for the far node; 8 covers a ~5 s wait. Each holds a
# node-local template, so the bound is memory-cheap.
DEFAULT_LOCALIZATION_COVERAGE_MAX_PENDING_PER_BUFFER = 8

# Per-class clock uncertainty. A disciplined GPS/PPS clock is ~1 us; holdover
# drifts away from that (the reported holdover error wins when larger); NTP is
# ms-class; an undisciplined clock gets a wide (50 ms) uncertainty: weak clocks
# widen the error rather than being excluded (only the measured residual gates).
_CLOCK_CLASS_UNCERTAINTY_SECONDS_BY_TIME_QUALITY: dict[TimeQuality, float] = {
    TimeQuality.GPS_LOCKED: 1.0e-6,
    TimeQuality.GPS_HOLDOVER: 1.0e-4,
    TimeQuality.NTP_DISCIPLINED: 2.0e-3,
    TimeQuality.FREE_RUNNING: 5.0e-2,
}


def default_localization_clock_class_uncertainty_seconds() -> dict[str, float]:
    return {quality.value: seconds for quality, seconds in _CLOCK_CLASS_UNCERTAINTY_SECONDS_BY_TIME_QUALITY.items()}


# Range envelope (owner: "as long range as possible", e.g. a gunshot 2 km from
# a small site). Far-field search and the radial range refinement stop here; a
# solve still unresolved there is range_asymptotic at the envelope with a radial
# std of at least that radius. The sanity gate sits just past it, and the
# covariance ceiling lets an unobservable range carry its honest spread.
DEFAULT_LOCALIZATION_FAR_FIELD_MAX_RANGE_M = 5_000.0
DEFAULT_LOCALIZATION_MAX_RANGE_M = 6_000.0
DEFAULT_LOCALIZATION_MAX_POSITION_STD_M = 5_000.0

# --- Python-only defaults ------------------------------------------------------
DEFAULT_SIDECAR_GEOMETRY_PUSH_ESTIMATE_MOVE_THRESHOLD_M = 0.5
DEFAULT_SIDECAR_GEOMETRY_RECONCILE_INTERVAL_SECONDS = 30.0
DEFAULT_LOCALIZED_HANDOFF_DUPLICATE_MERGE_MAX_SEPARATION_M = 15.0
DEFAULT_POSITION_OBSERVATION_QUEUE_MAX_ITEMS = 1024
DEFAULT_POINT_NETWORK_CLIP_CLASSIFICATION_ENABLED = True
# The sidecar renders omni audio (fallback "low_localization_confidence") below
# this solve confidence; Settings.min_localization_confidence, forwarded to Rust.
DEFAULT_MIN_LOCALIZATION_CONFIDENCE = 0.20
# An omni-audio render's srp_phat solve joins the spatial/tracker path only at or
# above this. Defaults to the sidecar's own render threshold: promoting every
# sub-threshold steering direction put noise-only solves onto tracks (E5/E7).
DEFAULT_OMNI_AUDIO_BEARING_MIN_LOCALIZATION_CONFIDENCE = DEFAULT_MIN_LOCALIZATION_CONFIDENCE

# An unclassified fix may start a track that stays hidden until classified, or
# must wait for a classification before any track starts.
POSITION_OBSERVATION_POLICY_START_HIDDEN_TENTATIVE = "start_hidden_tentative"
POSITION_OBSERVATION_POLICY_REQUIRE_CLASSIFICATION = "require_classification"
POSITION_OBSERVATION_UNCLASSIFIED_TRACK_POLICIES = frozenset(
    {POSITION_OBSERVATION_POLICY_START_HIDDEN_TENTATIVE, POSITION_OBSERVATION_POLICY_REQUIRE_CLASSIFICATION}
)
DEFAULT_POSITION_OBSERVATION_UNCLASSIFIED_TRACK_POLICY = POSITION_OBSERVATION_POLICY_START_HIDDEN_TENTATIVE

# --- Key registries ------------------------------------------------------------
RUST_FORWARDED_LOCALIZATION_SETTING_KEYS: tuple[str, ...] = (
    "localization_max_solve_sensors",
    "localization_min_pair_baseline_m",
    "localization_cross_node_max_timeline_residual_seconds",
    "localization_timeline_residual_window_frames",
    "localization_timeline_residual_percentile",
    "localization_timeline_residual_over_limit_clear_ratio",
    "localization_clock_class_uncertainty_seconds",
    "localization_clock_unknown_uncertainty_seconds",
    "localization_timestamp_step_threshold_seconds",
    "localization_timestamp_step_recovery_holdoff_seconds",
    "localization_clock_pair_weighting_enabled",
    "localization_timeline_step_reanchor_enabled",
    "localization_timestamp_step_confirm_frames",
    "localization_late_frame_reanchor_stale_seconds",
    "localization_timeline_drift_slew_fraction",
    "localization_timeline_rate_fit_enabled",
    "localization_trigger_noise_floor_relative_enabled",
    "localization_trigger_noise_floor_relative_db",
    "localization_trigger_short_block_excess_enabled",
    "localization_trigger_short_block_seconds",
    "localization_trigger_median_channel_level_enabled",
    "localization_trigger_cross_channel_similarity_enabled",
    "localization_solver_floor_relative_db",
    "localization_sensor_registry_stale_seconds",
    "localization_coverage_delivery_margin_seconds",
    "localization_event_span_clock_margin_sigma",
    "localization_event_span_max_cross_node_lag_seconds",
    "localization_coverage_max_pending_per_buffer",
    "localization_cross_node_clock_margin_sigma",
    "localization_cross_node_clock_margin_max_seconds",
    "localization_cone_radial_std_floor_m",
    "localization_phase_slope_max_tau_seconds",
    "localization_search_height_above_sensors_m",
)
PYTHON_ONLY_LOCALIZATION_OVERHAUL_SETTING_KEYS: tuple[str, ...] = (
    "sidecar_geometry_push_estimate_move_threshold_m",
    "sidecar_geometry_reconcile_interval_seconds",
    "localized_handoff_duplicate_merge_max_separation_m",
    "tracking_mode_by_category",
    *ASSOCIATION_FIX_PAIR_GATE_SETTING_KEYS,
    "position_observation_queue_max_items",
    "position_observation_unclassified_track_policy",
    *POSITION_OBSERVATION_P5_SETTING_KEYS,
    "point_network_clip_classification_enabled",
    "localization_tdoa_outlier_scale_seconds",
    "localization_sound_speed_uncertainty_fraction",
    "localization_assumed_sound_speed_uncertainty_fraction",
    "omni_audio_bearing_min_localization_confidence",
)
LOCALIZATION_OVERHAUL_SETTING_KEYS: tuple[str, ...] = (
    RUST_FORWARDED_LOCALIZATION_SETTING_KEYS + PYTHON_ONLY_LOCALIZATION_OVERHAUL_SETTING_KEYS
)


def localization_overhaul_flat_config_entries(settings) -> dict[str, object]:
    """Entries for the flat ``GET /api/v1/config`` surface (dicts copied)."""
    entries: dict[str, object] = {}
    for setting_key in LOCALIZATION_OVERHAUL_SETTING_KEYS:
        value = getattr(settings, setting_key)
        entries[setting_key] = dict(value) if isinstance(value, dict) else value
    return entries


def sidecar_environment_variable_name(setting_key: str) -> str:
    return f"MINIMAPPR_{setting_key.upper()}"


def sidecar_environment_value(value: object) -> str:
    """Render one setting for the sidecar env: bools lowercase, dicts JSON."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, dict):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    return str(value)


def _is_positive_finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0.0


def localization_overhaul_setting_errors(settings) -> list[str]:
    errors: list[str] = []
    if settings.localization_max_solve_sensors < 2:
        errors.append("localization_max_solve_sensors must be >= 2 (one pair)")
    for key in (
        "localization_min_pair_baseline_m",
        "localization_cross_node_max_timeline_residual_seconds",
        "localization_clock_unknown_uncertainty_seconds",
        "localization_timestamp_step_threshold_seconds",
        "localization_late_frame_reanchor_stale_seconds",
        "localization_sensor_registry_stale_seconds",
        "sidecar_geometry_push_estimate_move_threshold_m",
        "sidecar_geometry_reconcile_interval_seconds",
        "localized_handoff_duplicate_merge_max_separation_m",
        "localization_event_span_max_cross_node_lag_seconds",
    ):
        if not _is_positive_finite(getattr(settings, key)):
            errors.append(f"{key} must be a finite value > 0")
    if not (
        math.isfinite(settings.localization_timestamp_step_recovery_holdoff_seconds)
        and settings.localization_timestamp_step_recovery_holdoff_seconds >= 0.0
    ):
        errors.append("localization_timestamp_step_recovery_holdoff_seconds must be a finite value >= 0")
    if not _is_positive_finite(settings.localization_trigger_noise_floor_relative_db):
        errors.append("localization_trigger_noise_floor_relative_db must be a finite value > 0")
    if not math.isfinite(settings.localization_solver_floor_relative_db):
        errors.append("localization_solver_floor_relative_db must be finite")
    if settings.localization_timestamp_step_confirm_frames < 1:
        errors.append("localization_timestamp_step_confirm_frames must be >= 1")
    omni_audio_bearing_floor = settings.omni_audio_bearing_min_localization_confidence
    if not (math.isfinite(omni_audio_bearing_floor) and 0.0 <= omni_audio_bearing_floor <= 1.0):
        errors.append("omni_audio_bearing_min_localization_confidence must be in [0, 1]")
    slew_fraction = settings.localization_timeline_drift_slew_fraction
    if not (math.isfinite(slew_fraction) and 0.0 <= slew_fraction <= 1.0):
        errors.append("localization_timeline_drift_slew_fraction must be in [0, 1] (0 disables the slew)")
    for key in (
        "localization_coverage_delivery_margin_seconds",
        "localization_event_span_clock_margin_sigma",
        "localization_cross_node_clock_margin_sigma",
        "localization_cross_node_clock_margin_max_seconds",
        "localization_cone_radial_std_floor_m",
        "localization_tdoa_outlier_scale_seconds",
        "localization_sound_speed_uncertainty_fraction",
        "localization_assumed_sound_speed_uncertainty_fraction",
        "localization_phase_slope_max_tau_seconds",
        "localization_search_height_above_sensors_m",
    ):
        value = getattr(settings, key)
        if not (math.isfinite(value) and value >= 0.0):
            errors.append(f"{key} must be a finite value >= 0")
    if settings.localization_coverage_max_pending_per_buffer < 1:
        errors.append("localization_coverage_max_pending_per_buffer must be >= 1")
    if settings.localization_timeline_residual_window_frames < 1:
        errors.append("localization_timeline_residual_window_frames must be >= 1")
    percentile = settings.localization_timeline_residual_percentile
    if not (math.isfinite(percentile) and 0.0 <= percentile <= 100.0):
        errors.append("localization_timeline_residual_percentile must be in [0, 100]")
    clear_ratio = settings.localization_timeline_residual_over_limit_clear_ratio
    if not (math.isfinite(clear_ratio) and 0.0 < clear_ratio <= 1.0):
        errors.append("localization_timeline_residual_over_limit_clear_ratio must be in (0, 1]")
    if settings.position_observation_queue_max_items < 1:
        errors.append("position_observation_queue_max_items must be >= 1")
    errors.extend(_clock_class_uncertainty_errors(settings.localization_clock_class_uncertainty_seconds))
    errors.extend(tracking_mode_by_category_errors(settings.tracking_mode_by_category))
    errors.extend(association_fix_pair_gate_setting_errors(settings))
    if settings.position_observation_unclassified_track_policy not in POSITION_OBSERVATION_UNCLASSIFIED_TRACK_POLICIES:
        errors.append(
            "position_observation_unclassified_track_policy must be one of "
            f"{sorted(POSITION_OBSERVATION_UNCLASSIFIED_TRACK_POLICIES)}"
        )
    errors.extend(position_observation_setting_errors(settings))
    return errors


def _clock_class_uncertainty_errors(uncertainty_by_class: object) -> list[str]:
    if not isinstance(uncertainty_by_class, dict):
        return ["localization_clock_class_uncertainty_seconds must be a mapping of time_quality -> seconds"]
    known_classes = {quality.value for quality in TimeQuality}
    errors: list[str] = []
    for clock_class, seconds in uncertainty_by_class.items():
        if clock_class not in known_classes:
            errors.append(
                f"localization_clock_class_uncertainty_seconds has unknown time_quality {clock_class!r}; "
                f"expected one of {sorted(known_classes)}"
            )
        if not _is_positive_finite(seconds):
            errors.append(f"localization_clock_class_uncertainty_seconds[{clock_class!r}] must be a finite value > 0")
    return errors
