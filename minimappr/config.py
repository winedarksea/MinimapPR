"""Runtime configuration for MinimapPR."""

from __future__ import annotations

import json
import logging
import math
import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from minimappr.settings_store import (
    allowlisted_overrides,
    config_overrides_path,
    load_overrides,
)
from minimappr.core.retention_limits import long_tier_retention_seconds, shorten_too_long_retention
# --- Field Mode W3-entity ---
from minimappr.core.entity_reporting_config import (
    EntityReportingConfig,
    entity_reporting_config_from_settings,
    entity_reporting_setting_errors,
)
# --- end Field Mode W3-entity ---
from minimappr.core import continuous_classifier_clip_settings as continuous_classifier_clip_defaults
from minimappr.core import detector_family_settings as detector_family_defaults
from minimappr.core import coyote_candidate_config as coyote_defaults
from minimappr.core import evidence_clip_config as evidence_clip_defaults
from minimappr.core import detection_progress_settings as detection_progress_defaults
from minimappr.core import faint_continuous_detection_settings as faint_continuous_defaults
from minimappr.core import far_field_model_selection as far_field_model_selection_defaults
from minimappr.core import fast_target_tracking_settings as fast_target_tracking_defaults
from minimappr.core import front_end_fidelity_settings as front_end_fidelity_defaults
from minimappr.core import non_event_audio as non_event_audio_defaults
from minimappr.core import pair_search_window as pair_search_window_defaults
from minimappr.core import sensor_participation_settings as sensor_participation_defaults
from minimappr.core import height_constrained_localization_settings as height_constrained_defaults
from minimappr.core.aerial_track_category import hass_detection_classes_with_aerial
from minimappr.core.planar_half_space import DEFAULT_PLANAR_HALF_SPACE, PLANAR_HALF_SPACE_VALUES
from minimappr.core import localization_overhaul_config as overhaul_defaults
from minimappr.core.far_field_bearing_cone import CONE_RADIAL_STD_FLOOR_M
from minimappr.core.tdoa_outlier_refit import (
    DEFAULT_ASSUMED_SOUND_SPEED_UNCERTAINTY_FRACTION,
    DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION,
    DEFAULT_TDOA_OUTLIER_SCALE_SECONDS,
)
from minimappr.core.localization_band_policy import (
    DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS,
    INTRA_ARRAY_PHAT_BETA_DEFAULT,
    INTRA_ARRAY_WINDOW_TAPER_FRACTION_DEFAULT,
)
from minimappr.core.localization_overhaul_config import localization_overhaul_setting_errors
from minimappr.core import object_recording_config as object_recording_defaults
from minimappr.core.object_recording_config import ObjectRecordingConfig, object_recording_config_from_settings
from minimappr.core import source_trajectory_config as source_trajectory_defaults
from minimappr.core.source_trajectory_config import SourceTrajectoryConfig, source_trajectory_config_from_settings
from minimappr.core import speech_config as speech_defaults
from minimappr.core.speech_config import SpeechConfig, speech_config_from_settings
from minimappr.core.recording_objects_settings_registry import (
    normalize_recording_objects_setting_types,
    recording_objects_setting_errors,
    recording_objects_settings_from_env,
)
from minimappr.core.report_window_sibling_cluster_policy import DEFAULT_MAX_REPORTED_SIBLINGS_PER_ANALYSIS_WINDOW
from minimappr.core.track_association_gate_floor import (
    DEFAULT_ASSOCIATION_FIX_PAIR_GATE_ENABLED,
    default_association_fix_pair_gate_by_category,
)
from minimappr.core.position_observation_config import (
    DEFAULT_POSITION_OBSERVATION_EVENT_SOLVE_HOLD_ENABLED,
    DEFAULT_POSITION_OBSERVATION_HELD_FIX_MAX_WAIT_SECONDS,
    DEFAULT_POSITION_OBSERVATION_SOLVE_ID_MEMORY_MAX_ENTRIES,
    DEFAULT_POSITION_OBSERVATION_SOLVE_LEDGER_MAX_ENTRIES,
)
from minimappr.storage import storage_limits as storage_limit_defaults
from minimappr.storage.review_queue_limits import DEFAULT_REVIEW_QUEUE_CLOCK_TOLERANCE_SECONDS
from minimappr.storage.storage_limits import StorageLimits
from minimappr.utils.platform_compatibility import executable_file_name
from minimappr.yamnet_input_gain_defaults import YAMNET_DEFAULT_MAX_INPUT_GAIN, YAMNET_DEFAULT_TARGET_RMS

if TYPE_CHECKING:
    from minimappr.core.effectors.registry import EffectorManagerConfig
    from minimappr.core.hass.bridge import HassBridgeConfig


_config_logger = logging.getLogger(__name__)

DEFAULT_INGEST_SIDECAR_BINARY_PATH = f"dist/{executable_file_name('minimappr-ingest-sidecar')}"
DEFAULT_RULES_CONFIG_PATH = Path("data/rules.json")
DEFAULT_BIRDNET_HYBRID_RULES_CONFIG_PATH = Path("data/rules_birdnet_hybrid_production.json")

def _env_bool(key: str, default: bool) -> bool:
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(key: str, default: float) -> float:
    raw = os.getenv(key)
    return float(raw) if raw is not None else default


def _env_float_alias(keys: tuple[str, ...], default: float) -> float:
    for key in keys:
        raw = os.getenv(key)
        if raw is not None:
            return float(raw)
    return default


def _env_int(key: str, default: int) -> int:
    raw = os.getenv(key)
    return int(raw) if raw is not None else default


def _env_str(key: str, default: str) -> str:
    raw = os.getenv(key)
    return raw if raw is not None else default


def _env_list(key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(key)
    if raw is None:
        return default
    text = raw.strip()
    if not text:
        return default

    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            values = [str(item).strip() for item in parsed if str(item).strip()]
            return tuple(values) if values else default

    values = [item.strip() for item in text.split(",") if item.strip()]
    return tuple(values) if values else default


def _env_json_dict(key: str, default: dict) -> dict:
    """Parse a JSON-object env var; an unset var keeps ``default``."""
    raw = os.getenv(key)
    if raw is None:
        return dict(default)
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"{key} must be a JSON object; got {raw!r}")
    return parsed


def _env_vec3_optional(
    key: str, default: tuple[float, float, float] | None
) -> tuple[float, float, float] | None:
    """Parse a ``"x,y,z"`` env var into a Vec3, or ``None`` to disable.

    An empty value (e.g. ``MINIMAPPR_...=``) explicitly disables the setting;
    an unset var keeps ``default``.
    """
    raw = os.getenv(key)
    if raw is None:
        return default
    text = raw.strip()
    if not text:
        return None
    parts = [item.strip() for item in text.split(",") if item.strip()]
    if len(parts) != 3:
        raise ValueError(f"{key} must be 'x,y,z'; got {raw!r}")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


_RUNTIME_PROFILE_MIGRATIONS: dict[str, tuple[str, ...]] = {
    "birdnet_hybrid_production": (
        "MINIMAPPR_BIRDNET_ENABLED=true",
        "MINIMAPPR_LOCALIZATION_ALGORITHM=gcc_phat",
        "MINIMAPPR_LOCALIZATION_STRATEGY=fixed",
        "MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE=omni",
        "MINIMAPPR_BIRDNET_CHUNKED_DISPATCH_ENABLED=true",
        "MINIMAPPR_BIRDNET_CHUNK_OVERLAP_SECONDS=2.0",
        "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS=30.0",
        "MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS=32.0",
        "MINIMAPPR_LOCALIZATION_BAND_MIN_HZ=300.0",
        "MINIMAPPR_LOCALIZATION_BAND_MAX_HZ=3500.0",
        "MINIMAPPR_REPORTING_WINDOW_SECONDS=30.0",
        f"MINIMAPPR_RULES_CONFIG_PATH={DEFAULT_BIRDNET_HYBRID_RULES_CONFIG_PATH}",
    ),
    "birdnet_omni_testing": (
        "MINIMAPPR_BIRDNET_ENABLED=true",
        "MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE=omni",
        "MINIMAPPR_SKIP_LOCALIZATION_FOR_CLASSIFICATION=true",
        "MINIMAPPR_BIRDNET_CHUNKED_DISPATCH_ENABLED=true",
        "MINIMAPPR_BIRDNET_CHUNK_OVERLAP_SECONDS=2.0",
        "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS=30.0",
        "MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS=32.0",
    ),
}


def _reject_removed_classifier_env() -> None:
    """Fail fast if the removed single-backend classifier env vars are set.

    ``MINIMAPPR_CLASSIFIER`` / ``MINIMAPPR_MODEL_CHAIN_CONFIG_PATH`` are gone:
    classification is now always-on per-context routing configured via
    ``data/classifier_routing.json``. Silently ignoring the old vars would
    change which models run on live audio.
    """
    if os.getenv("MINIMAPPR_CLASSIFIER") is not None:
        raise ValueError(
            "MINIMAPPR_CLASSIFIER is removed. Classifiers are now routed per context "
            "via the routing config (data/classifier_routing.json, override with "
            "MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH). Kill switches: "
            "MINIMAPPR_BIRDNET_ENABLED, MINIMAPPR_DRONE_HEAD_ENABLED, "
            "MINIMAPPR_STT_ENABLED, MINIMAPPR_OMNI_SCAN_ENABLED. Unset MINIMAPPR_CLASSIFIER."
        )
    if os.getenv("MINIMAPPR_MODEL_CHAIN_CONFIG_PATH") is not None:
        raise ValueError(
            "MINIMAPPR_MODEL_CHAIN_CONFIG_PATH is removed. Chain stages now live in the "
            "'chains' section of the classifier routing config "
            "(data/classifier_routing.json). Unset MINIMAPPR_MODEL_CHAIN_CONFIG_PATH."
        )


def _reject_runtime_profile_env() -> None:
    """Fail fast if the removed ``MINIMAPPR_RUNTIME_PROFILE`` mode is still set.

    Silently ignoring it would change deployed behavior (the profile used to
    force a set of classifier/localization settings). Raise with the exact
    equivalent env vars so operators can migrate deterministically.
    """
    raw = os.getenv("MINIMAPPR_RUNTIME_PROFILE")
    if raw is None:
        return
    value = raw.strip().lower()
    if value in ("", "default"):
        return
    equivalents = _RUNTIME_PROFILE_MIGRATIONS.get(value)
    if equivalents is None:
        raise ValueError(
            f"MINIMAPPR_RUNTIME_PROFILE is removed (got {raw!r}). Unset it; the "
            "'mode' system no longer exists — configure settings directly."
        )
    listing = "\n  ".join(equivalents)
    raise ValueError(
        f"MINIMAPPR_RUNTIME_PROFILE is removed (got {raw!r}). The 'mode' system "
        "no longer exists. Unset MINIMAPPR_RUNTIME_PROFILE and set the equivalent "
        f"env vars instead:\n  {listing}"
    )


def _resolve_classification_audio_source_env() -> str:
    """Resolve the classification audio source, honoring the deprecated bool.

    Prefers the new ``MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE``; when that is unset
    but the legacy ``MINIMAPPR_BEAMFORMED_CLASSIFICATION_ENABLED`` bool is set,
    map it onto the enum (True -> beamformed, False -> omni) with a deprecation log.
    """
    new_value = os.getenv("MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE")
    if new_value is not None and new_value.strip():
        return new_value.strip().lower()
    legacy = os.getenv("MINIMAPPR_BEAMFORMED_CLASSIFICATION_ENABLED")
    if legacy is not None:
        enabled = legacy.strip().lower() in {"1", "true", "yes", "on"}
        mapped = "beamformed" if enabled else "omni"
        _config_logger.warning(
            "MINIMAPPR_BEAMFORMED_CLASSIFICATION_ENABLED is deprecated; use "
            "MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE. Mapping %r -> %s.",
            legacy,
            mapped,
        )
        return mapped
    return "beamformed"


@dataclass(slots=True)
class LocalizationConfig:
    trigger_rms: float
    trigger_cooldown_seconds: float
    localization_window_seconds: float
    max_sensor_buffer_seconds: float
    default_temperature_c: float
    default_humidity: float
    audio_highpass_hz: float
    audio_lowpass_hz: float
    preprocess_enabled: bool
    ingest_gain_multiplier: float
    min_sensors_for_3d: int
    min_sensors_for_2d: int
    localization_max_tau_seconds: float
    localization_algorithm: str
    localization_strategy: str
    localization_srp_grid_resolution_m: float
    localization_search_padding_m: float
    localization_music_azimuth_step_deg: float
    localization_music_elevation_step_deg: float
    localization_subspace_freq_min_hz: float
    localization_subspace_freq_max_hz: float
    localization_refine_confidence_threshold: float
    localization_planar_half_space: str
    beamformer_type: str
    beamformed_classification_min_sensor_count: int
    beamformed_classification_confidence_margin: float
    mvdr_diagonal_loading: float
    classifier_diagonal_loading_scale: float
    pre_classification_highpass_hz: float
    pre_classification_lowpass_hz: float
    gcc_phat_interp_factor: int
    localization_node_bearing_strength: float = 1.0
    localization_amplitude_ratio_strength: float = 0.15
    # obs_factor floor for bearing-observed Cartesian solves (see
    # cartesian_tdoa.BEARING_OBSERVED_OBS_FACTOR_FLOOR). 0.0 = legacy crushing.
    localization_obs_factor_bearing_floor: float = 1.0
    # Compact-array collapse guard (core/far_field_model_selection.py); see Settings.
    localization_curvature_evidence_timing_floor_seconds: float = (
        far_field_model_selection_defaults.DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS
    )
    localization_compact_array_minimum_near_field_range_apertures: float = (
        far_field_model_selection_defaults.DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES
    )
    localization_network_curvature_guard_enabled: bool = False
    # Bearing-cone radial std floor and phase-slope |tau| bound; see Settings.
    localization_cone_radial_std_floor_m: float = CONE_RADIAL_STD_FLOOR_M
    localization_tdoa_outlier_scale_seconds: float = DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
    localization_sound_speed_uncertainty_fraction: float = DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION
    localization_assumed_sound_speed_uncertainty_fraction: float = DEFAULT_ASSUMED_SOUND_SPEED_UNCERTAINTY_FRACTION
    localization_phase_slope_max_tau_seconds: float = DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS
    # Cross-node TDOA (Phase 5). These previously lived only on Settings, and
    # production builds the localizer from a LocalizationConfig
    # (runtime_bootstrap → build_localizer_from_settings), whose getattr
    # fallbacks silently returned None — the tau lift never reached the live
    # engine, so a 7.9 m baseline was clipped by the 0.02 s (~6.9 m) cap.
    localization_cross_node_tdoa_enabled: bool = True
    # Cross-node lag search past baseline / c (core/pair_search_window.py):
    # sigma x the pair's combined clock 1-sigma, capped.
    localization_cross_node_clock_margin_sigma: float = pair_search_window_defaults.DEFAULT_CROSS_NODE_CLOCK_MARGIN_SIGMA
    localization_cross_node_clock_margin_max_seconds: float = (
        pair_search_window_defaults.DEFAULT_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS
    )
    # Cross-node sensor admission (default off = today's behavior). Selection
    # historically pinned to the top-3 RMS sensors — always one node's mics —
    # so a cross-node pair could never exist. When enabled and the
    # energy-selected set is single-node, other nodes' sensors are admitted if
    # they clear a floor RELATIVE to the loudest selected sensor, letting 3+4
    # sensors reach full-3D geometry. Clock class never blocks admission; weak
    # clocks are down-weighted in the solve (core/pair_timing_uncertainty.py).
    localization_cross_node_admission_enabled: bool = False
    localization_cross_node_relative_energy_floor: float = 0.25
    localization_cross_node_max_extra_sensors: int = 4
    # Seeds the radial range search (and is the unobservable-range placeholder).
    localization_far_field_default_range_m: float = 50.0
    # Range envelope (core/localization_overhaul_config.py): far-field search and the
    # radial range refinement stop here; unresolved there = range_asymptotic.
    localization_far_field_max_range_m: float = overhaul_defaults.DEFAULT_LOCALIZATION_FAR_FIELD_MAX_RANGE_M
    # Hard sanity gate (m): localizations whose solved position lies farther than this
    # from the contributing-sensor centroid are dropped before becoming detections/
    # tracks. Guards against unphysical solver blowups (ill-conditioned geometry).
    localization_max_range_m: float = overhaul_defaults.DEFAULT_LOCALIZATION_MAX_RANGE_M
    # Absolute ceiling (m) on per-axis position standard deviation. Under the
    # range-proportional caps (Phase 1b) the effective ceiling scales with range up to
    # this hard cap; an unobservable range uses the envelope as its range term.
    localization_max_position_std_m: float = overhaul_defaults.DEFAULT_LOCALIZATION_MAX_POSITION_STD_M
    # Quality gate: a solve below this confidence is not reportable as a *localized*
    # detection and is demoted to omni evidence at its node. Set to 0 to disable.
    #
    # This is a backstop, not the primary defence. Range-mode handling already
    # degrades gracefully on its own: spatial_display_mode_for_detection() renders
    # range_asymptotic / range_boundary as "bearing_only" (a ray, not a point) and
    # those solves do not create tracks. The gap it cannot cover is a solve that
    # arrives with NO range-mode and NO range-observability metadata — e.g. from an
    # un-rebuilt sidecar — which falls through to "localized" no matter how poor the
    # geometry actually was. That is precisely what production was doing, publishing
    # point fixes at confidence ~0.004.
    #
    # SHIPS DISABLED (0.0). Enable only with measured thresholds for your site.
    #
    # Measurement showed confidence cannot separate good geometry from bad, because
    # it is not a measure of positional accuracy — unobservable range drives it down
    # even when the position is exactly right:
    #
    #   0.00918  three-node solve through the full pipeline that recovers its
    #            source to 0.000 m  (tests/test_integration_harness.py)
    #   0.00897  a field detection published as a bogus localized point fix
    #
    # Those are the same number. Any threshold that rejects the second also rejects
    # the first, which is why this is off rather than set to a plausible-looking
    # value. The degenerate geometry it was meant to catch is already handled
    # upstream: spatial_display_mode_for_detection() renders range_asymptotic /
    # range_boundary solves as "bearing_only" rays rather than points, and those do
    # not create tracks.
    #
    # Kept because it is the only backstop for a solve arriving with NO range-mode
    # metadata at all (an un-rebuilt sidecar). Set it from observed values if that
    # applies to your deployment; the localization_rejected_low_quality metric and
    # the "low_localization_confidence" drop reason report what it catches.
    # Scale (main-lobe-excluded GCC-PHAT pair quality, 2026-12 scene sweep):
    # 3D solves ~0.72-0.83 at 0-20 dB, ~0.26 median at -10 dB, ~0.08 noise-only.
    localization_min_reportable_confidence: float = 0.0
    # Optional absolute GDOP ceiling; 0 (default) disables it.
    #
    # Off by default because no single value suits both array geometries. Measured:
    #
    #     ~351    three-node site solve, 4 m baselines (accurate to 0.000 m)
    #   4.5e7     single compact array, field detection published as a point fix
    #   ~1.7e9    single compact array, HEALTHY 4-mic solve
    #     inf     legitimate bearing-projected solve (range simply unobservable)
    #
    # GDOP separates multi-node geometry from single-array geometry cleanly, but
    # NOT good from bad within a compact array — the healthy solve there scores
    # worse than the bad one, because a ~5 cm aperture is near-singular in range
    # regardless of signal quality. On a multi-node site a ceiling of ~1e4-1e6 is a
    # reasonable way to reject solves that silently fell back to a single array;
    # on a single-node site leave this disabled. When a ceiling IS configured, a
    # non-finite GDOP counts as exceeding it.
    localization_max_reportable_gdop: float = 0.0
    classification_window_seconds: float = 30.0
    localization_band_min_hz: float = 0.0
    localization_skip_window_highpass_when_ingest_highpassed: bool = False
    localization_band_max_hz: float = 0.0
    localization_cross_node_band_max_hz: float = 11_000.0
    localization_cross_node_window_taper_fraction: float = 0.2
    localization_intra_array_window_taper_fraction: float = INTRA_ARRAY_WINDOW_TAPER_FRACTION_DEFAULT
    localization_intra_array_phat_beta: float = INTRA_ARRAY_PHAT_BETA_DEFAULT
    localization_cross_node_phat_beta: float = 0.7
    skip_localization_for_classification: bool = False
    # Classification audio source: "beamformed" | "omni" | "nearest_node_omni".
    # Mirrors Settings.classification_audio_source so the fusion node can read it
    # from the localization snapshot.
    classification_audio_source: str = "beamformed"
    # Min localization confidence for nearest-node omni selection (else omni fallback).
    min_localization_confidence: float = overhaul_defaults.DEFAULT_MIN_LOCALIZATION_CONFIDENCE
    # Default ON: a defined cluster is the unit of cross-node localization on both
    # the Python and Rust paths. When a node is not a member of any cluster,
    # `cluster_for_node` returns None and the pipeline keeps its global-sensor
    # pool, so this is behavior-preserving for single-cluster / no-cluster sites.
    cluster_aware_localization: bool = True
    wavelength_gating_enabled: bool = True
    wavelength_penalty_floor: float = 0.25
    # Bound on how long _localize_candidate will wait for the per-node sensor
    # buffers to advance past event_time_ns + window/2 before dropping the
    # candidate as `buffer_lag_timeout`. Was effectively 40 ms under the
    # legacy fixed-grace-sleep retry; 300 ms restores headroom for typical
    # per-sensor ingest jitter (see plan: valiant-launching-whale).
    localization_buffer_wait_max_seconds: float = 0.30
    # --- coverage race fix ---
    # After min_sensors_for_2d sensors cover the window, keep waiting for every
    # other node that is still streaming (see core/sensor_span_coverage_wait.py).
    localization_coverage_wait_all_streaming_nodes_enabled: bool = True
    # A sensor whose buffer has not advanced for this long is released.
    localization_coverage_stall_budget_seconds: float = 0.5
    # Hard cap on the whole coverage wait (dead/lagging nodes cannot stall past it).
    # 0 = derive it from the site's node geometry (largest cross-node lag plus
    # localization_coverage_delivery_margin_seconds, core/localization_event_timing.py);
    # > 0 = explicit override, which also bounds the cross-node event span.
    localization_coverage_total_cap_seconds: float = 0.0
    # --- end coverage race fix ---
    # Zero-filled (lost-packet) spans in a localization window: a TDOA pair is
    # weighted by the fraction of the window both its sensors really cover and
    # dropped below this fraction; gaps are first dilated forward by the second
    # key (high-pass ring). Measured defaults: core/localization_pair_coverage.py.
    localization_pair_min_covered_fraction: float = 0.85
    localization_pair_coverage_gap_dilation_seconds: float = 0.0
    # Range-proportional covariance caps (Phase 1b). The effective per-axis std
    # ceiling scales with distance from the contributing sensors:
    #   min(max(std_range_factor * range_m, position_std_floor_m), max_position_std_m)
    # std_range_factor <= 0 disables the range term (legacy fixed clamp at ceiling).
    localization_std_range_factor: float = 1.0
    localization_position_std_floor_m: float = 30.0
    # Widen an unobservable-range fix's radial std to the far-field envelope
    # (localization_far_field_max_range_m), so its ellipse reaches a source
    # out to that range; the solver cone stops at max(4 r, prior, 200 m).
    # Default off: it moves tracker gating (core/bearing_cone_radial_envelope.py).
    localization_bearing_cone_far_field_envelope_enabled: bool = False
    # Amplitude/SNR-informed range prior (Phase 1c). Substitutes the projection
    # distance for unobservable-range modes only (never overrides range_refined).
    # Acts on sidecar audio only: Python direct ingest never applies it.
    # Ships disabled; enable after a per-node gain_offset_db field check.
    localization_amplitude_range_prior_enabled: bool = False
    localization_amplitude_reference_level_db: float = 100.0
    localization_amplitude_prior_min_range_m: float = 5.0
    localization_amplitude_prior_max_range_m: float = 1000.0
    localization_amplitude_prior_std_factor: float = 2.0

    @property
    def localization_max_tau_s(self) -> float:
        return self.localization_max_tau_seconds

    @localization_max_tau_s.setter
    def localization_max_tau_s(self, value: float) -> None:
        self.localization_max_tau_seconds = value

    @property
    def beamformed_classification_enabled(self) -> bool:
        return self.classification_audio_source == "beamformed"


@dataclass(slots=True)
class TrackingConfig:
    association_distance_m: float
    track_stale_seconds: float
    tracking_filter: str
    kalman_process_noise: float
    kalman_measurement_noise: float
    kalman_initial_position_variance: float
    kalman_initial_velocity_variance: float
    linear_position_alpha: float
    linear_velocity_alpha: float
    tqi_weight_confidence: float
    tqi_weight_corroboration: float
    tqi_weight_recency: float
    tqi_weight_sensor: float
    track_drop_multiplier: float
    track_reap_multiplier: float
    # Phase 3: upper bound (m) on the physical association gate radius. Default 32.0
    # preserves the legacy 4×association_distance_m clamp; raise toward
    # ~2×localization_max_position_std_m to allow cross-node cone fusion (two nodes'
    # cones for the same distant source merging into one track).
    association_max_gate_m: float = 32.0
    # Chi-squared gate on the Mahalanobis association score (3 DoF; 9.0 ≈ ~97%).
    association_chi2_gate: float = 9.0
    # Let the physical gate radius grow past association_max_gate_m to
    # sqrt(chi2_gate) x the combined covariance's major-axis std, so a wide far
    # fix is judged by the Mahalanobis test instead of a fixed 32 m cut that
    # fragments it into new tracks. Default off (core/track_associators.py).
    association_gate_scales_with_covariance_enabled: bool = False
    # --- Per-category lifecycle (track continuity overhaul, Phase 1) ---
    # Stale window (seconds) before a track of a given label category starts
    # COASTING. ``0.0`` means "inherit ``track_stale_seconds``". Drop and reap
    # thresholds stay derived from the per-category window via the existing
    # multipliers. Detections are sparse by design (per-node trigger cooldown +
    # reporting-policy dedupe), so a single global 20 s window fragmented every
    # recurrent source into a new track id per re-detection.
    track_stale_seconds_wildlife: float = 120.0
    track_stale_seconds_vehicle: float = 60.0
    track_stale_seconds_human: float = 60.0
    track_stale_seconds_security: float = 20.0
    # Per-category Kalman process noise ``q``. ``0.0`` means "inherit
    # ``kalman_process_noise``".
    kalman_process_noise_wildlife: float = 0.5
    kalman_process_noise_vehicle: float = 4.0
    kalman_process_noise_human: float = 1.0
    kalman_process_noise_security: float = 2.0
    # Coast guards: cap the dt used to grow Q, and bleed off the velocity
    # estimate over long silences so a stale velocity can't fling the predicted
    # mean out of the association gate.
    kalman_max_coast_process_seconds: float = 10.0
    kalman_coast_velocity_half_life_seconds: float = 10.0
    # --- Class-aware association (Phase 2) ---
    association_category_gate_enabled: bool = True
    association_fingerprint_weight: float = 3.0
    track_fingerprint_alpha: float = 0.3
    track_fingerprint_top_k: int = 8
    # --- Dormant reacquisition (Phase 3) ---
    dormant_reacquire_enabled: bool = True
    dormant_ttl_seconds: float = 1800.0
    dormant_reacquire_radius_m: float = 20.0
    dormant_fingerprint_min_similarity: float = 0.4
    dormant_confidence_half_life_seconds: float = 300.0
    dormant_max_records: int = 64
    # --- Field Mode W2-tracker ---
    # Which categories hold station (perched random-walk filter: birds sit, then
    # hop), keep moving (6D constant-velocity Kalman) or are not tracked. Values
    # and defaults: core/tracking_mode_config.py. The tracking_perched_* keys
    # below tune the stationary_hold mode.
    tracking_mode_by_category: dict = field(default_factory=overhaul_defaults.default_tracking_mode_by_category)
    # Per-category fix-pair association gate (core/track_association_gate_floor.py, M9).
    association_fix_pair_gate_enabled: bool = DEFAULT_ASSOCIATION_FIX_PAIR_GATE_ENABLED
    association_fix_pair_gate_by_category: dict = field(default_factory=default_association_fix_pair_gate_by_category)
    tracking_perched_position_diffusion_m2_per_second: float = 0.05
    # A fix this far from the perch restarts the filter there instead of
    # averaging two perches. Relocation gate: a same-species hop up to
    # relocation_gate_max_m after >= min_silence keeps the track identity.
    tracking_perched_relocation_snap_distance_m: float = 6.0
    tracking_perched_relocation_gate_max_m: float = 30.0
    tracking_perched_relocation_min_silence_seconds: float = 2.0
    tracking_perched_relocation_ghost_seconds: float = 30.0
    # Per-track species belief (capped log-odds) replaces the single-label
    # overwrite for these categories; tracks below display_min_belief are hidden.
    tracking_species_log_odds_enabled: bool = False
    tracking_species_log_odds_label_categories: str = "wildlife"
    tracking_species_log_odds_prior_probability: float = 0.1
    tracking_species_log_odds_per_update_cap: float = 3.0
    tracking_species_log_odds_total_cap: float = 6.0
    tracking_species_log_odds_evidence_top_k: int = 3
    tracking_species_display_min_belief: float = 0.5
    tracking_species_belief_exposed_top_n: int = 5
    # Bind unpositioned (omni / bearing-only) detections to recent tracks via
    # DOA bearing, cross-node TDOA hyperbola or node-level ranking.
    tracking_partial_constraint_binding_enabled: bool = False
    tracking_partial_binding_window_seconds: float = 25.0
    tracking_partial_binding_bearing_sigma_deg: float = 10.0
    tracking_partial_binding_hyperbola_sigma_m: float = 2.0
    tracking_partial_binding_snr_level_margin_db: float = 7.0
    tracking_partial_binding_max_normalized_residual: float = 3.0
    tracking_partial_binding_species_top_k: int = 3
    tracking_partial_binding_soft_update_gain: float = 0.3
    tracking_partial_binding_ambiguity_score_ratio: float = 0.5
    # --- end Field Mode W2-tracker ---
    # --- Field Mode S-fixes tracking --- (core/track_species_association_gate.py,
    # core/track_perched_concurrency.py). Active only with their parent flags.
    # With species log-odds: a detection claiming one species (score >= the
    # claim floor) never associates to a track confident in another species.
    tracking_species_association_gate_enabled: bool = True
    tracking_species_association_confident_probability: float = 0.5
    tracking_species_association_detection_claim_probability: float = 0.15
    # With the perched filter: a fix on another perch never snaps a track that
    # sang < min_silence ago or has a same-species neighbour active this recently.
    tracking_perched_concurrent_perch_guard_enabled: bool = True
    tracking_perched_concurrent_activity_seconds: float = 30.0
    # --- end Field Mode S-fixes tracking ---
    # --- use-case plan 0B --- fast-target tracking (meanings and defaults:
    # core/fast_target_tracking_settings.py; behaviour lands in Wave 3D).
    tracking_two_point_velocity_initialization_enabled: bool = (
        fast_target_tracking_defaults.DEFAULT_TRACKING_TWO_POINT_VELOCITY_INITIALIZATION_ENABLED
    )
    tracking_aerial_category_enabled: bool = fast_target_tracking_defaults.DEFAULT_TRACKING_AERIAL_CATEGORY_ENABLED
    track_stale_seconds_aerial: float = fast_target_tracking_defaults.DEFAULT_TRACK_STALE_SECONDS_AERIAL
    kalman_process_noise_aerial: float = fast_target_tracking_defaults.DEFAULT_KALMAN_PROCESS_NOISE_AERIAL
    tracking_speed_aware_association_gate_enabled: bool = (
        fast_target_tracking_defaults.DEFAULT_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_ENABLED
    )
    tracking_speed_aware_association_gate_scale: float = (
        fast_target_tracking_defaults.DEFAULT_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_SCALE
    )
    tracking_two_point_velocity_initialization_max_birth_speed_mps: float = (
        fast_target_tracking_defaults.DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_BIRTH_SPEED_MPS
    )
    tracking_two_point_velocity_initialization_max_pairing_seconds: float = (
        fast_target_tracking_defaults.DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_PAIRING_SECONDS
    )
    # --- end use-case plan 0B ---

    def stale_seconds_for(self, label_category: str) -> float:
        """Stale window for *label_category*, falling back to the base window."""
        override = {
            "wildlife": self.track_stale_seconds_wildlife,
            "vehicle": self.track_stale_seconds_vehicle,
            "human": self.track_stale_seconds_human,
            "security": self.track_stale_seconds_security,
            **self._aerial_category_overrides(self.track_stale_seconds_aerial),
        }.get((label_category or "").strip().lower(), 0.0)
        return float(override) if override > 0.0 else float(self.track_stale_seconds)

    def process_noise_for(self, label_category: str) -> float:
        """Kalman ``q`` for *label_category*, falling back to the base value."""
        override = {
            "wildlife": self.kalman_process_noise_wildlife,
            "vehicle": self.kalman_process_noise_vehicle,
            "human": self.kalman_process_noise_human,
            "security": self.kalman_process_noise_security,
            **self._aerial_category_overrides(self.kalman_process_noise_aerial),
        }.get((label_category or "").strip().lower(), 0.0)
        return float(override) if override > 0.0 else float(self.kalman_process_noise)

    def _aerial_category_overrides(self, aerial_value: float) -> dict[str, float]:
        # Use-case plan 3D: 'aerial' resolves like any unlisted category (base value)
        # until tracking_aerial_category_enabled.
        return {"aerial": aerial_value} if self.tracking_aerial_category_enabled else {}


@dataclass(slots=True)
class ClassifierConfig:
    stage_timeout_seconds: float
    yamnet_min_confidence: float
    yamnet_input_target_rms: float
    yamnet_max_input_gain: float
    birdnet_trigger_min_confidence: float
    birdnet_geo_min_confidence: float
    heuristic_ambient_rms_threshold: float
    heuristic_impulse_crest_threshold: float
    heuristic_impulse_bandwidth_threshold_hz: float
    heuristic_bird_centroid_min_hz: float
    heuristic_bird_zcr_min: float
    heuristic_speech_centroid_min_hz: float
    heuristic_speech_centroid_max_hz: float
    heuristic_speech_zcr_min: float
    heuristic_speech_zcr_max: float
    heuristic_speech_flatness_max: float
    heuristic_machine_centroid_max_hz: float
    heuristic_machine_flatness_max: float
    heuristic_unknown_min_score: float
    heuristic_unknown_score: float


# --- Field Mode W2-tracker ---
def field_mode_tracker_setting_errors(values) -> list[str]:
    """Errors for the W2-tracker keys on *values* (Settings or a merged view)."""
    errors: list[str] = []
    for key in (
        "tracking_perched_position_diffusion_m2_per_second",
        "tracking_perched_relocation_snap_distance_m",
        "tracking_perched_relocation_gate_max_m",
        "tracking_perched_relocation_min_silence_seconds",
        "tracking_perched_relocation_ghost_seconds",
        "tracking_partial_binding_window_seconds",
        "tracking_partial_binding_soft_update_gain",
        "tracking_perched_concurrent_activity_seconds",  # Field Mode S-fixes tracking
    ):
        if float(getattr(values, key)) < 0.0:
            errors.append(f"{key}: must be >= 0")
    for key in (
        "tracking_species_log_odds_per_update_cap",
        "tracking_species_log_odds_total_cap",
        "tracking_partial_binding_bearing_sigma_deg",
        "tracking_partial_binding_hyperbola_sigma_m",
        "tracking_partial_binding_snr_level_margin_db",
        "tracking_partial_binding_max_normalized_residual",
        "tracking_partial_binding_ambiguity_score_ratio",
    ):
        if float(getattr(values, key)) <= 0.0:
            errors.append(f"{key}: must be > 0")
    for key in (
        "tracking_species_log_odds_evidence_top_k",
        "tracking_species_belief_exposed_top_n",
        "tracking_partial_binding_species_top_k",
    ):
        if int(getattr(values, key)) < 1:
            errors.append(f"{key}: must be >= 1")
    if not 0.0 < float(values.tracking_species_log_odds_prior_probability) < 1.0:
        errors.append("tracking_species_log_odds_prior_probability: must be in (0, 1)")
    for key in (
        "tracking_species_display_min_belief",
        "birdnet_localize_to_track_min_confidence",
        "tracking_species_association_confident_probability",  # Field Mode S-fixes tracking
        "tracking_species_association_detection_claim_probability",  # Field Mode S-fixes tracking
    ):
        if not 0.0 <= float(getattr(values, key)) <= 1.0:
            errors.append(f"{key}: must be in [0, 1]")
    return errors


def _validate_field_mode_tracker_settings(settings) -> None:
    errors = field_mode_tracker_setting_errors(settings)
    if errors:
        raise ValueError("; ".join(errors))
# --- end Field Mode W2-tracker ---


# ── BirdNET+ V3.0 (Field Mode W1-birdnet-v3) ─────────────────────────────
BIRDNET_MODEL_VERSIONS: tuple[str, ...] = ("2.4", "3.0")
DEFAULT_BIRDNET_V3_MODEL_PATH = Path("data/models/birdnet_v3/BirdNET+_V3.0_Global_12K_FP16_pruned.onnx")
DEFAULT_BIRDNET_V3_LABELS_PATH = Path("data/models/birdnet_v3/BirdNET+_V3.0_Global_12K_Labels.csv")


@dataclass(slots=True)
class BirdNETV3Config:
    """Everything ``BirdNETV3Classifier`` needs; built by ``Settings.birdnet_v3_config()``."""

    model_path: Path
    labels_path: Path
    species_list_path: Path | None
    min_window_seconds: float
    max_window_seconds: float
    window_overlap_seconds: float
    max_nonfinite_sample_fraction: float
    pad_noise_floor_percentile: float
    num_threads: int
# ── end BirdNET+ V3.0 ──────────────────────────────────────────────────────


# --- Field Mode W2-onset-srp ---
@dataclass(slots=True)
class OnsetSrpClusteringConfig:
    """Onset-weighted short-frame SRP + spatial clustering; built by
    ``Settings.onset_srp_clustering_config()`` (docs/field_mode_progress/onset_srp.md)."""

    enabled: bool
    analysis_pre_trigger_seconds: float
    analysis_post_trigger_seconds: float
    buffer_wait_max_seconds: float
    subband_count: int
    hop_seconds: float
    band_min_hz: float
    band_max_hz: float
    flux_threshold_mad_multiplier: float
    min_separation_seconds: float
    max_onsets_per_window: int
    frame_seconds: float
    frame_pre_roll_seconds: float
    active_band_snr_db: float
    narrowband_bandwidth_hz: float
    srp_azimuth_step_deg: float
    srp_elevation_step_deg: float
    srp_grid_min_range_m: float
    srp_grid_max_range_m: float
    srp_grid_ring_count: int
    srp_peaks_per_frame: int
    srp_peak_min_relative_height: float
    cluster_radius_m: float
    cluster_range_fraction: float
    cluster_angle_deg: float
    cluster_min_weight_fraction: float
    cluster_max_count: int
    echo_min_lag_seconds: float
    echo_max_lag_seconds: float
    echo_min_independent_fraction: float
    level_consistency_margin_db: float
    persistence_min_independent_onsets: int
    dedupe_ttl_seconds: float
    # --- Field Mode S-fixes onset ---
    frame_max_intra_node_weight_share: float
    srp_node_grid_ring_count: int
    srp_node_grid_min_range_m: float
    srp_node_grid_max_range_m: float
    srp_node_grid_azimuth_step_deg: float
    srp_node_grid_elevation_step_deg: float
    ground_prior_enabled: bool
    node_height_above_ground_m: float
    source_max_height_above_ground_m: float
    planar_layout_max_flatness_ratio: float
    height_mirror_min_score_ratio: float
    range_profile_enabled: bool
    range_profile_min_range_m: float
    range_profile_max_range_m: float
    range_profile_sample_count: int
    range_profile_cone_half_angle_deg: float
    range_profile_cone_step_deg: float
    range_profile_support_ratio: float
    range_observable_max_interval_ratio: float
    range_observable_interval_floor_aperture_fraction: float
    near_node_level_tolerance_db: float
    same_source_max_tdoa_difference_seconds: float
    # Layout aperture (m) at or below which the window is one compact array.
    compact_array_max_aperture_m: float = 0.5
    # --- end Field Mode S-fixes onset ---
# --- end Field Mode W2-onset-srp ---
# --- Field Mode W3-birdnet-cutover ---
# Quantile-matched V3 equivalents of the v2.4 defaults 0.50 / 0.15 / 0.50
# (scripts/calibrate_birdnet_v3_thresholds.py; birdnet_cutover.md).
BIRDNET_V3_DEFAULT_TRIGGER_MIN_CONFIDENCE = 0.65
BIRDNET_V3_DEFAULT_LOCALIZE_TO_TRACK_MIN_CONFIDENCE = 0.17
BIRDNET_V3_DEFAULT_SPECIES_DISPLAY_MIN_BELIEF = 0.65
# --- end Field Mode W3-birdnet-cutover ---


# --- Field Mode W3-attribution ---
@dataclass(slots=True)
class OnsetClusterAttributionConfig:
    """SNR-gradient + LOCO species attribution for onset clusters; built by
    ``Settings.onset_cluster_attribution_config()`` (docs/field_mode_progress/attribution.md)."""

    enabled: bool
    audible_snr_db: float
    dominance_margin_db: float
    spreading_tolerance_db: float
    loco_enabled: bool
    loco_max_reruns_per_window: int
    loco_min_confidence: float
    loco_label_margin: float
    loco_collapse_ratio: float
    loco_stft_frame_seconds: float
    loco_noise_floor_percentile: float
    loco_mask_active_snr_db: float
    loco_mask_release_seconds: float
    loco_mask_max_seconds: float
    loco_mask_band_padding_hz: float
    promote_band_distinct_tentative: bool
    mask_pre_roll_seconds: float


@dataclass(frozen=True, slots=True)
class RelativeTriggerConfig:
    """Noise-floor-relative ingest trigger (core/ingest_relative_trigger.py)."""

    enabled: bool
    snr_db: float
    rise_seconds: float
    fall_seconds: float
    warmup_seconds: float
    minimum_rms: float
    fluctuation_multiplier: float
    # Track the median channel's frame level instead of the strongest channel's
    # (rain-robust; see NoiseFloorRelativeTrigger.frame_level_rms).
    median_channel_level: bool = False
# --- end Field Mode W3-attribution ---


# --- Field Mode S-fixes onset ---
def _validate_onset_s_fixes_settings(settings) -> None:
    positive = (
        "onset_srp_node_grid_min_range_m", "onset_srp_node_grid_azimuth_step_deg",
        "onset_srp_node_grid_elevation_step_deg", "onset_source_max_height_above_ground_m",
        "onset_range_profile_min_range_m", "onset_range_profile_cone_step_deg",
    )
    for key in positive:
        if getattr(settings, key) <= 0.0:
            raise ValueError(f"{key} must be > 0")
    for key in ("onset_srp_node_grid_ring_count", "onset_node_height_above_ground_m", "onset_range_profile_cone_half_angle_deg"):
        if getattr(settings, key) < 0:
            raise ValueError(f"{key} must be >= 0")
    if settings.onset_srp_node_grid_max_range_m < settings.onset_srp_node_grid_min_range_m:
        raise ValueError("onset_srp_node_grid_max_range_m must be >= onset_srp_node_grid_min_range_m")
    if settings.onset_range_profile_max_range_m <= settings.onset_range_profile_min_range_m:
        raise ValueError("onset_range_profile_max_range_m must exceed onset_range_profile_min_range_m")
    if settings.onset_range_profile_sample_count < 2:
        raise ValueError("onset_range_profile_sample_count must be >= 2")
    if not 0.0 < settings.onset_range_profile_support_ratio < 1.0:
        raise ValueError("onset_range_profile_support_ratio must be in (0, 1)")
    if settings.onset_range_observable_max_interval_ratio <= 1.0:
        raise ValueError("onset_range_observable_max_interval_ratio must be > 1")
    if not 0.0 < settings.onset_frame_max_intra_node_weight_share <= 1.0:
        raise ValueError("onset_frame_max_intra_node_weight_share must be in (0, 1]")
    if settings.onset_same_source_max_tdoa_difference_seconds < 0.0:
        raise ValueError("onset_same_source_max_tdoa_difference_seconds must be >= 0")
    if settings.onset_near_node_level_tolerance_db < 0.0:
        raise ValueError("onset_near_node_level_tolerance_db must be >= 0")
    if settings.onset_range_observable_interval_floor_aperture_fraction < 0.0:
        raise ValueError("onset_range_observable_interval_floor_aperture_fraction must be >= 0")
    if settings.onset_height_mirror_min_score_ratio < 1.0:
        raise ValueError("onset_height_mirror_min_score_ratio must be >= 1")
    if settings.onset_planar_layout_max_flatness_ratio < 0.0:
        raise ValueError("onset_planar_layout_max_flatness_ratio must be >= 0")
    if not (
        math.isfinite(settings.onset_compact_array_max_aperture_m) and settings.onset_compact_array_max_aperture_m > 0.0
    ):
        raise ValueError("onset_compact_array_max_aperture_m must be a finite value > 0")
# --- end Field Mode S-fixes onset ---


@dataclass(slots=True)
class StorageConfig:
    db_path: Path
    snippet_dir: Path
    training_dataset_dir: Path
    # Precedence: retention_policy_path overrides this default per label.
    snippet_retention_seconds: int
    retention_policy_path: Path
    retention_ephemeral_seconds: int
    retention_short_seconds: int
    retention_long_seconds: int
    retention_experiment_seconds: int
    retention_bit_reports_seconds: int
    retention_pings_seconds: int
    retention_track_updates_seconds: int
    retention_alerts_seconds: int
    retention_environment_seconds: int
    retention_dropped_tracks_seconds: int
    large_artifact_dir: Path


@dataclass(slots=True)
class FusionConfig:
    worker_count: int
    event_queue_size: int
    localization_queue_size: int
    classification_queue_size: int
    rules_queue_size: int
    birdnet_chunked_dispatch_enabled: bool
    birdnet_chunk_overlap_seconds: float
    birdnet_chunk_max_retries_per_chunk: int
    birdnet_chunk_min_retry_progress_seconds: float
    birdnet_chunk_retry_on_classifier_error: bool
    drop_on_backpressure: bool
    backpressure_drop_policy: str
    offline_replay_mode: bool
    sensor_energy_threshold_multiplier: float
    fallback_localization_confidence: float
    reporting_window_seconds: float
    omni_suppression_scope: str
    omni_suppression_max_distance_m: float
    taxonomy_refresh_interval_seconds: float
    retention_permanent_labels: tuple[str, ...]
    retention_long_security_confidence: float
    classification_audio_source: str = "beamformed"
    min_localization_confidence: float = overhaul_defaults.DEFAULT_MIN_LOCALIZATION_CONFIDENCE
    # Pre-render report-window gate (0 = off). When >0, a localized candidate is
    # skipped BEFORE the beamform render + classifier inference once this many
    # localized detections were already emitted for its (node, reporting window).
    # The storage-level dedupe in ReportingFusionPolicy made the same call
    # anyway — but only after paying for the render, which on the 2026-08-01
    # live box was ~89% of all classification-lane CPU.
    report_window_localized_emission_cap: int = 3


@dataclass(slots=True)
class IngestSidecarStartupConfig:
    ready_timeout_seconds: float
    ready_poll_interval_seconds: float
    healthcheck_timeout_seconds: float


@dataclass(slots=True)
class IngestSidecarProcessConfig:
    binary_path: Path
    spool_dir: Path
    consumer_name: str
    ingest_port: int
    sidecar_port: int
    storage_mode: str
    total_journal_budget_bytes: int
    admission_reserve_bytes: int
    allow_non_tmpfs_journal: bool
    memory_only_live_path: bool


@dataclass(slots=True)
class RulesConfig:
    rules_config_path: Path
    taxonomy_config_path: Path


@dataclass(slots=True)
class FederationPeerConfig:
    peer_id: str
    base_url: str
    api_key: str | None = None
    enabled: bool = True


@dataclass(slots=True)
class FederationConfig:
    enabled: bool
    server_id: str
    peers: tuple[FederationPeerConfig, ...]
    publish_interval_seconds: float
    heartbeat_interval_seconds: float
    link_timeout_seconds: float
    request_timeout_seconds: float
    track_ttl_seconds: float
    deconflict_mahalanobis_gate: float
    tqi_hysteresis: float
    deconflict_use_3d: bool = False
    auth_token: str | None = None


def _coerce_peer_enabled(value: object, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _normalize_base_url(value: str) -> str:
    text = value.strip()
    while text.endswith("/"):
        text = text[:-1]
    return text


def _load_federation_peers(*, raw_json: str | None, config_path: Path) -> tuple[FederationPeerConfig, ...]:
    text: str | None = None
    if raw_json is not None and raw_json.strip():
        text = raw_json
    elif config_path.exists():
        text = config_path.read_text(encoding="utf-8")
    if not text:
        return ()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        source = "MINIMAPPR_FEDERATION_PEERS_JSON" if raw_json else str(config_path)
        raise ValueError(f"Invalid federation peer JSON from {source}: {exc}") from exc

    if not isinstance(payload, list):
        raise ValueError("Federation peer config must be a JSON list")

    peers: list[FederationPeerConfig] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"Federation peer entry at index {idx} must be an object")
        peer_id = str(item.get("peer_id", "")).strip()
        base_url = _normalize_base_url(str(item.get("base_url", "")).strip())
        if not peer_id:
            raise ValueError(f"Federation peer entry at index {idx} is missing peer_id")
        if not base_url:
            raise ValueError(f"Federation peer '{peer_id}' is missing base_url")
        if peer_id in seen_ids:
            raise ValueError(f"Federation peer_id '{peer_id}' is duplicated")
        seen_ids.add(peer_id)
        api_key_raw = item.get("api_key")
        api_key = str(api_key_raw).strip() if api_key_raw is not None else None
        if api_key == "":
            api_key = None
        peers.append(
            FederationPeerConfig(
                peer_id=peer_id,
                base_url=base_url,
                api_key=api_key,
                enabled=_coerce_peer_enabled(item.get("enabled"), True),
            )
        )
    return tuple(peers)


@dataclass(slots=True)
class Settings:
    process_role: str = "combined"
    # Log output (core/logging_setup.py). The plain log goes to stderr; with a
    # directory set, each process also writes its own rotating minimappr-<role>.log
    # there, so at most (backups + 1) x max bytes per process stay on disk.
    log_level: str = "INFO"
    log_file_dir: str = ""
    log_file_max_bytes: int = 20_000_000
    log_file_backup_count: int = 5
    # Lines kept while the disk is slow; more than this are dropped and counted.
    log_queue_capacity_lines: int = 10_000
    # Ordinary pipeline drops are logged as counts this often (core/pipeline_drop_summary.py).
    pipeline_drop_summary_interval_seconds: float = 300.0
    host: str = "0.0.0.0"
    port: int = 8080
    # Client connections (core/tcp_keepalive.py): after this much silence the kernel
    # probes the peer; one that answers no probe is closed after 30 + 3 x 10 = 60 s.
    tcp_keepalive_idle_seconds: int = 30
    tcp_keepalive_probe_interval_seconds: int = 10
    tcp_keepalive_probe_count: int = 3
    # At shutdown, an upload that has begun has this long to arrive completely.
    # Requests that have arrived are finished, however long they take.
    shutdown_upload_wait_seconds: int = 8
    ingest_host: str = "0.0.0.0"
    ingest_port: int = 8081
    ingest_max_concurrent: int = 64
    ingest_request_timeout_seconds: float = 5.0
    # How long a retransmitted frame waits for its still-in-flight original
    # before answering 503 (never acked until the original commits). Must be
    # below ingest_request_timeout_seconds so this wait, not the route's
    # wait_for, decides the outcome.
    ingest_retransmit_in_flight_wait_seconds: float = 2.0
    # Node overflow/recovery reports waiting for storage; past this the oldest is
    # dropped. A node raises at most one per upload, so 256 covers a storage
    # block far longer than any housekeeping pass.
    ingest_pending_bit_report_limit: int = 256
    # Audio outage records (core/audio_outage_recorder.py). A gap losing more than
    # the minimum gets its own record; shorter ones only add to the daily totals.
    ingest_outage_min_seconds: float = 2.0
    # Missing audio that still arrives within this time is not lost. Nodes hold
    # audio for about 3 s. A node silent for longer is listed as an ongoing outage.
    ingest_outage_late_audio_window_seconds: float = 10.0
    # A link that keeps dropping must not fill the database.
    ingest_outage_records_per_node_per_day: int = 200
    # How often a split ``process_role=ingest`` process re-reads operator node
    # overrides (orientation, sensor offsets, position) from the shared DB, so a
    # PATCH /api/v1/nodes/{id} applies without restarting ingest. 0 disables.
    node_override_sync_interval_seconds: float = 2.0
    ingest_base_url: str = ""
    ingest_backend: str = "python"
    db_path: Path = Path("data/minimappr.db")
    snippet_dir: Path = Path("data/snippets")
    training_dataset_dir: Path = Path("data/training")
    # Precedence: retention_policy_path overrides this default per label.
    # Fallback bucket for classifiers without an explicit retention setting.
    # Matches the cleanup-side default (``retention_short_seconds``) so the
    # write-time expiry and the policy pass agree.
    snippet_retention_seconds: int = 86_400
    # Bulky detection audio is governed independently from the lightweight
    # detection record.  These defaults intentionally mirror the classifier
    # routing members, not the legacy retention tiers.
    retention_yamnet_audio_seconds: int = 86_400
    retention_birdnet_audio_seconds: int = 2_592_000
    retention_drone_audio_seconds: int = 2_592_000
    retention_alert_audio_seconds: int = 2_592_000
    retention_detection_metadata_seconds: int = 63_072_000
    # PTZ ``capture`` snapshots are alert evidence: same 30 d as alert audio/rows.
    retention_effector_snapshot_seconds: int = 2_592_000
    # What people asked to be done with an alert (``alert_actions``). Goes with its alert at the latest.
    retention_alert_actions_seconds: int = 2_592_000
    ingest_spool_dir: Path = Path("data/spool")
    ingest_spool_ready_ttl_seconds: float = 60.0
    ingest_spool_failed_ttl_seconds: float = 86_400.0
    ingest_spool_tmp_ttl_seconds: float = 300.0
    ingest_spool_poll_interval_seconds: float = 0.05
    ingest_spool_cleanup_interval_seconds: float = 5.0
    ingest_spool_worker_count: int = 1
    ingest_storage_mode: str = "spool"
    ingest_consumer_name: str = "python-ingest"
    direct_ingest_enabled: bool = True
    ingest_sidecar_enabled: bool = True
    ingest_sidecar_binary_path: Path = Path(DEFAULT_INGEST_SIDECAR_BINARY_PATH)
    ingest_sidecar_port: int = 8081
    ingest_sidecar_memory_only_live_path: bool = True
    ingest_sidecar_total_journal_budget_bytes: int = 268_435_456
    ingest_sidecar_admission_reserve_bytes: int = 16_777_216
    ingest_sidecar_allow_non_tmpfs_journal: bool | None = None
    ingest_sidecar_ready_timeout_seconds: float = 5.0
    ingest_sidecar_ready_poll_interval_seconds: float = 0.1
    ingest_sidecar_healthcheck_timeout_seconds: float = 0.5
    persist_observations_on_ingest: bool | None = None
    retention_policy_path: Path = Path("data/retention_policy.json")
    rules_config_path: Path = DEFAULT_RULES_CONFIG_PATH
    taxonomy_config_path: Path = Path("data/taxonomy.json")
    large_artifact_dir: Path = Path("data/artifacts")
    map_overlay_dir: Path = Path("data/overlays")
    capture_final_tracks_settle_seconds: float = 30.0
    # Calibration captures mirror raw f32 audio for every registered node in
    # RAM (~0.7 MB/s/node at 44.1 kHz × 4 ch): 2 min × 4 nodes ≈ 340 MB peak.
    # Hard cap enforced at session start rather than silently truncating.
    calibration_max_duration_s: float = 120.0
    iamf_ambi_profile: str = "parametric_v2"
    cors_allow_origins: tuple[str, ...] = ("http://localhost:8080", "http://127.0.0.1:8080")
    cors_allow_credentials: bool = False

    trigger_rms: float = 0.001
    trigger_cooldown_seconds: float = 0.8
    localization_window_seconds: float = 0.08
    classification_window_seconds: float = 30.0
    max_sensor_buffer_seconds: float = 32.0
    preprocess_enabled: bool = True
    ingest_gain_multiplier: float = 1.0
    audio_highpass_hz: float = 50.0
    audio_lowpass_hz: float = 0.0
    min_sensors_for_3d: int = 4
    min_sensors_for_2d: int = 3
    localization_max_tau_seconds: float = 0.02
    localization_algorithm: str = "gcc_phat"
    localization_strategy: str = "geometry_aware"
    # GCC-PHAT band per pair type (core/localization_band_policy.py). 50 Hz keeps
    # wind rumble and DC drift out of every pair. Intra-array pairs stop at the
    # array's own spatial-alias ceiling c / (2 d_max) (tetra ~3266 Hz, planar
    # ~3432 Hz): GCC-PHAT whitens every bin, so bins without signal add random
    # phase, and a Nyquist band reversed a 1500 Hz tetra bearing (dot 0.85 ->
    # -0.83). ``localization_band_max_hz = 0`` derives that ceiling per array; a
    # positive value overrides it for every array. Cross-node pairs (long
    # baselines, where c / 2d means nothing) use the wide cross-node band (0 =
    # Nyquist) and a Tukey taper that removes the zero-lag pull of a rectangular
    # cut through a loud call; E8 point-network recall 0.30 -> 0.46. Cross-node
    # pairs whiten with PHAT-beta (|X|^beta, 1 = plain PHAT) so the empty bins a
    # band-limited source leaves in the wide band count less than its signal.
    # Intra-array pairs get their own taper (removes the leakage that drags a
    # strong tone's lag toward zero; bench sweep windows 66 -> 1.7 deg) and
    # PHAT-beta (a tone's few bins outweigh the band's noise-only bins); see
    # core/localization_band_policy.py for the evidence.
    localization_band_min_hz: float = 50.0
    # Skip the per-window band-floor high-pass for a node whose ingest chain
    # already high-passes at or above it (saves a filter pass per window).
    # Off by default: the second pass sharpens the roll-off, so skipping it
    # moves solves slightly (golden tetra scenes: <=0.006 us TDOA, <=3 mm).
    localization_skip_window_highpass_when_ingest_highpassed: bool = False
    localization_band_max_hz: float = 0.0
    localization_cross_node_band_max_hz: float = 11_000.0
    localization_cross_node_window_taper_fraction: float = 0.2
    localization_intra_array_window_taper_fraction: float = INTRA_ARRAY_WINDOW_TAPER_FRACTION_DEFAULT
    localization_intra_array_phat_beta: float = INTRA_ARRAY_PHAT_BETA_DEFAULT
    # Inverted-mic check on positive-lobe intra-array pairs (core/sensor_polarity.py).
    localization_polarity_check_decisive_lobe_ratio: float = 2.0
    localization_polarity_check_min_decisive_pairs: int = 30
    localization_polarity_check_inverted_fraction: float = 0.8
    localization_cross_node_phat_beta: float = 0.7
    localization_srp_grid_resolution_m: float = 0.5
    localization_search_padding_m: float = 2.0
    localization_far_field_default_range_m: float = 50.0
    localization_far_field_max_range_m: float = overhaul_defaults.DEFAULT_LOCALIZATION_FAR_FIELD_MAX_RANGE_M
    localization_max_range_m: float = overhaul_defaults.DEFAULT_LOCALIZATION_MAX_RANGE_M
    localization_max_position_std_m: float = overhaul_defaults.DEFAULT_LOCALIZATION_MAX_POSITION_STD_M
    localization_std_range_factor: float = 1.0
    localization_position_std_floor_m: float = 30.0
    localization_bearing_cone_far_field_envelope_enabled: bool = False
    # Localization quality gate; see LocalizationConfig for the rationale behind
    # these defaults.
    localization_min_reportable_confidence: float = 0.0
    localization_max_reportable_gdop: float = 0.0
    localization_amplitude_range_prior_enabled: bool = False
    localization_amplitude_reference_level_db: float = 100.0
    localization_amplitude_prior_min_range_m: float = 5.0
    localization_amplitude_prior_max_range_m: float = 1000.0
    localization_amplitude_prior_std_factor: float = 2.0
    # Phase 4: windowed multi-node bearing triangulation (tier b). Ships off.
    multi_node_bearing_fusion_enabled: bool = False
    multi_node_bearing_window_seconds: float = 1.5
    multi_node_bearing_ttl_seconds: float = 4.0
    multi_node_bearing_min_separation_deg: float = 5.0
    multi_node_bearing_max_condition: float = 1e4
    # Agreement gate: reject when a ray misses the fused point by more than this
    # many lateral std (angular part scaled to the fused range, in quadrature with
    # the node's stated position std; min_lateral_std_m is a numerical floor).
    multi_node_bearing_max_miss_sigma: float = 3.0
    multi_node_bearing_min_lateral_std_m: float = 1.0
    # True enables cross-node TDOA automatically whenever the localization window
    # contains sensors from two or more nodes.  A single-node window has no
    # cross-node pairs, so it retains the normal per-node behavior.
    localization_cross_node_tdoa_enabled: bool = True
    # Cross-node lag search past baseline / c (core/pair_search_window.py):
    # sigma x the pair's combined clock 1-sigma, capped.
    localization_cross_node_clock_margin_sigma: float = pair_search_window_defaults.DEFAULT_CROSS_NODE_CLOCK_MARGIN_SIGMA
    localization_cross_node_clock_margin_max_seconds: float = (
        pair_search_window_defaults.DEFAULT_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS
    )
    localization_cross_node_admission_enabled: bool = False
    localization_cross_node_relative_energy_floor: float = 0.25
    localization_cross_node_max_extra_sensors: int = 4
    localization_music_azimuth_step_deg: float = 6.0
    localization_music_elevation_step_deg: float = 8.0
    localization_subspace_freq_min_hz: float = 300.0
    localization_subspace_freq_max_hz: float = 3500.0
    # Cascade strategy only. Confidence = mean pair quality x fit x observability;
    # pair quality (GCC-PHAT peak-to-sidelobe) is ~0.53 for uncorrelated noise
    # and ~0.72 at 0 dB, so 0.62 (midway) means a fix whose pairs are no better
    # than ~-5 dB always refines however well it fits. 0.45 dated from the raw
    # peak (<= 1/interp, 0.25 at the default interp 4, so it refined
    # everything) and let chance-level pairs with a good fit skip refinement.
    localization_refine_confidence_threshold: float = 0.62
    # Up/down half-space for SIRITH_PLANAR nodes that don't set their own
    # NodeSpec.half_space (firmware packets never do). "upper" | "lower" | "none".
    # Read by the Python solve (NodeRegistry.node_half_space) and the sidecar
    # (MINIMAPPR_LOCALIZATION_PLANAR_HALF_SPACE). A half-space also lets the
    # sidecar SRP solve a planar array on 3 channels (bearing only).
    localization_planar_half_space: str = DEFAULT_PLANAR_HALF_SPACE
    # Estimator for the single-node tetrahedral (Rust sidecar) path:
    #   "python_cartesian"— feed the sidecar's pairwise TDOAs + bearing into the Python
    #   "rust"            — trust the sidecar's own SRP-PHAT position (legacy behavior)
    localization_single_node_solver: str = "python_cartesian"
    localization_node_bearing_strength: float = 1.0
    localization_amplitude_ratio_strength: float = 0.15
    # obs_factor floor for bearing-observed Cartesian solves: a compact array's
    # covariance conditioning crushed healthy solves to ~0.002 confidence on the
    # 2026-08-01 live box. 1.0 = full escape (confidence = peak × fit quality);
    # 0.0 restores the legacy behavior.
    localization_obs_factor_bearing_floor: float = 1.0
    # Compact-array near-field collapse guard (core/far_field_model_selection.py).
    # Timing noise a near-field fix's curvature must beat: live 5 cm GCC-PHAT
    # jitter is 10-50 us, not the ~5 us interpolated sample the guard used, so
    # noise-fitted points 2-3 cm from the node kept "range_refined". 0 = legacy.
    localization_curvature_evidence_timing_floor_seconds: float = (
        far_field_model_selection_defaults.DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS
    )
    # A compact-array fix closer than this many apertures to the centroid is
    # replaced by a bearing: an exactly determined solve always has a
    # zero-residual point there. At 40 us jitter the floor alone still kept
    # ~0.6% of 100 m fixes, all within 1 cm of the node. 0 = off.
    localization_compact_array_minimum_near_field_range_apertures: float = (
        far_field_model_selection_defaults.DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES
    )
    # Multi-node twin of the compact-array guard (plan 2.5): a range-refined
    # Cartesian fix across nodes is demoted to a bearing when its curvature
    # evidence, counted once per node pair against the declared timing noise,
    # is under chi2(1) p=0.001. Stops a near point from absorbing declared
    # clock / node-position error as curvature. Python Cartesian solve only.
    localization_network_curvature_guard_enabled: bool = False
    # Floor (m) of the radial std an unobservable-range bearing cone gets
    # (core/far_field_bearing_cone.py; sidecar SRP and Python Cartesian alike).
    # The fixed 200 m pins a 1 m array's radial observability near zero.
    localization_cone_radial_std_floor_m: float = CONE_RADIAL_STD_FLOOR_M
    # The Cartesian solve leaves out a pair whose delay misses by more than this (s)
    # and three sigmas of its own clock, node position and sound speed errors
    # (core/tdoa_outlier_refit.py), so wrong cross-node peaks cannot set the
    # position. 0 = off, plain least squares; 1e-4 is the measured value
    # (docs/point_network_bakeoff.md, "Outlier scale").
    localization_tdoa_outlier_scale_seconds: float = DEFAULT_TDOA_OUTLIER_SCALE_SECONDS
    # 1-sigma relative error of the sound speed along a path, for that limit:
    # air temperature (3 C = 0.5 %) and wind (3 m/s = 0.9 %) with a recent
    # temperature reading, and the "assumed" one when the solve runs on
    # default_temperature_c or a node's override (core/sound_speed_uncertainty.py).
    localization_sound_speed_uncertainty_fraction: float = DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION
    localization_assumed_sound_speed_uncertainty_fraction: float = DEFAULT_ASSUMED_SOUND_SPEED_UNCERTAINTY_FRACTION
    # GCC-PHAT phase-slope sub-sample refinement runs only for |tau| up to
    # this (s): 200 us covers a 5 cm tetrahedron and leaves baselines over
    # ~6.9 cm on the parabolic peak (deep phase wrapping).
    localization_phase_slope_max_tau_seconds: float = DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS
    # Extra height (m) the sidecar SRP near-field grid reaches above the
    # highest active sensor, on top of localization_search_padding_m. 0 keeps
    # the grid at sensor heights +- padding, which misses a source tens of
    # metres above a near-level point network (plan 2.3, TODO.md).
    localization_search_height_above_sensors_m: float = 0.0
    wavelength_gating_enabled: bool = True
    wavelength_penalty_floor: float = 0.25
    skip_localization_for_classification: bool = False
    cluster_aware_localization: bool = True
    # Classification audio source (replaces the old beamforming on/off bool):
    #   "beamformed"        — DAS / band-split render feeds the classifier (default)
    #   "omni"              — raw loudest-mic / reporting-node omni window
    #   "nearest_node_omni" — raw omni of the sensor/node nearest the localized
    #                         source (falls back to loudest-mic omni when
    #                         localization confidence is below the threshold).
    classification_audio_source: str = "beamformed"
    # Minimum localization confidence for nearest_node_omni sensor selection.
    # Previously hardcoded 0.20 in the Rust dsp_worker; now configurable both sides.
    min_localization_confidence: float = overhaul_defaults.DEFAULT_MIN_LOCALIZATION_CONFIDENCE
    beamformer_type: str = "band_split_das"
    beamformed_classification_min_sensor_count: int = 2
    beamformed_classification_confidence_margin: float = 0.0
    beamform_render_highpass_hz: float = 100.0
    beamform_low_crossover_width_hz: float = 100.0
    beamform_high_crossover_width_min_hz: float = 400.0
    beamform_high_crossover_width_fraction: float = 0.15
    # Plan 1H: above the alias cutoff the classifier render uses the reference mic
    # instead of the unsteered channel mean (comb-filters high song). Default off.
    classifier_render_high_band_reference_mic_enabled: bool = False
    mvdr_diagonal_loading: float = 1e-3
    classifier_diagonal_loading_scale: float = 10.0
    classifier_stage_timeout_seconds: float = 30.0
    pre_classification_highpass_hz: float = 0.0
    pre_classification_lowpass_hz: float = 0.0
    gcc_phat_interp_factor: int = 4
    localization_buffer_wait_max_seconds: float = 0.30
    # --- coverage race fix ---
    localization_coverage_wait_all_streaming_nodes_enabled: bool = True
    localization_coverage_stall_budget_seconds: float = 0.5
    # 0 = derived from node geometry; > 0 = explicit override (see LocalizationConfig).
    localization_coverage_total_cap_seconds: float = 0.0
    # --- end coverage race fix ---
    # Per-pair window coverage (see LocalizationConfig; core/localization_pair_coverage.py).
    localization_pair_min_covered_fraction: float = 0.85
    localization_pair_coverage_gap_dilation_seconds: float = 0.0

    default_temperature_c: float = 20.0
    default_humidity: float = 0.5
    environment_reading_max_age_seconds: float = 300.0
    site_origin_source: str = "auto"
    site_origin_lat: float = 44.98698840878797
    site_origin_lon: float = -93.2579197515542
    # Site-specific fallback altitude (metres, WGS-84 ellipsoid) used only when
    # no contributing node reports a real 3D GNSS fix. A 3D fix is always
    # preferred; this exists so a 2D-fix-only anchor does not pin the ENU frame
    # at 0 m and turn every ``z`` into a raw GPS altitude.
    site_origin_alt_m: float = 285.75
    coordinate_mode: str = "flat"

    # Per-context classifier routing (see minimappr/classifiers/routing.py).
    # Replaces the removed single-backend ``classifier_backend`` setting.
    classifier_routing_config_path: Path = Path("data/classifier_routing.json")
    audio_processing_config_path: Path = Path("data/audio_processing.json")
    birdnet_enabled: bool = True
    drone_head_enabled: bool = True
    drone_head_model_path: Path = Path("data/models/drone_head.onnx")
    # 0.7: on held-out nights this bar cut false drone calls from 30 to 3 of 2,836 site
    # clips; drones mixed 3 dB under the site noise were still found 80% of the time.
    drone_head_min_confidence: float = 0.7
    drone_head_min_frame_fraction: float = 0.2
    # Extra drone-head qualification gates (0.0 = off, today's behavior): a
    # positive class must beat ambient's clip mean by the margin, and the
    # reported clip mean must clear the floor to label at all.
    drone_head_ambient_margin: float = 0.0
    drone_head_min_mean_confidence: float = 0.0
    # Off by default (C3): the speech pipeline moves to a continuous VAD scanner,
    # which would otherwise transcribe passers-by on outdoor sites.
    stt_enabled: bool = False
    stt_model_id: str = "onnx-community/moonshine-base-ONNX"
    stt_model_cache_dir: Path = Path("data/models/huggingface")
    stt_trigger_min_confidence: float = 0.5
    speech_audio_dir: Path = Path("data/speech")
    transcript_retention_seconds: float = 604_800.0
    omni_scan_enabled: bool = True
    omni_scan_interval_seconds: float = 30.0
    omni_scan_window_seconds: float = 21.0
    omni_scan_min_rms: float = 0.001
    # When much of the window was scanned before (around an outage), a scan reads
    # just the new part, in a clip of at least this length. 3 s is one BirdNET
    # analysis frame. The scanner caps it at half the interval and half the window.
    omni_scan_shortest_clip_seconds: float = 3.0
    # Gate (and classify) the clearest single channel instead of the channel mean:
    # the mean can phase-cancel a narrowband call one microphone hears well.
    omni_scan_clearest_channel_gate_enabled: bool = False
    t3t4_enabled: bool = True
    t3t4_min_confidence: float = 0.5
    t3t4_min_repeats: int = 3
    # Alarm makers state 3.4 +-0.5 kHz sounders; most are near 3.1-3.2 kHz.
    t3t4_tone_band_low_hz: float = 2700.0
    t3t4_tone_band_high_hz: float = 4000.0
    t3t4_tolerance: float = 0.18
    t3t4_hysteresis_hi_ratio: float = 5.0
    t3t4_hysteresis_lo_ratio: float = 2.5
    # The alarm gate first turns on at no less than this share of the pulse energy,
    # so background swings and echoes do not fill the pauses; then it also tries a
    # half and a quarter of it. 0 = noise floor only.
    t3t4_pulse_level_ratio: float = 0.4
    yamnet_min_confidence: float = 0.25
    yamnet_input_target_rms: float = YAMNET_DEFAULT_TARGET_RMS
    yamnet_max_input_gain: float = YAMNET_DEFAULT_MAX_INPUT_GAIN
    # Noise-floor texture gate. Classification windows that contain only the
    # node's noise floor are boosted ~30 dB by the bounded-RMS AGC and confidently
    # mislabeled ("Zipper (clothing)", "Fireworks", ...). Flat, featureless hiss
    # is separated from real events by low energy contrast AND high spectral
    # flatness. ``confidence_factor`` defaults to 1.0 = annotate-only; set it
    # below 1.0 to actually demote flagged results.
    classification_texture_gate_enabled: bool = True
    classification_texture_gate_contrast_db: float = 8.0
    classification_texture_gate_flatness_min: float = 0.2
    classification_texture_gate_confidence_factor: float = 1.0
    # Classification-stage admission ordering (see core/classification_priority.py).
    # The lane is the pipeline bottleneck; when it cannot drain, these decide
    # which queued work runs and which is shed. Ordering only — never affects
    # what a classifier returns. Disable to fall back to plain FIFO.
    classification_priority_enabled: bool = True
    classification_priority_track_radius_m: float = 50.0
    classification_priority_track_cache_seconds: float = 1.0
    classification_priority_buckets: int = 10
    classification_priority_track_weight: float = 0.35
    classification_priority_confidence_weight: float = 0.25
    classification_priority_tier_weight: float = 0.15
    classification_priority_signal_weight: float = 0.15
    classification_priority_corroboration_weight: float = 0.10
    birdnet_trigger_min_confidence: float = 0.50
    # eBird range-probability floor for the site's BirdNET species vocabulary
    # (birdnet.model_loader "geo" model). This is a hard vocabulary cut, not a
    # score down-weight: a species below this threshold cannot be classified
    # at all, regardless of how confident the acoustic model is. 0.03 excluded
    # rare/edge-of-range/nocturnal-migrant species outright; 0.01 keeps a
    # meaningfully wider vocabulary while still filtering the geo model's
    # long tail of near-zero-probability species.
    birdnet_geo_min_confidence: float = 0.01
    # Concurrent BirdNET predict-sessions. 1 serializes all fusion workers
    # through a single session (each extra session costs ~125 MB RSS and one
    # TFLite subprocess); raise to ~fusion_worker_count on multi-core boxes.
    birdnet_pool_size: int = 2
    # Overlap between BirdNET's internal 3 s inference segments when a clip
    # longer than 3 s (the 21-30 s windows this pipeline actually sends) is
    # classified in one predict_session() call. At the default 0 s, a call
    # spanning a segment boundary is split and weakened in both fragments;
    # ~1-2 s of overlap gives boundary-straddling calls a second, unsplit look
    # at the cost of re-scoring the shared tail. Must be in [0, 3.0).
    birdnet_session_overlap_seconds: float = 1.5
    # BirdNET request coalescing. A `run_arrays()` call costs ~1.0 s of fixed
    # barrier synchronization whatever the payload (measured: 1048 ms for 0.25 s
    # of audio, 1349 ms for 30 s), so the number of calls dominates cost.
    # IMPORTANT: a batch can only contain callers that are *concurrently* inside
    # classify(), which is capped by `fusion_worker_count`. Raising the wait
    # window does not gather more clips than there are classification workers —
    # raise `fusion_worker_count` (and this size) together to get bigger batches.
    # The window must stay well under `classifier_stage_timeout_seconds`, since
    # waiting counts against the stage timeout. 0 disables batching entirely.
    birdnet_batch_max_wait_seconds: float = 0.5
    birdnet_batch_max_size: int = 16
    # Drive BirdNET's TFLite graph in-process instead of through the birdnet
    # package's multiprocess session pipeline, whose shutdown barrier costs
    # ~1.0s per call regardless of payload (50x on a 3s clip, 6.7x on 30s;
    # scores verified identical to 2.8e-07). Falls back automatically if the
    # interpreter cannot be built. Set false to force the session pipeline.
    birdnet_direct_inference: bool = True
    # Interpreter threads per pooled slot; TFLite saturates at ~4 on this model.
    birdnet_direct_num_threads: int = 4
    # ── BirdNET+ V3.0 (Field Mode W1-birdnet-v3) ──────────────────────────────
    # "2.4" = TFLite v2.4 (birdnet package, unchanged behaviour); "3.0" =
    # BirdNET+ V3.0.1 ONNX (scripts/fetch_birdnet_v3.py). Restart-required.
    # V3 confidences are on a different scale: re-tune thresholds before
    # switching (docs/field_mode_progress/birdnet_v3.md).
    birdnet_model_version: str = "2.4"
    birdnet_v3_model_path: Path = DEFAULT_BIRDNET_V3_MODEL_PATH
    birdnet_v3_labels_path: Path = DEFAULT_BIRDNET_V3_LABELS_PATH
    # Regional label subset: one scientific/common name or BirdNET id per line.
    # Empty = all 11,725 classes.
    birdnet_v3_species_list_path: str = ""
    # Shorter clips are padded with noise at their own floor (never zeros).
    birdnet_v3_min_window_seconds: float = 2.0
    # V3 pools over the whole window, so a short call is diluted by long
    # windows (house finch in noise: 0.92 at 3 s, 0.83 at 6 s, 0.48 at 12 s).
    # 6 s with 50% overlap keeps every <=3 s call whole in some window.
    birdnet_v3_max_window_seconds: float = 6.0
    birdnet_v3_window_overlap_seconds: float = 3.0
    # Silence guard: tolerated NaN/inf sample fraction before a clip is
    # rejected; there is deliberately no level threshold (faint birds pass).
    birdnet_v3_max_nonfinite_sample_fraction: float = 0.01
    birdnet_v3_pad_noise_floor_percentile: float = 10.0
    birdnet_v3_num_threads: int = 4
    # ── end BirdNET+ V3.0 ──────────────────────────────────────────────────────
    # --- Field Mode W2-onset-srp ---
    # Master flag: onset-weighted short-frame SRP + spatial clustering replaces the single-window solve.
    localization_onset_clustering_enabled: bool = False
    # Audio kept before the trigger's window centre (onsets lead the trigger frame).
    onset_analysis_pre_trigger_seconds: float = 0.3
    # Audio after the trigger; the plan's shared 1.0-1.5 s active window.
    onset_analysis_post_trigger_seconds: float = 1.2
    # Max wait without buffer progress for every node to cover the analysis span (non-blocking poll).
    onset_buffer_wait_max_seconds: float = 3.0
    # Log-spaced sub-bands in the onset history (plan: 32-48).
    onset_subband_count: int = 32
    # Spectral-flux history hop.
    onset_hop_seconds: float = 0.01
    # Lowest analysed frequency (wind/rumble below).
    onset_band_min_hz: float = 500.0
    # Highest analysed frequency (clamped to Nyquist).
    onset_band_max_hz: float = 12000.0
    # Onset = flux peak above median + k*MAD of the window's own flux (noise-relative, no level gate).
    onset_flux_threshold_mad_multiplier: float = 4.0
    # Minimum spacing between onsets on one node.
    onset_min_separation_seconds: float = 0.04
    # Strongest onsets kept per node per window (compute cap).
    onset_max_onsets_per_window: int = 16
    # Template frame length after each onset (plan: 60-100 ms).
    onset_frame_seconds: float = 0.08
    # Template start before the onset hop (hop quantisation).
    onset_frame_pre_roll_seconds: float = 0.01
    # Sub-band is active when this far above its own noise floor.
    onset_active_band_snr_db: float = 6.0
    # Frames with RMS bandwidth below this correlate envelopes (pure tones cycle-skip).
    onset_narrowband_bandwidth_hz: float = 300.0
    # SRP grid azimuth step.
    onset_srp_azimuth_step_deg: float = 2.0
    # SRP direction-grid elevation step.
    onset_srp_elevation_step_deg: float = 10.0
    # Nearest SRP ring around the layout centroid.
    onset_srp_grid_min_range_m: float = 1.0
    # Farthest finite SRP ring (a far-field ring is added).
    onset_srp_grid_max_range_m: float = 300.0
    # Log-spaced SRP rings between min and max range.
    onset_srp_grid_ring_count: int = 40
    # SRP peaks kept per onset frame.
    onset_srp_peaks_per_frame: int = 3
    # Secondary frame peaks must reach this fraction of the frame's best peak.
    onset_srp_peak_min_relative_height: float = 0.6
    # Spatial clustering radius near the layout.
    onset_cluster_radius_m: float = 3.0
    # Radius grows with range (TDOA posteriors stretch radially).
    onset_cluster_range_fraction: float = 0.2
    # Clustering radius for direction-only (single-array) peaks.
    onset_cluster_angle_deg: float = 10.0
    # Clusters lighter than this fraction of the heaviest are dropped as noise.
    onset_cluster_min_weight_fraction: float = 0.15
    # Most candidate birds reported per window.
    onset_cluster_max_count: int = 4
    # Shortest reflection lag treated as an echo.
    onset_echo_min_lag_seconds: float = 0.003
    # Longest reflection lag treated as an echo.
    onset_echo_max_lag_seconds: float = 0.03
    # A secondary cluster needs this fraction of its frames led by its own onsets, else echo.
    onset_echo_min_independent_fraction: float = 0.5
    # Multi-node: nearer node may read this much below a farther one before the cluster is held tentative.
    onset_level_consistency_margin_db: float = 8.0
    # A secondary cluster needs this many independent onsets to be accepted (else tentative).
    onset_persistence_min_independent_onsets: int = 2
    # Onsets already localized are remembered this long so overlapping windows do not duplicate birds.
    onset_dedupe_ttl_seconds: float = 6.0
    # --- Field Mode S-fixes onset ---
    # Multi-node windows: one node's own (range-blind) compact pairs carry at most this share of
    # a frame's SRP weight, so a source next to that node is still placed by cross-node pairs.
    onset_frame_max_intra_node_weight_share: float = 0.35
    # Polar shells around each node so a source ~1-8 m from one node is sampled finely (0 = off).
    onset_srp_node_grid_ring_count: int = 8
    # Innermost node shell radius.
    onset_srp_node_grid_min_range_m: float = 0.5
    # Outermost node shell radius.
    onset_srp_node_grid_max_range_m: float = 8.0
    # Node-shell azimuth step.
    onset_srp_node_grid_azimuth_step_deg: float = 5.0
    # Node-shell elevation step.
    onset_srp_node_grid_elevation_step_deg: float = 10.0
    # Sources lie between the ground and the canopy ceiling (grid + LM bounds + mirror choice).
    onset_ground_prior_enabled: bool = True
    # Ground lies this far below the node plane (fitted through node centroids).
    onset_node_height_above_ground_m: float = 1.5
    # Canopy ceiling: highest plausible source above ground.
    onset_source_max_height_above_ground_m: float = 50.0
    # Node centroids flatter than this (out-of-plane / in-plane spread) are planar: height has a mirror twin.
    onset_planar_layout_max_flatness_ratio: float = 0.1
    # A height and its node-plane mirror are told apart only if one's SRP beats the other's by this ratio.
    onset_height_mirror_min_score_ratio: float = 1.05
    # Judge range observability from the cluster's SRP profile along its bearing.
    onset_range_profile_enabled: bool = True
    # Nearest range sampled by the profile (from the layout centroid).
    onset_range_profile_min_range_m: float = 0.5
    # Farthest range sampled by the profile.
    onset_range_profile_max_range_m: float = 1000.0
    # Log-spaced ranges in the profile.
    onset_range_profile_sample_count: int = 96
    # Profile follows the SRP ridge within this cone around the bearing.
    onset_range_profile_cone_half_angle_deg: float = 3.0
    # Angular step inside that cone.
    onset_range_profile_cone_step_deg: float = 1.0
    # Ranges whose SRP is at least this fraction of the profile peak are supported.
    onset_range_profile_support_ratio: float = 0.9
    # Supported range interval wider than this (far / near) => range_bearing_projected.
    onset_range_observable_max_interval_ratio: float = 2.0
    # ... or narrower than this fraction of the layout aperture (inside the layout any ratio is large).
    onset_range_observable_interval_floor_aperture_fraction: float = 0.5
    # A fix in a node's near field must be louder there than at the farthest node by the
    # spreading prediction minus this (else a weaker cluster is tentative).
    onset_near_node_level_tolerance_db: float = 10.0
    # Two accepted clusters whose fixes predict cross-node TDOAs this close are one source
    # (planar layouts leave a ridge of TDOA-equivalent 3-D points); the weaker is held.
    onset_same_source_max_tdoa_difference_seconds: float = 0.0015
    # A layout no wider than this (m) is one compact array to onset clustering:
    # direction grid instead of the spatial grid, and no envelope correlation
    # on its pairs (core/far_field_model_selection.py COMPACT_ARRAY_MAX_APERTURE_M).
    onset_compact_array_max_aperture_m: float = far_field_model_selection_defaults.COMPACT_ARRAY_MAX_APERTURE_M
    # --- end Field Mode S-fixes onset ---
    # --- end Field Mode W2-onset-srp ---
    # --- Field Mode W3-attribution ---
    # Master flag: attribute classifier labels to onset clusters sharing a window (SNR gradient, then LOCO).
    onset_attribution_enabled: bool = False
    # A cluster counts as heard on a node from this band SNR (dB above that node's floor).
    onset_attribution_audible_snr_db: float = 3.0
    # Gradient tier: target must out-read every in-window interferer on the classifying node by this much.
    onset_attribution_dominance_margin_db: float = 10.0
    # Gradient tier: max spreading-model residual / dominance misprediction before it falls to LOCO.
    onset_attribution_spreading_tolerance_db: float = 6.0
    # LOCO: mask other clusters with noise at the floor and rerun the classifier (in-memory only).
    onset_attribution_loco_enabled: bool = True
    # LOCO classifier reruns allowed per analysis window (shared by its clusters); beyond -> unlabelled.
    onset_attribution_loco_max_reruns_per_window: int = 4
    # LOCO rerun's top species must reach this confidence to settle the label.
    onset_attribution_loco_min_confidence: float = 0.3
    # ... and lead the runner-up species by this much.
    onset_attribution_loco_label_margin: float = 0.1
    # A label "collapsed" (belonged to a masked cluster) when its rerun score <= ratio x original.
    onset_attribution_loco_collapse_ratio: float = 0.5
    # STFT frame used for the time-frequency mask.
    onset_attribution_loco_stft_frame_seconds: float = 0.02
    # Per-bin noise floor = this percentile of the window's magnitudes (Rayleigh-corrected).
    onset_attribution_loco_noise_floor_percentile: float = 20.0
    # A masked region runs while its band stays this far above the floor ...
    onset_attribution_loco_mask_active_snr_db: float = 6.0
    # ... until quiet for this long ...
    onset_attribution_loco_mask_release_seconds: float = 0.05
    # ... capped at this duration.
    onset_attribution_loco_mask_max_seconds: float = 1.0
    # Masked band = the onset's rising band widened by this on each side.
    onset_attribution_loco_mask_band_padding_hz: float = 150.0
    # Single array: a cluster held only by persistence whose band differs from every accepted
    # cluster (so not an echo/sidelobe) gets its own product for attribution to label.
    onset_attribution_promote_band_distinct_tentative: bool = True
    # Closeout B2: once a window's sibling clusters are classified, a gradient-settled cluster
    # drops labels another settled (gradient/LOCO) sibling claims as its top label.
    onset_window_label_reconciliation_enabled: bool = False
    # Max wait for the rest of a window's siblings (dropped/failed siblings never arrive);
    # held products are then reconciled with whatever arrived.
    onset_window_label_reconciliation_timeout_seconds: float = 2.0
    # Plan 1G: at most this many sibling clusters of one onset analysis window are
    # classified/reported (strongest first; accepted before promoted tentatives).
    onset_sibling_report_max_per_analysis_window: int = (
        DEFAULT_MAX_REPORTED_SIBLINGS_PER_ANALYSIS_WINDOW
    )
    # Closeout B3: when only single-mic (POINT) nodes contribute to an onset fix and their
    # horizontal minor/major spread (std ratio) is below this, the fix may be the mirror
    # image across the node line: report it as range_asymptotic (bearing ray, no track).
    # 0 disables. Rigid multi-mic arrays resolve the side themselves and are never guarded.
    localization_collinear_mirror_max_aspect_ratio: float = 0.2
    # Ingest: also trigger when a frame stands this far above the node's own tracked floor
    # (OR with the absolute trigger_rms gate), so faint distant birds open windows.
    trigger_noise_floor_relative_enabled: bool = True
    trigger_noise_floor_relative_snr_db: float = overhaul_defaults.DEFAULT_NOISE_FLOOR_RELATIVE_TRIGGER_SNR_DB
    # Floor tracker: slow rise (a call barely lifts it) ...
    trigger_noise_floor_rise_seconds: float = 20.0
    # ... fast fall into quiet gaps.
    trigger_noise_floor_fall_seconds: float = 0.5
    # No relative trigger until a node's floor has seen this much audio.
    trigger_noise_floor_warmup_seconds: float = 1.0
    # Floor/level clamp so digital silence cannot make bit noise "loud".
    trigger_noise_floor_minimum_rms: float = 1e-5
    # Raise the relative bar by this x the slow mean excess of non-triggering frames over the
    # floor, so gusty wind/rain peaks do not trigger every cooldown (0 = bare snr_db bar).
    trigger_noise_floor_fluctuation_multiplier: float = 1.5
    # The relative trigger (floor and decision) follows the median channel's frame RMS (lower
    # middle for an even count) instead of the strongest channel's: independent per-microphone
    # transients (raindrop clicks) lift one channel, a real source lifts them all. The absolute
    # trigger_rms gate keeps the strongest channel. Rain replay: 73/h -> 20/h
    # (docs/faint_call_admission_results.md). Also moves the floor the impulse family's
    # short-block test is judged against whenever that family is on, even with the relative
    # trigger off. Python direct ingest only, read at startup (restart required); the
    # sidecar's key is localization_trigger_median_channel_level_enabled.
    trigger_noise_floor_median_channel_level_enabled: bool = True
    # A frame loud enough to trigger must also be the same sound on the node's microphones
    # (core/cross_channel_similarity.py), so self-noise and rain clicks open no solve. Applies
    # to the absolute and the relative trigger; nodes with one or two microphones are not checked.
    trigger_cross_channel_similarity_enabled: bool = True
    # Relative trigger also judges each frame's loudest short block (OR), so a call
    # shorter than a frame is not diluted by the frame's quiet remainder.
    trigger_short_block_excess_enabled: bool = False
    trigger_short_block_seconds: float = overhaul_defaults.DEFAULT_TRIGGER_SHORT_BLOCK_SECONDS
    # --- end Field Mode W3-attribution ---
    detection_min_confidence: float = 0.4
    cop_detections_max_items: int = 150
    cop_tracks_max_items: int = 150
    cop_detections_max_age_seconds: float = 86_400.0
    cop_tracks_max_age_seconds: float = 86_400.0
    heuristic_ambient_rms_threshold: float = 0.01
    heuristic_impulse_crest_threshold: float = 10.0
    heuristic_impulse_bandwidth_threshold_hz: float = 1200.0
    heuristic_bird_centroid_min_hz: float = 2200.0
    heuristic_bird_zcr_min: float = 0.12
    heuristic_speech_centroid_min_hz: float = 200.0
    heuristic_speech_centroid_max_hz: float = 2200.0
    heuristic_speech_zcr_min: float = 0.04
    heuristic_speech_zcr_max: float = 0.2
    heuristic_speech_flatness_max: float = 0.75
    heuristic_machine_centroid_max_hz: float = 450.0
    heuristic_machine_flatness_max: float = 0.55
    heuristic_unknown_min_score: float = 0.2
    heuristic_unknown_score: float = 0.6

    association_distance_m: float = 8.0
    association_max_gate_m: float = 32.0
    association_chi2_gate: float = 9.0
    association_gate_scales_with_covariance_enabled: bool = False
    track_stale_seconds: float = 20.0
    tracking_filter: str = "kalman"
    kalman_process_noise: float = 2.0
    kalman_measurement_noise: float = 1.5
    kalman_initial_position_variance: float = 4.0
    kalman_initial_velocity_variance: float = 16.0
    linear_position_alpha: float = 0.4
    linear_velocity_alpha: float = 0.5
    tqi_weight_confidence: float = 0.3
    tqi_weight_corroboration: float = 0.3
    tqi_weight_recency: float = 0.2
    tqi_weight_sensor: float = 0.2
    track_drop_multiplier: float = 3.0
    track_reap_multiplier: float = 5.0
    # Per-category track lifecycle / process noise. 0.0 = inherit the base
    # ``track_stale_seconds`` / ``kalman_process_noise`` above.
    track_stale_seconds_wildlife: float = 120.0
    track_stale_seconds_vehicle: float = 60.0
    track_stale_seconds_human: float = 60.0
    track_stale_seconds_security: float = 20.0
    kalman_process_noise_wildlife: float = 0.5
    kalman_process_noise_vehicle: float = 4.0
    kalman_process_noise_human: float = 1.0
    kalman_process_noise_security: float = 2.0
    kalman_max_coast_process_seconds: float = 10.0
    kalman_coast_velocity_half_life_seconds: float = 10.0
    association_category_gate_enabled: bool = True
    association_fingerprint_weight: float = 3.0
    track_fingerprint_alpha: float = 0.3
    track_fingerprint_top_k: int = 8
    dormant_reacquire_enabled: bool = True
    dormant_ttl_seconds: float = 1800.0
    dormant_reacquire_radius_m: float = 20.0
    dormant_fingerprint_min_similarity: float = 0.4
    dormant_confidence_half_life_seconds: float = 300.0
    dormant_max_records: int = 64
    # --- Field Mode W2-tracker ---
    # stationary_hold tuning (perched random-walk filter: birds sit, then hop).
    # Which categories use it: tracking_mode_by_category (localization overhaul
    # block below; core/tracking_mode_config.py).
    tracking_perched_position_diffusion_m2_per_second: float = 0.05
    # A fix this far from the perch restarts the filter there instead of
    # averaging two perches. Relocation gate: a same-species hop up to
    # relocation_gate_max_m after >= min_silence keeps the track identity.
    tracking_perched_relocation_snap_distance_m: float = 6.0
    tracking_perched_relocation_gate_max_m: float = 30.0
    tracking_perched_relocation_min_silence_seconds: float = 2.0
    tracking_perched_relocation_ghost_seconds: float = 30.0
    # Per-track species belief (capped log-odds) replaces the single-label
    # overwrite for these categories; tracks below display_min_belief are hidden.
    tracking_species_log_odds_enabled: bool = False
    tracking_species_log_odds_label_categories: str = "wildlife"
    tracking_species_log_odds_prior_probability: float = 0.1
    tracking_species_log_odds_per_update_cap: float = 3.0
    tracking_species_log_odds_total_cap: float = 6.0
    tracking_species_log_odds_evidence_top_k: int = 3
    tracking_species_display_min_belief: float = 0.5
    tracking_species_belief_exposed_top_n: int = 5
    # Bind unpositioned (omni / bearing-only) detections to recent tracks via
    # DOA bearing, cross-node TDOA hyperbola or node-level ranking.
    tracking_partial_constraint_binding_enabled: bool = False
    tracking_partial_binding_window_seconds: float = 25.0
    tracking_partial_binding_bearing_sigma_deg: float = 10.0
    tracking_partial_binding_hyperbola_sigma_m: float = 2.0
    tracking_partial_binding_snr_level_margin_db: float = 7.0
    tracking_partial_binding_max_normalized_residual: float = 3.0
    tracking_partial_binding_species_top_k: int = 3
    tracking_partial_binding_soft_update_gain: float = 0.3
    tracking_partial_binding_ambiguity_score_ratio: float = 0.5
    # Two thresholds: BirdNET keeps results down to localize_to_track (they feed
    # track belief, flagged below_display_threshold); only the display floor shows alone.
    birdnet_two_threshold_enabled: bool = False
    birdnet_localize_to_track_min_confidence: float = 0.15
    # --- end Field Mode W2-tracker ---
    # --- Field Mode W3-birdnet-cutover ---
    # V3.0 threshold set, live only with birdnet_model_version="3.0" (the
    # v2.4 set is the three keys it replaces). Defaults: quantile-matched to
    # the v2.4 values on the same audio (birdnet_cutover.md); V3 scores sit on
    # another scale, so 0.5 in v2.4 is not 0.5 in V3.
    birdnet_v3_trigger_min_confidence: float = BIRDNET_V3_DEFAULT_TRIGGER_MIN_CONFIDENCE
    birdnet_v3_localize_to_track_min_confidence: float = BIRDNET_V3_DEFAULT_LOCALIZE_TO_TRACK_MIN_CONFIDENCE
    birdnet_v3_species_display_min_belief: float = BIRDNET_V3_DEFAULT_SPECIES_DISPLAY_MIN_BELIEF
    # Under V3, rewrite v2.4-keyed rules / retention / routing labels and
    # thresholds in memory at load (files untouched).
    birdnet_v3_label_migration_enabled: bool = True
    # Turn the two-threshold-without-perched+log-odds warning into an error.
    birdnet_two_threshold_require_tracker_companions: bool = False
    # --- end Field Mode W3-birdnet-cutover ---
    # --- Field Mode W3-entity --- bird-entity reporting (Heard nearby ->
    # Direction known -> Pinpointed) replacing the bucketed ReportingFusionPolicy
    # for entity_reporting_label_categories, plus a rules grace window for
    # unlocalized entities. Knob meanings: core/entity_reporting_config.py.
    entity_reporting_enabled: bool = True
    entity_reporting_label_categories: str = "wildlife"
    entity_absorption_window_seconds: float = 60.0
    entity_absorption_max_fix_distance_m: float = 12.0
    entity_absorption_max_node_distance_m: float = 50.0
    entity_absorption_max_bearing_difference_deg: float = 20.0
    entity_pinpointed_max_horizontal_uncertainty_m: float = 15.0
    entity_spatial_state_hold_seconds: float = 120.0
    entity_expiry_seconds: float = 300.0
    entity_bearing_default_half_width_deg: float = 15.0
    entity_bearing_min_half_width_deg: float = 5.0
    entity_bearing_max_half_width_deg: float = 45.0
    entity_uncertainty_sigma_multiplier: float = 2.0
    entity_notification_grace_seconds: float = 4.0
    entity_maintenance_interval_seconds: float = 1.0
    entity_max_tracked_entities: int = 512
    # --- end Field Mode W3-entity ---
    # --- Field Mode S-fixes tracking --- (core/track_species_association_gate.py,
    # core/track_perched_concurrency.py). Active only with their parent flags.
    # With species log-odds: a detection claiming one species (score >= the
    # claim floor) never associates to a track confident in another species.
    tracking_species_association_gate_enabled: bool = True
    tracking_species_association_confident_probability: float = 0.5
    tracking_species_association_detection_claim_probability: float = 0.15
    # With the perched filter: a fix on another perch never snaps a track that
    # sang < min_silence ago or has a same-species neighbour active this recently.
    tracking_perched_concurrent_perch_guard_enabled: bool = True
    tracking_perched_concurrent_activity_seconds: float = 30.0
    # --- end Field Mode S-fixes tracking ---
    # --- Field Mode S-fixes tracking --- entity absorption (knob meanings:
    # core/entity_reporting_config.py) + the tracker keys above.
    entity_absorption_min_species_belief: float = 0.3
    entity_absorption_covariance_gate_enabled: bool = True
    entity_absorption_chi2_gate: float = 9.21
    entity_absorption_min_fix_distance_m: float = 3.0
    entity_concurrent_fix_window_seconds: float = 2.0
    entity_bearing_evidence_absorption_enabled: bool = True
    entity_canonical_row_fused_position_enabled: bool = True
    # --- end Field Mode S-fixes tracking ---

    fusion_worker_count: int = 2
    fusion_event_queue_size: int = 512
    fusion_localization_queue_size: int = 1024
    # Queue depth is a latency floor, not just headroom: with drop-oldest
    # eviction the worker always dequeues the head — i.e. the oldest of
    # <depth> items — so a deep queue converts overload into silent staleness.
    # At the observed live throughput (~0.7 items/s) 1024 was ~23 minutes of
    # built-in lag while the drop volume stayed identical. 64 bounds
    # queue-induced staleness to ~90 s at that rate.
    fusion_classification_queue_size: int = 64
    fusion_rules_queue_size: int = 512
    birdnet_chunked_dispatch_enabled: bool = False
    birdnet_chunk_overlap_seconds: float = 2.0
    birdnet_chunk_max_retries_per_chunk: int = 1
    birdnet_chunk_min_retry_progress_seconds: float = 8.0
    birdnet_chunk_retry_on_classifier_error: bool = False
    drop_on_backpressure: bool = True
    # Which end of a full stage queue to shed. "oldest" evicts the head so the
    # freshest audio always gets processed and latency stays bounded by queue
    # depth; "newest" rejects the arriving item, which pins the pipeline at
    # max-depth staleness forever once a queue fills (observed: 24 min behind).
    fusion_backpressure_drop_policy: str = "oldest"
    # Pre-render report-window gate (0 = off). See
    # FusionConfig.report_window_localized_emission_cap for semantics.
    fusion_report_window_localized_emission_cap: int = 3
    fusion_offline_replay_mode: bool = False
    sensor_energy_threshold_multiplier: float = 0.45
    fallback_localization_confidence: float = 0.25
    reporting_window_seconds: float = 30.0
    # Scope of the omni→localized suppression check: "site" consults detections
    # from every node in the reporting window; "node" keeps the legacy per-node
    # check. Insert/upgrade paths always stay per-node keyed.
    omni_suppression_scope: str = "site"
    # Escape hatch: skip site-wide suppression when the localized detection is
    # farther than this from the omni-reporting node (0 = disabled).
    omni_suppression_max_distance_m: float = 0.0
    taxonomy_refresh_interval_seconds: float = 10.0
    retention_permanent_labels: tuple[str, ...] = ("gunshot", "explosion", "artillery", "fusillade")
    retention_long_security_confidence: float = 0.6

    cleanup_interval_seconds: float = 15.0
    sqlite_maintenance_interval_seconds: float = 3600.0
    # Snippet rows (and artifact rows) judged against the retention policy per
    # housekeeping cycle; a full pass over 30,000 snippets then takes ~16 minutes.
    retention_policy_rows_per_cycle: int = 500
    snippet_orphan_sweep_interval_seconds: float = 3600.0
    node_degraded_after_seconds: float = 15.0
    node_offline_after_seconds: float = 45.0
    # Per-node GPS position Kalman filter (1-D applied independently to each ENU axis).
    # Q: process noise (m²/frame). At ~4 ingest frames/s, 0.5 m²/frame → ~1 m²/s uncertainty
    #    growth; time constant ≈ R/Q ≈ 50 frames ≈ 12 s. Raise Q to track deliberate moves faster.
    # R: measurement noise (m²). Consumer GNSS ~5 m 1-sigma → R = 25.
    # init_p: initial variance (m²). First fix snaps to raw measurement, subsequent frames blend.
    node_position_kalman_q: float = 0.5
    # Process noise for nodes that report mobility == "stationary". These never move,
    # so Q should be ~0 to average out GNSS noise over many fixes (steady-state gain
    # collapses toward 0). The default mobile Q (0.5) lets the estimate chase ~5-10 m
    # 2-D GPS noise, which corrupts inter-node geometry.
    node_position_kalman_q_stationary: float = 0.001
    node_position_kalman_r: float = 25.0
    node_position_kalman_init_p: float = 100.0
    # Per-axis GNSS jump gate (m). Once a node's position estimate is initialized, a raw
    # fix that deviates by more than this on any ENU axis is treated as an outlier and
    # skipped, so a single bad 2-D fix cannot yank a stationary node's position.
    node_position_gps_gate_m: float = 5.0
    # Stationary GPS KDE.  Reservoir sampling retains a representative long-term
    # distribution without persisting a per-fix location history.
    node_position_kde_bandwidth_m: float = 2.5
    node_position_kde_reservoir_capacity: int = 2048
    node_position_kde_warmup_fixes: int = 30
    node_position_kde_recompute_seconds: float = 30.0
    node_position_kde_checkpoint_seconds: float = 60.0
    node_position_kde_acceptance_radius_m: float = 100.0
    # Consecutive acceptance-radius rejections after which the estimate itself is
    # treated as wrong and rebuilt from live fixes. Without this, an estimate that
    # is wrong (node relocated, or state restored against a different site origin)
    # rejects every correct fix as an outlier and can never recover. At one sample
    # per second (below) this is a minute of sustained disagreement — longer than
    # a multipath burst, far shorter than never.
    node_position_kde_rejection_streak_reset: int = 60
    # Every audio frame repeats the node's current fix, so the filter takes one
    # sample per this interval. GPS receivers solve about once a second.
    node_position_kde_sample_interval_seconds: float = 1.0
    # How many samples the filter remembers. A move inside the acceptance radius
    # shows once new fixes outnumber old ones, after ln(2) x cap x interval:
    # 4096 -> about 47 min, i.e. within the hour. Larger averages GPS wander
    # longer but registers a move later. Floored at the reservoir capacity.
    node_position_kde_sample_count_cap: int = 4096
    # Altitude handling for nodes that have NEVER produced a 3D fix but report a
    # GGA altitude under a 2D fix (receivers emit one regardless). "site_origin"
    # (default) pins ENU z to the site datum (0.0) until a real 3D fix arrives;
    # "raw" restores the legacy passthrough of the unmeasured altitude.
    gps_2d_altitude_mode: str = "site_origin"
    # Local position stamped onto binary-ingest frames from legacy firmware that
    # reports neither position_geo nor position_m (pre static-fallback-geo
    # descriptor builds). Lets those nodes register instead of 400-ing on every
    # frame. Set MINIMAPPR_LEGACY_INGEST_FALLBACK_POSITION_M="" to disable.
    legacy_ingest_fallback_position_m: tuple[float, float, float] | None = (0.0, 0.0, 0.0)
    event_stale_seconds: float = 30.0
    retention_ephemeral_seconds: int = 900
    retention_short_seconds: int = 86_400
    # Housekeeping drops detection/observation/ping/artifact rows of each tier at
    # its key's age (cleanup_service): ephemeral (zone-suppressed) and experiment
    # rows early, short rows at retention_detection_metadata_seconds. The long
    # tier (high-confidence security) must outlive short rows, so its default
    # equals the metadata age and validation rejects a shorter one.
    retention_long_seconds: int = 63_072_000
    retention_experiment_seconds: int = 21_600
    retention_bit_reports_seconds: int = 604_800
    # Outage records and daily audio-loss totals (small rows); -1 keeps them.
    retention_audio_outages_seconds: int = 7_776_000
    # Which calls were stored or moved, for lists of calls being read page by page
    # (storage/detection_list_changes.py): at most this long and this many.
    retention_detection_list_changes_seconds: int = (
        storage_limit_defaults.DEFAULT_DETECTION_LIST_CHANGES_RETENTION_SECONDS
    )
    detection_list_changes_kept: int = storage_limit_defaults.DEFAULT_DETECTION_LIST_CHANGES_KEPT
    # What the database's write-ahead log is cut back to after it had to grow; -1 never cuts it.
    sqlite_journal_size_limit_bytes: int = storage_limit_defaults.DEFAULT_SQLITE_JOURNAL_SIZE_LIMIT_BYTES
    # How far ahead of the server's clock a node may stamp a call that the review queue still lists.
    review_queue_clock_tolerance_seconds: float = DEFAULT_REVIEW_QUEUE_CLOCK_TOLERANCE_SECONDS
    # Analysis requests that read at the same time; long ones never use the last connection.
    analytics_read_connections: int = storage_limit_defaults.DEFAULT_ANALYTICS_READ_CONNECTIONS
    # A period with no more calls than this is read quickly and may use the last connection.
    analytics_light_request_calls: int = storage_limit_defaults.DEFAULT_ANALYTICS_LIGHT_REQUEST_CALLS
    # Calls whose time changed across the place where a paged list stands; more, and it is begun again.
    calls_named_in_a_page_cursor: int = storage_limit_defaults.DEFAULT_CALLS_NAMED_IN_A_PAGE_CURSOR
    retention_pings_seconds: int = 86_400
    retention_track_updates_seconds: int = 604_800
    retention_alerts_seconds: int = 2_592_000
    retention_environment_seconds: int = 604_800
    retention_dropped_tracks_seconds: int = 604_800
    federation_enabled: bool = False
    federation_server_id: str = "srv-local"
    federation_peers_config_path: Path = Path("data/federation_peers.json")
    federation_peers: tuple[FederationPeerConfig, ...] = ()
    federation_publish_interval_seconds: float = 1.0
    federation_heartbeat_interval_seconds: float = 2.0
    federation_link_timeout_seconds: float = 8.0
    federation_request_timeout_seconds: float = 2.5
    federation_track_ttl_seconds: float = 20.0
    federation_deconflict_mahalanobis_gate: float = 4.5
    federation_tqi_hysteresis: float = 0.05
    federation_deconflict_use_3d: bool = False
    federation_auth_token: str = ""
    # Home Assistant integration. Only `hass_enabled` + `hass_mqtt_host` are ever
    # required; everything below has a working default. `hass_base_url`/`hass_token`
    # are for the not-yet-implemented inbound enrichment client, NOT the MQTT bridge.
    hass_enabled: bool = False
    hass_base_url: str = ""
    hass_token: str = ""
    hass_mqtt_host: str = ""
    hass_mqtt_port: int = 1883
    hass_mqtt_username: str = ""
    hass_mqtt_password: str = ""
    hass_mqtt_client_id: str = "minimappr"
    hass_mqtt_keepalive_seconds: int = 60
    hass_mqtt_tls_enabled: bool = False
    hass_mqtt_tls_insecure: bool = False
    hass_discovery_prefix: str = "homeassistant"
    hass_base_topic: str = "minimappr"
    hass_device_id: str = "minimappr"
    hass_device_name: str = "MinimapPR"
    # Floor of 1.0s enforced in validation: each cycle runs ZoneMatcher.compute_occupancy,
    # which is O(zones x tracks) with a point-in-polygon test per pair.
    hass_publish_interval_seconds: float = 5.0
    hass_publish_min_interval_seconds: float = 1.0
    hass_reconcile_interval_seconds: float = 60.0
    hass_queue_size: int = 2000
    hass_reconnect_backoff_initial_seconds: float = 1.0
    hass_reconnect_backoff_max_seconds: float = 60.0
    hass_detection_off_delay_seconds: int = 30
    # Matched against a detection's label AND its label_category, so the default
    # (the closed taxonomy category set) always yields populated sensors while an
    # operator can add specific labels like "gunshot".
    hass_detection_classes: tuple[str, ...] = ("security", "human", "vehicle", "wildlife")
    hass_track_slot_count: int = 8
    hass_zone_spl_window_seconds: float = 60.0
    hass_discovery_ledger_path: Path = Path("data/hass_discovery_ledger.json")
    hass_publish_zone_occupancy: bool = True
    hass_publish_zone_spl: bool = True
    hass_publish_detection_classes: bool = True
    hass_publish_node_status: bool = True
    hass_publish_system_health: bool = True
    hass_publish_events: bool = True
    # Off by default: device_tracker slots consume HA entity-registry rows forever,
    # so an operator opts in rather than discovering 8 unwanted trackers.
    hass_publish_track_slots: bool = False

    # Effector subsystem kill-switch only — the real gate is the `effectors` DB
    # table being empty. Defaults True so UI-driven onboarding needs no config edit.
    effectors_enabled: bool = True
    effector_snapshot_dir: Path = Path("data/effector_snapshots")
    effector_slew_dwell_seconds: float = 10.0
    effector_min_slew_interval_seconds: float = 3.0
    effector_status_poll_interval_seconds: float = 5.0
    # How long automatic aiming leaves a camera alone after someone moved it by hand.
    effector_manual_hold_seconds: float = 120.0
    # Automatic aiming: see ``core/effectors/automatic_aim.py``.
    effector_aim_max_target_age_seconds: float = 20.0
    effector_aim_bearing_only_max_node_distance_m: float = 3.0
    # A person's Follow: see ``core/effectors/follow_session.py``.
    effector_follow_reaim_interval_seconds: float = 4.0
    effector_follow_time_limit_seconds: float = 300.0
    effector_follow_minimum_turn_degrees: float = 2.0

    # BLE-device-as-track subsystem. A background loop periodically trilaterates
    # BLE observations and feeds a dedicated TrackManager so BLE devices show up
    # as first-class tracks. Gating knobs default looser than the acoustic
    # associator because RSSI positions are coarse and jittery.
    ble_tracking_enabled: bool = True
    ble_tracking_period_s: float = 2.0
    ble_track_association_distance_m: float = 12.0
    ble_track_max_gate_m: float = 40.0

    # --- localization overhaul --- meanings and defaults: core/localization_overhaul_config.py.
    # Forwarded to the Rust sidecar as MINIMAPPR_<KEY> (ingest_sidecar_runtime.py).
    localization_max_solve_sensors: int = overhaul_defaults.DEFAULT_LOCALIZATION_MAX_SOLVE_SENSORS
    localization_min_pair_baseline_m: float = overhaul_defaults.DEFAULT_LOCALIZATION_MIN_PAIR_BASELINE_M
    localization_cross_node_max_timeline_residual_seconds: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_CROSS_NODE_MAX_TIMELINE_RESIDUAL_SECONDS
    )
    localization_timeline_residual_window_frames: int = (
        overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_RESIDUAL_WINDOW_FRAMES
    )
    localization_timeline_residual_percentile: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_RESIDUAL_PERCENTILE
    )
    localization_timeline_residual_over_limit_clear_ratio: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_RESIDUAL_OVER_LIMIT_CLEAR_RATIO
    )
    localization_clock_class_uncertainty_seconds: dict = field(
        default_factory=overhaul_defaults.default_localization_clock_class_uncertainty_seconds
    )
    localization_clock_unknown_uncertainty_seconds: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_CLOCK_UNKNOWN_UNCERTAINTY_SECONDS
    )
    localization_timestamp_step_threshold_seconds: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_TIMESTAMP_STEP_THRESHOLD_SECONDS
    )
    localization_timestamp_step_recovery_holdoff_seconds: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_TIMESTAMP_STEP_RECOVERY_HOLDOFF_SECONDS
    )
    localization_clock_pair_weighting_enabled: bool = (
        overhaul_defaults.DEFAULT_LOCALIZATION_CLOCK_PAIR_WEIGHTING_ENABLED
    )
    localization_timeline_step_reanchor_enabled: bool = (
        overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_STEP_REANCHOR_ENABLED
    )
    localization_timestamp_step_confirm_frames: int = (
        overhaul_defaults.DEFAULT_LOCALIZATION_TIMESTAMP_STEP_CONFIRM_FRAMES
    )
    localization_late_frame_reanchor_stale_seconds: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_LATE_FRAME_REANCHOR_STALE_SECONDS
    )
    localization_timeline_drift_slew_fraction: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_DRIFT_SLEW_FRACTION
    )
    localization_timeline_rate_fit_enabled: bool = overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_RATE_FIT_ENABLED
    localization_trigger_noise_floor_relative_enabled: bool = (
        overhaul_defaults.DEFAULT_LOCALIZATION_TRIGGER_NOISE_FLOOR_RELATIVE_ENABLED
    )
    localization_trigger_noise_floor_relative_db: float = overhaul_defaults.DEFAULT_NOISE_FLOOR_RELATIVE_TRIGGER_SNR_DB
    localization_trigger_short_block_excess_enabled: bool = False
    localization_trigger_short_block_seconds: float = overhaul_defaults.DEFAULT_TRIGGER_SHORT_BLOCK_SECONDS
    # Sidecar twins of trigger_noise_floor_median_channel_level_enabled and
    # trigger_cross_channel_similarity_enabled.
    localization_trigger_median_channel_level_enabled: bool = True
    localization_trigger_cross_channel_similarity_enabled: bool = True
    localization_solver_floor_relative_db: float = overhaul_defaults.DEFAULT_LOCALIZATION_SOLVER_FLOOR_RELATIVE_DB
    localization_sensor_registry_stale_seconds: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_SENSOR_REGISTRY_STALE_SECONDS
    )
    localization_coverage_delivery_margin_seconds: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_COVERAGE_DELIVERY_MARGIN_SECONDS
    )
    localization_event_span_clock_margin_sigma: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_EVENT_SPAN_CLOCK_MARGIN_SIGMA
    )
    localization_event_span_max_cross_node_lag_seconds: float = (
        overhaul_defaults.DEFAULT_LOCALIZATION_EVENT_SPAN_MAX_CROSS_NODE_LAG_SECONDS
    )
    localization_coverage_max_pending_per_buffer: int = (
        overhaul_defaults.DEFAULT_LOCALIZATION_COVERAGE_MAX_PENDING_PER_BUFFER
    )
    # Python-only.
    sidecar_geometry_push_estimate_move_threshold_m: float = (
        overhaul_defaults.DEFAULT_SIDECAR_GEOMETRY_PUSH_ESTIMATE_MOVE_THRESHOLD_M
    )
    sidecar_geometry_reconcile_interval_seconds: float = (
        overhaul_defaults.DEFAULT_SIDECAR_GEOMETRY_RECONCILE_INTERVAL_SECONDS
    )
    localized_handoff_duplicate_merge_max_separation_m: float = (
        overhaul_defaults.DEFAULT_LOCALIZED_HANDOFF_DUPLICATE_MERGE_MAX_SEPARATION_M
    )
    omni_audio_bearing_min_localization_confidence: float = (
        overhaul_defaults.DEFAULT_OMNI_AUDIO_BEARING_MIN_LOCALIZATION_CONFIDENCE
    )
    tracking_mode_by_category: dict = field(default_factory=overhaul_defaults.default_tracking_mode_by_category)
    position_observation_queue_max_items: int = overhaul_defaults.DEFAULT_POSITION_OBSERVATION_QUEUE_MAX_ITEMS
    position_observation_unclassified_track_policy: str = (
        overhaul_defaults.DEFAULT_POSITION_OBSERVATION_UNCLASSIFIED_TRACK_POLICY
    )
    position_observation_solve_ledger_max_entries: int = DEFAULT_POSITION_OBSERVATION_SOLVE_LEDGER_MAX_ENTRIES
    position_observation_solve_id_memory_max_entries: int = DEFAULT_POSITION_OBSERVATION_SOLVE_ID_MEMORY_MAX_ENTRIES
    position_observation_held_fix_max_wait_seconds: float = DEFAULT_POSITION_OBSERVATION_HELD_FIX_MAX_WAIT_SECONDS
    position_observation_event_solve_hold_enabled: bool = DEFAULT_POSITION_OBSERVATION_EVENT_SOLVE_HOLD_ENABLED
    # Per-category fix-pair association gate (core/track_association_gate_floor.py, M9).
    association_fix_pair_gate_enabled: bool = DEFAULT_ASSOCIATION_FIX_PAIR_GATE_ENABLED
    association_fix_pair_gate_by_category: dict = field(default_factory=default_association_fix_pair_gate_by_category)
    point_network_clip_classification_enabled: bool = (
        overhaul_defaults.DEFAULT_POINT_NETWORK_CLIP_CLASSIFICATION_ENABLED
    )
    # --- end localization overhaul ---
    # --- use-case plan 0A: detector families, event clips, score pooling ---
    # Meanings and defaults: core/detector_family_settings.py (all off / today's
    # behaviour). Forwarded to the Rust sidecar as MINIMAPPR_<KEY>.
    localization_detector_family_policies: dict = field(
        default_factory=detector_family_defaults.default_localization_detector_family_policies
    )
    localization_impulse_family_enabled: bool = detector_family_defaults.DEFAULT_LOCALIZATION_IMPULSE_FAMILY_ENABLED
    localization_sustained_narrowband_family_enabled: bool = (
        detector_family_defaults.DEFAULT_LOCALIZATION_SUSTAINED_NARROWBAND_FAMILY_ENABLED
    )
    localization_continuous_source_cadence_enabled: bool = (
        detector_family_defaults.DEFAULT_LOCALIZATION_CONTINUOUS_SOURCE_CADENCE_ENABLED
    )
    classifier_event_clip_enabled: bool = detector_family_defaults.DEFAULT_CLASSIFIER_EVENT_CLIP_ENABLED
    classifier_event_clip_seconds: float = detector_family_defaults.DEFAULT_CLASSIFIER_EVENT_CLIP_SECONDS
    classifier_event_clip_pre_onset_seconds: float = (
        detector_family_defaults.DEFAULT_CLASSIFIER_EVENT_CLIP_PRE_ONSET_SECONDS
    )
    classifier_event_clip_min_interval_seconds: float = (
        detector_family_defaults.DEFAULT_CLASSIFIER_EVENT_CLIP_MIN_INTERVAL_SECONDS
    )
    classifier_score_pooling: str = detector_family_defaults.DEFAULT_CLASSIFIER_SCORE_POOLING.value
    localization_recent_event_solve_ledger_max_entries: int = (
        detector_family_defaults.DEFAULT_LOCALIZATION_RECENT_EVENT_SOLVE_LEDGER_MAX_ENTRIES
    )
    # --- end use-case plan 0A ---
    # --- use-case plan 3E: continuous-source classifier clips, drone-head short-clip rule ---
    # Meanings and defaults: core/continuous_classifier_clip_settings.py.
    classifier_continuous_clip_enabled: bool = (
        continuous_classifier_clip_defaults.DEFAULT_CLASSIFIER_CONTINUOUS_CLIP_ENABLED
    )
    classifier_continuous_clip_min_interval_seconds: float = (
        continuous_classifier_clip_defaults.DEFAULT_CLASSIFIER_CONTINUOUS_CLIP_MIN_INTERVAL_SECONDS
    )
    drone_head_min_winning_frame_count: int = (
        continuous_classifier_clip_defaults.DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT
    )
    # --- end use-case plan 3E ---
    # --- use-case Wave 2 integration (plans 2E/2F) ---
    # Meanings and defaults: core/faint_continuous_detection_settings.py.
    omni_scan_noise_floor_relative_enabled: bool = (
        faint_continuous_defaults.DEFAULT_OMNI_SCAN_NOISE_FLOOR_RELATIVE_ENABLED
    )
    omni_scan_relative_db: float = faint_continuous_defaults.DEFAULT_OMNI_SCAN_RELATIVE_DB
    multi_node_bearing_propagation_margin_seconds: float = (
        faint_continuous_defaults.DEFAULT_MULTI_NODE_BEARING_PROPAGATION_MARGIN_SECONDS
    )
    multi_node_bearing_maximum_propagation_window_seconds: float = (
        faint_continuous_defaults.DEFAULT_MULTI_NODE_BEARING_MAXIMUM_PROPAGATION_WINDOW_SECONDS
    )
    multi_node_bearing_assumed_source_speed_std_mps: float = (
        faint_continuous_defaults.DEFAULT_MULTI_NODE_BEARING_ASSUMED_SOURCE_SPEED_STD_MPS
    )
    multi_node_bearing_maximum_emission_spread_seconds: float = (
        faint_continuous_defaults.DEFAULT_MULTI_NODE_BEARING_MAXIMUM_EMISSION_SPREAD_SECONDS
    )
    dsp_stream_inactivity_evict_seconds: int = faint_continuous_defaults.DEFAULT_DSP_STREAM_INACTIVITY_EVICT_SECONDS
    # --- end use-case Wave 2 integration ---
    # --- use-case plan 0B: fast-target tracking + live track publishing ---
    # Meanings and defaults: core/fast_target_tracking_settings.py (all off /
    # today's behaviour). Tracking runs in Python on both ingest paths.
    tracking_two_point_velocity_initialization_enabled: bool = (
        fast_target_tracking_defaults.DEFAULT_TRACKING_TWO_POINT_VELOCITY_INITIALIZATION_ENABLED
    )
    tracking_aerial_category_enabled: bool = fast_target_tracking_defaults.DEFAULT_TRACKING_AERIAL_CATEGORY_ENABLED
    track_stale_seconds_aerial: float = fast_target_tracking_defaults.DEFAULT_TRACK_STALE_SECONDS_AERIAL
    kalman_process_noise_aerial: float = fast_target_tracking_defaults.DEFAULT_KALMAN_PROCESS_NOISE_AERIAL
    tracking_speed_aware_association_gate_enabled: bool = (
        fast_target_tracking_defaults.DEFAULT_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_ENABLED
    )
    tracking_speed_aware_association_gate_scale: float = (
        fast_target_tracking_defaults.DEFAULT_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_SCALE
    )
    live_track_publishing_enabled: bool = fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_PUBLISHING_ENABLED
    live_track_provisional_tracks_visible_enabled: bool = (
        fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_PROVISIONAL_TRACKS_VISIBLE_ENABLED
    )
    # --- end use-case plan 0B ---
    # --- use-case Wave 3 integration (3A publisher tuning, 3D birth-pairing bounds) ---
    tracking_two_point_velocity_initialization_max_birth_speed_mps: float = (
        fast_target_tracking_defaults.DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_BIRTH_SPEED_MPS
    )
    tracking_two_point_velocity_initialization_max_pairing_seconds: float = (
        fast_target_tracking_defaults.DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_PAIRING_SECONDS
    )
    live_track_publish_min_interval_seconds: float = fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_PUBLISH_MIN_INTERVAL_SECONDS
    live_track_stale_after_seconds: float = fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_STALE_AFTER_SECONDS
    live_track_removal_sweep_interval_seconds: float = fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_REMOVAL_SWEEP_INTERVAL_SECONDS
    live_track_publish_queue_max_items: int = fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_PUBLISH_QUEUE_MAX_ITEMS
    # --- end use-case Wave 3 integration ---
    # --- use-case Wave 4 (front-end fidelity), all off until gated ---
    # Meanings and defaults: core/front_end_fidelity_settings.py.
    classifier_render_f32le_enabled: bool = front_end_fidelity_defaults.DEFAULT_CLASSIFIER_RENDER_F32LE_ENABLED
    raw_audio_frame_pcm24le_enabled: bool = front_end_fidelity_defaults.DEFAULT_RAW_AUDIO_FRAME_PCM24LE_ENABLED
    localization_clock_measured_residual_uncertainty_enabled: bool = (
        front_end_fidelity_defaults.DEFAULT_LOCALIZATION_CLOCK_MEASURED_RESIDUAL_UNCERTAINTY_ENABLED
    )
    shared_sound_speed_enabled: bool = front_end_fidelity_defaults.DEFAULT_SHARED_SOUND_SPEED_ENABLED
    reported_position_fix_enabled: bool = front_end_fidelity_defaults.DEFAULT_REPORTED_POSITION_FIX_ENABLED
    position_fix_gps_uere_m: float = front_end_fidelity_defaults.DEFAULT_POSITION_FIX_GPS_UERE_M
    position_fix_stationary_std_floor_m: float = (
        front_end_fidelity_defaults.DEFAULT_POSITION_FIX_STATIONARY_STD_FLOOR_M
    )
    position_fix_kde_admission_max_sigma_m: float = (
        front_end_fidelity_defaults.DEFAULT_POSITION_FIX_KDE_ADMISSION_MAX_SIGMA_M
    )
    # --- end use-case Wave 4 ---
    # --- per-channel solve participation --- meanings: core/sensor_participation_settings.py.
    localization_sensor_own_floor_gate_enabled: bool = (
        sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_OWN_FLOOR_GATE_ENABLED
    )
    localization_sensor_event_snr_db: float = sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_EVENT_SNR_DB
    localization_sensor_noise_fluctuation_multiplier: float = (
        sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_NOISE_FLUCTUATION_MULTIPLIER
    )
    localization_sensor_event_block_seconds: float = (
        sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_EVENT_BLOCK_SECONDS
    )
    localization_sensor_event_anchor_radius_blocks: int = (
        sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_EVENT_ANCHOR_RADIUS_BLOCKS
    )
    localization_sensor_noise_floor_rise_seconds: float = (
        sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_RISE_SECONDS
    )
    localization_sensor_noise_floor_fall_seconds: float = (
        sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_FALL_SECONDS
    )
    localization_sensor_noise_floor_warmup_seconds: float = (
        sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_WARMUP_SECONDS
    )
    localization_sensor_noise_floor_minimum_rms: float = (
        sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_NOISE_FLOOR_MINIMUM_RMS
    )
    localization_sensor_clipping_full_scale_fraction: float = (
        sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_CLIPPING_FULL_SCALE_FRACTION
    )
    localization_sensor_clipping_sample_fraction: float = (
        sensor_participation_defaults.DEFAULT_LOCALIZATION_SENSOR_CLIPPING_SAMPLE_FRACTION
    )
    # --- end per-channel solve participation ---
    # --- detection health in the fusion status --- meanings: core/detection_progress_settings.py.
    detection_health_quiet_seconds: float = detection_progress_defaults.DEFAULT_DETECTION_HEALTH_QUIET_SECONDS
    detection_health_stall_seconds: float = detection_progress_defaults.DEFAULT_DETECTION_HEALTH_STALL_SECONDS
    detection_health_failure_run_items: int = detection_progress_defaults.DEFAULT_DETECTION_HEALTH_FAILURE_RUN_ITEMS
    # --- end detection health ---
    # --- three-point-node height-constrained solve --- meanings: core/height_constrained_localization_settings.py.
    localization_height_constrained_enabled: bool = height_constrained_defaults.DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_ENABLED
    localization_height_constrained_source_z_min_m: float = (
        height_constrained_defaults.DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_SOURCE_Z_MIN_M
    )
    localization_height_constrained_source_z_max_m: float = (
        height_constrained_defaults.DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_SOURCE_Z_MAX_M
    )
    localization_height_constrained_max_radial_std_fraction: float = (
        height_constrained_defaults.DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_MAX_RADIAL_STD_FRACTION
    )
    localization_height_constrained_max_bearing_std_deg: float = (
        height_constrained_defaults.DEFAULT_LOCALIZATION_HEIGHT_CONSTRAINED_MAX_BEARING_STD_DEG
    )

    # --- recording objects contract (C1) --- meanings: core/object_recording_config.py.
    # Env/PATCH/flat-config wiring is generated from the specs there
    # (core/recording_objects_settings_registry.py).
    object_recording_max_duration_seconds: float = (
        object_recording_defaults.DEFAULT_OBJECT_RECORDING_MAX_DURATION_SECONDS
    )
    object_recording_raw_write_through_enabled: bool = (
        object_recording_defaults.DEFAULT_OBJECT_RECORDING_RAW_WRITE_THROUGH_ENABLED
    )
    object_recording_raw_root_dir: Path = object_recording_defaults.DEFAULT_OBJECT_RECORDING_RAW_ROOT_DIR
    object_recording_raw_retention_days: float = object_recording_defaults.DEFAULT_OBJECT_RECORDING_RAW_RETENTION_DAYS
    object_recording_rendered_retention_days: float = (
        object_recording_defaults.DEFAULT_OBJECT_RECORDING_RENDERED_RETENTION_DAYS
    )
    calibration_bundle_retention_days: float = object_recording_defaults.DEFAULT_CALIBRATION_BUNDLE_RETENTION_DAYS
    object_extraction_stft_size: int = object_recording_defaults.DEFAULT_OBJECT_EXTRACTION_STFT_SIZE
    object_extraction_stft_hop: int = object_recording_defaults.DEFAULT_OBJECT_EXTRACTION_STFT_HOP
    object_extraction_diagonal_loading: float = object_recording_defaults.DEFAULT_OBJECT_EXTRACTION_DIAGONAL_LOADING
    object_extraction_leak_robust_enabled: bool = (
        object_recording_defaults.DEFAULT_OBJECT_EXTRACTION_LEAK_ROBUST_ENABLED
    )
    object_extraction_leak_robust_diagonal_loading: float = (
        object_recording_defaults.DEFAULT_OBJECT_EXTRACTION_LEAK_ROBUST_DIAGONAL_LOADING
    )
    object_extraction_max_nulls: int = object_recording_defaults.DEFAULT_OBJECT_EXTRACTION_MAX_NULLS
    object_extraction_postfilter_floor_db: float = (
        object_recording_defaults.DEFAULT_OBJECT_EXTRACTION_POSTFILTER_FLOOR_DB
    )
    object_extraction_activity_fade_ms: float = object_recording_defaults.DEFAULT_OBJECT_EXTRACTION_ACTIVITY_FADE_MS
    object_recording_single_node_nominal_distance_m: float = (
        object_recording_defaults.DEFAULT_OBJECT_RECORDING_SINGLE_NODE_NOMINAL_DISTANCE_M
    )
    object_mixdown_common_gain_db: float = object_recording_defaults.DEFAULT_OBJECT_MIXDOWN_COMMON_GAIN_DB
    object_mixdown_dither_enabled: bool = object_recording_defaults.DEFAULT_OBJECT_MIXDOWN_DITHER_ENABLED
    object_mixdown_target_loudness_lufs: float = (
        object_recording_defaults.DEFAULT_OBJECT_MIXDOWN_TARGET_LOUDNESS_LUFS
    )
    object_recording_export_formats: str = object_recording_defaults.DEFAULT_OBJECT_RECORDING_EXPORT_FORMATS
    object_render_backend: str = object_recording_defaults.DEFAULT_OBJECT_RENDER_BACKEND
    object_recording_trajectory_source: str = object_recording_defaults.DEFAULT_OBJECT_RECORDING_TRAJECTORY_SOURCE
    # --- end recording objects contract ---
    # --- source trajectory contract (C2) --- meanings: core/source_trajectory_config.py.
    trajectory_recording_enabled: bool = source_trajectory_defaults.DEFAULT_TRAJECTORY_RECORDING_ENABLED
    trajectory_recording_flush_interval_seconds: float = (
        source_trajectory_defaults.DEFAULT_TRAJECTORY_RECORDING_FLUSH_INTERVAL_SECONDS
    )
    trajectory_recording_max_buffered_points: int = (
        source_trajectory_defaults.DEFAULT_TRAJECTORY_RECORDING_MAX_BUFFERED_POINTS
    )
    trajectory_retention_seconds: float = source_trajectory_defaults.DEFAULT_TRAJECTORY_RETENTION_SECONDS
    track_activity_merge_gap_seconds: float = source_trajectory_defaults.DEFAULT_TRACK_ACTIVITY_MERGE_GAP_SECONDS
    # --- end source trajectory contract ---
    # --- speech contract (C3) --- meanings: core/speech_config.py (stt_enabled gates all of it).
    speech_vad_scanner_enabled: bool = speech_defaults.DEFAULT_SPEECH_VAD_SCANNER_ENABLED
    speech_vad_model_path: Path = speech_defaults.DEFAULT_SPEECH_VAD_MODEL_PATH
    speech_vad_poll_interval_seconds: float = speech_defaults.DEFAULT_SPEECH_VAD_POLL_INTERVAL_SECONDS
    speech_vad_threshold: float = speech_defaults.DEFAULT_SPEECH_VAD_THRESHOLD
    speech_vad_min_utterance_ms: float = speech_defaults.DEFAULT_SPEECH_VAD_MIN_UTTERANCE_MS
    speech_vad_max_utterance_ms: float = speech_defaults.DEFAULT_SPEECH_VAD_MAX_UTTERANCE_MS
    speech_vad_pre_roll_ms: float = speech_defaults.DEFAULT_SPEECH_VAD_PRE_ROLL_MS
    speech_vad_post_roll_ms: float = speech_defaults.DEFAULT_SPEECH_VAD_POST_ROLL_MS
    speech_audio_retention_enabled: bool = speech_defaults.DEFAULT_SPEECH_AUDIO_RETENTION_ENABLED
    speech_audio_retention_seconds: float = speech_defaults.DEFAULT_SPEECH_AUDIO_RETENTION_SECONDS
    speech_capture_policy: str = speech_defaults.DEFAULT_SPEECH_CAPTURE_POLICY
    speech_capture_deny_zone_ids: str = speech_defaults.DEFAULT_SPEECH_CAPTURE_DENY_ZONE_IDS
    speech_capture_allow_zone_ids: str = speech_defaults.DEFAULT_SPEECH_CAPTURE_ALLOW_ZONE_IDS
    speech_capture_unzoned_action: str = speech_defaults.DEFAULT_SPEECH_CAPTURE_UNZONED_ACTION
    speech_capture_bearing_range_m: float = speech_defaults.DEFAULT_SPEECH_CAPTURE_BEARING_RANGE_M
    speech_capture_bearing_half_angle_deg: float = speech_defaults.DEFAULT_SPEECH_CAPTURE_BEARING_HALF_ANGLE_DEG
    speech_capture_direction_settle_seconds: float = speech_defaults.DEFAULT_SPEECH_CAPTURE_DIRECTION_SETTLE_SECONDS
    speech_extraction_method: str = speech_defaults.DEFAULT_SPEECH_EXTRACTION_METHOD
    stt_engine: str = speech_defaults.DEFAULT_STT_ENGINE
    stt_language: str = speech_defaults.DEFAULT_STT_LANGUAGE
    speech_attribution_min_overlap_fraction: float = speech_defaults.DEFAULT_SPEECH_ATTRIBUTION_MIN_OVERLAP_FRACTION
    speech_conversation_gap_seconds: float = speech_defaults.DEFAULT_SPEECH_CONVERSATION_GAP_SECONDS
    # --- end speech contract ---

    # Alert evidence. Meanings: core/evidence_clip_config.py. None: "evidence" beside ``snippet_dir``.
    evidence_clip_dir: Path | None = None
    alert_evidence_clips_per_day: int = evidence_clip_defaults.DEFAULT_ALERT_EVIDENCE_CLIPS_PER_DAY
    alert_evidence_retention_seconds: int = evidence_clip_defaults.DEFAULT_ALERT_EVIDENCE_RETENTION_SECONDS
    evidence_clip_max_pending: int = evidence_clip_defaults.DEFAULT_EVIDENCE_CLIP_MAX_PENDING
    evidence_clip_max_held_megabytes: float = evidence_clip_defaults.DEFAULT_EVIDENCE_CLIP_MAX_HELD_MEGABYTES
    evidence_clip_min_free_megabytes: float = evidence_clip_defaults.DEFAULT_EVIDENCE_CLIP_MIN_FREE_MEGABYTES
    # Meanings: core/coyote_candidate_config.py.
    coyote_candidate_min_score: float = coyote_defaults.DEFAULT_COYOTE_CANDIDATE_MIN_SCORE
    coyote_label_min_score: float = coyote_defaults.DEFAULT_COYOTE_LABEL_MIN_SCORE
    coyote_candidate_clips_per_night: int = coyote_defaults.DEFAULT_COYOTE_CANDIDATE_CLIPS_PER_NIGHT
    coyote_random_clips_per_night: int = coyote_defaults.DEFAULT_COYOTE_RANDOM_CLIPS_PER_NIGHT
    coyote_candidate_retention_seconds: int = coyote_defaults.DEFAULT_COYOTE_CANDIDATE_RETENTION_SECONDS
    coyote_candidate_day_start_hour: int = coyote_defaults.DEFAULT_COYOTE_CANDIDATE_DAY_START_HOUR
    coyote_candidate_spacing_seconds: float = coyote_defaults.DEFAULT_COYOTE_CANDIDATE_SPACING_SECONDS
    non_event_animal_min_score: float = non_event_audio_defaults.DEFAULT_NON_EVENT_ANIMAL_MIN_SCORE

    node_audio_overrides: dict = field(default_factory=dict)

    # Persisted UI-set overrides file (sparse YAML). See settings_store.py.
    config_overrides_path: Path = Path("data/config.yml")

    def __post_init__(self) -> None:
        shorten_too_long_retention(self)
        self.db_path = Path(self.db_path)
        self.snippet_dir = Path(self.snippet_dir)
        self.ingest_spool_dir = Path(self.ingest_spool_dir)
        self.retention_policy_path = Path(self.retention_policy_path)
        self.rules_config_path = Path(self.rules_config_path)
        self.taxonomy_config_path = Path(self.taxonomy_config_path)
        self.classifier_routing_config_path = Path(self.classifier_routing_config_path)
        self.audio_processing_config_path = Path(self.audio_processing_config_path)
        self.drone_head_model_path = Path(self.drone_head_model_path)
        # BirdNET+ V3.0 (Field Mode W1-birdnet-v3)
        self.birdnet_v3_model_path = Path(self.birdnet_v3_model_path)
        self.birdnet_v3_labels_path = Path(self.birdnet_v3_labels_path)
        self.birdnet_model_version = str(self.birdnet_model_version).strip()
        self.speech_audio_dir = Path(self.speech_audio_dir)
        # Beside the snippets, so moving those to a larger disk moves the evidence too.
        self.evidence_clip_dir = Path(self.evidence_clip_dir or self.snippet_dir.parent / "evidence")
        self.effector_snapshot_dir = Path(self.effector_snapshot_dir)
        self.large_artifact_dir = Path(self.large_artifact_dir)
        self.map_overlay_dir = Path(self.map_overlay_dir)
        self.federation_peers_config_path = Path(self.federation_peers_config_path)
        self.hass_discovery_ledger_path = Path(self.hass_discovery_ledger_path)
        self.config_overrides_path = Path(self.config_overrides_path)

        self.coordinate_mode = self.coordinate_mode.strip().lower()
        if self.coordinate_mode not in {"flat", "geodetic"}:
            raise ValueError("MINIMAPPR_COORDINATE_MODE must be 'flat' or 'geodetic'")
        self.classification_audio_source = self.classification_audio_source.strip().lower() or "beamformed"
        if self.classification_audio_source not in {"beamformed", "omni", "nearest_node_omni"}:
            raise ValueError(
                "MINIMAPPR_CLASSIFICATION_AUDIO_SOURCE must be one of "
                "beamformed/omni/nearest_node_omni"
            )
        if not (0.0 <= self.min_localization_confidence <= 1.0):
            raise ValueError("MINIMAPPR_MIN_LOCALIZATION_CONFIDENCE must be in [0,1]")
        self.process_role = self.process_role.strip().lower() or "combined"
        self.log_level = self.log_level.strip().upper()
        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("MINIMAPPR_LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR or CRITICAL")
        if self.log_file_max_bytes < 1 or self.log_file_backup_count < 1:
            # Zero of either would switch rotation off and let the file grow without limit.
            raise ValueError("MINIMAPPR_LOG_FILE_MAX_BYTES and MINIMAPPR_LOG_FILE_BACKUP_COUNT must be >= 1")
        if self.log_queue_capacity_lines < 1:
            raise ValueError("MINIMAPPR_LOG_QUEUE_CAPACITY_LINES must be >= 1")
        if self.pipeline_drop_summary_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_PIPELINE_DROP_SUMMARY_INTERVAL_SECONDS must be > 0")
        if self.process_role not in {"combined", "api", "ingest"}:
            raise ValueError("MINIMAPPR_PROCESS_ROLE must be one of combined/api/ingest")
        self.ingest_backend = self.ingest_backend.strip().lower() or "python"
        if self.ingest_backend not in {"python", "rust"}:
            raise ValueError("MINIMAPPR_INGEST_BACKEND must be one of python/rust")
        if self.ingest_port <= 0 or self.ingest_port > 65535:
            raise ValueError("MINIMAPPR_INGEST_PORT must be in [1, 65535]")
        # Upper bounds are what the Linux kernel accepts.
        for keepalive_setting, kernel_maximum in (
            ("tcp_keepalive_idle_seconds", 32_767),
            ("tcp_keepalive_probe_interval_seconds", 32_767),
            ("tcp_keepalive_probe_count", 127),
        ):
            if not 1 <= getattr(self, keepalive_setting) <= kernel_maximum:
                raise ValueError(f"MINIMAPPR_{keepalive_setting.upper()} must be in [1, {kernel_maximum}]")
        if self.shutdown_upload_wait_seconds < 1:
            raise ValueError("MINIMAPPR_SHUTDOWN_UPLOAD_WAIT_SECONDS must be >= 1")
        if self.ingest_max_concurrent < 1:
            raise ValueError("MINIMAPPR_INGEST_MAX_CONCURRENT must be >= 1")
        if self.ingest_request_timeout_seconds <= 0.0:
            raise ValueError("MINIMAPPR_INGEST_REQUEST_TIMEOUT_SECONDS must be > 0")
        if not (
            math.isfinite(self.ingest_retransmit_in_flight_wait_seconds)
            and 0.0 < self.ingest_retransmit_in_flight_wait_seconds < self.ingest_request_timeout_seconds
        ):
            raise ValueError(
                "MINIMAPPR_INGEST_RETRANSMIT_IN_FLIGHT_WAIT_SECONDS must be > 0 and below "
                "MINIMAPPR_INGEST_REQUEST_TIMEOUT_SECONDS (the wait must end before the route times out)"
            )
        for outage_setting in ("ingest_outage_min_seconds", "ingest_outage_late_audio_window_seconds"):
            if not (math.isfinite(getattr(self, outage_setting)) and getattr(self, outage_setting) > 0.0):
                raise ValueError(f"MINIMAPPR_{outage_setting.upper()} must be a finite value > 0")
        if self.ingest_outage_records_per_node_per_day < 0:
            raise ValueError("MINIMAPPR_INGEST_OUTAGE_RECORDS_PER_NODE_PER_DAY must be >= 0")
        if not math.isfinite(self.node_override_sync_interval_seconds) or self.node_override_sync_interval_seconds < 0.0:
            raise ValueError("MINIMAPPR_NODE_OVERRIDE_SYNC_INTERVAL_SECONDS must be a finite value >= 0")
        if not self.ingest_base_url:
            self.ingest_base_url = f"http://127.0.0.1:{self.ingest_port}"
        self.ingest_sidecar_port = self.ingest_port
        if self.ingest_sidecar_allow_non_tmpfs_journal is None:
            self.ingest_sidecar_allow_non_tmpfs_journal = platform.system() != "Linux"
        if self.persist_observations_on_ingest is None:
            # production favors real-time ingest and contiguous detection
            # snippets over dense raw-observation provenance at ingest time.
            # Persisting one observation row per sensor per frame amplifies DB I/O
            # and can starve HTTP ingest under sustained edge publish load.
            self.persist_observations_on_ingest = False

        if self.node_degraded_after_seconds <= 0.0:
            raise ValueError("MINIMAPPR_NODE_DEGRADED_AFTER_SECONDS must be > 0")
        if self.node_offline_after_seconds <= self.node_degraded_after_seconds:
            raise ValueError("MINIMAPPR_NODE_OFFLINE_AFTER_SECONDS must be > degraded threshold")
        if self.event_stale_seconds <= 0.0:
            raise ValueError("MINIMAPPR_EVENT_STALE_SECONDS must be > 0")
        if self.cleanup_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_CLEANUP_INTERVAL_SECONDS must be > 0")
        if self.sqlite_maintenance_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_SQLITE_MAINTENANCE_INTERVAL_SECONDS must be > 0")
        if self.retention_policy_rows_per_cycle < 1:
            raise ValueError("MINIMAPPR_RETENTION_POLICY_ROWS_PER_CYCLE must be >= 1")
        if self.snippet_orphan_sweep_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_SNIPPET_ORPHAN_SWEEP_INTERVAL_SECONDS must be > 0")
        if self.capture_final_tracks_settle_seconds < 0.0:
            raise ValueError("MINIMAPPR_CAPTURE_FINAL_TRACKS_SETTLE_SECONDS must be >= 0")
        from minimappr.spatial_audio.profiles import PROFILES

        if self.iamf_ambi_profile not in PROFILES:
            known_profiles = ", ".join(sorted(PROFILES))
            raise ValueError(
                "MINIMAPPR_IAMF_AMBI_PROFILE must be one of "
                f"{known_profiles}; got {self.iamf_ambi_profile!r}"
            )
        if self.ingest_spool_ready_ttl_seconds < 0.0:
            raise ValueError("MINIMAPPR_INGEST_SPOOL_READY_TTL_SECONDS must be >= 0")
        if self.ingest_spool_failed_ttl_seconds < 0.0:
            raise ValueError("MINIMAPPR_INGEST_SPOOL_FAILED_TTL_SECONDS must be >= 0")
        if self.ingest_spool_tmp_ttl_seconds < 0.0:
            raise ValueError("MINIMAPPR_INGEST_SPOOL_TMP_TTL_SECONDS must be >= 0")
        if self.ingest_spool_poll_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_INGEST_SPOOL_POLL_INTERVAL_SECONDS must be > 0")
        if self.ingest_spool_cleanup_interval_seconds < 0.0:
            raise ValueError("MINIMAPPR_INGEST_SPOOL_CLEANUP_INTERVAL_SECONDS must be >= 0")
        if self.ingest_spool_worker_count < 1:
            raise ValueError("MINIMAPPR_INGEST_SPOOL_WORKER_COUNT must be >= 1")
        self.fusion_backpressure_drop_policy = str(self.fusion_backpressure_drop_policy).strip().lower()
        if self.fusion_backpressure_drop_policy not in {"oldest", "newest"}:
            raise ValueError("MINIMAPPR_FUSION_BACKPRESSURE_DROP_POLICY must be 'oldest' or 'newest'")
        if not self.ingest_consumer_name.strip():
            raise ValueError("MINIMAPPR_INGEST_CONSUMER_NAME must not be blank")
        if self.process_role == "ingest" and self.ingest_backend == "rust":
            raise ValueError("MINIMAPPR_PROCESS_ROLE=ingest is only valid with MINIMAPPR_INGEST_BACKEND=python")
        if self.process_role == "api" and self.direct_ingest_enabled:
            self.direct_ingest_enabled = False
        if self.ingest_backend == "rust" and self.direct_ingest_enabled and self.process_role != "combined":
            raise ValueError("Rust ingest backend cannot run with direct Python ingest enabled in split mode")
        if self.ingest_sidecar_total_journal_budget_bytes < 0:
            raise ValueError("MINIMAPPR_SIDECAR_TOTAL_JOURNAL_BUDGET_BYTES must be >= 0")
        if self.ingest_sidecar_admission_reserve_bytes < 0:
            raise ValueError("MINIMAPPR_SIDECAR_ADMISSION_RESERVE_BYTES must be >= 0")
        if (
            self.ingest_sidecar_total_journal_budget_bytes > 0
            and self.ingest_sidecar_admission_reserve_bytes >= self.ingest_sidecar_total_journal_budget_bytes
        ):
            raise ValueError(
                "MINIMAPPR_SIDECAR_ADMISSION_RESERVE_BYTES must be smaller than "
                "MINIMAPPR_SIDECAR_TOTAL_JOURNAL_BUDGET_BYTES"
            )
        if self.ingest_sidecar_ready_timeout_seconds <= 0.0:
            raise ValueError("MINIMAPPR_SIDECAR_READY_TIMEOUT_SECONDS must be > 0")
        if self.ingest_sidecar_ready_poll_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_SIDECAR_READY_POLL_INTERVAL_SECONDS must be > 0")
        if self.ingest_sidecar_healthcheck_timeout_seconds <= 0.0:
            raise ValueError("MINIMAPPR_SIDECAR_HEALTHCHECK_TIMEOUT_SECONDS must be > 0")
        if self.min_sensors_for_2d < 2:
            raise ValueError("MINIMAPPR_MIN_SENSORS_FOR_2D must be >= 2")
        if self.min_sensors_for_3d < self.min_sensors_for_2d:
            raise ValueError("MINIMAPPR_MIN_SENSORS_FOR_3D must be >= MINIMAPPR_MIN_SENSORS_FOR_2D")
        if self.environment_reading_max_age_seconds < 0.0:
            raise ValueError("MINIMAPPR_ENVIRONMENT_READING_MAX_AGE_SECONDS must be >= 0")
        self.site_origin_source = self.site_origin_source.strip().lower() or "auto"
        if self.site_origin_source not in {"auto", "manual"}:
            raise ValueError("MINIMAPPR_SITE_ORIGIN_SOURCE must be 'auto' or 'manual'")
        if not math.isfinite(self.ingest_gain_multiplier) or self.ingest_gain_multiplier <= 0.0:
            raise ValueError("MINIMAPPR_INGEST_GAIN_MULTIPLIER must be finite and > 0")

        if self.localization_max_tau_seconds <= 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_MAX_TAU_SECONDS must be > 0")
        if self.localization_window_seconds <= 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_WINDOW_SECONDS must be > 0")
        if self.classification_window_seconds <= 0.0:
            self.classification_window_seconds = self.localization_window_seconds
        if self.classification_window_seconds < self.localization_window_seconds:
            raise ValueError(
                "MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS must be >= MINIMAPPR_LOCALIZATION_WINDOW_SECONDS"
            )
        if self.max_sensor_buffer_seconds < self.classification_window_seconds:
            raise ValueError(
                "MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS must be >= MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS"
            )
        self.localization_algorithm = self.localization_algorithm.strip().lower()
        if self.localization_algorithm not in {"gcc_phat", "music", "esprit"}:
            # Names the file because a value saved there beats the variable: fixing only the latter changes nothing.
            raise ValueError(
                f"localization_algorithm (MINIMAPPR_LOCALIZATION_ALGORITHM) is {self.localization_algorithm!r}; "
                "it must be one of gcc_phat/music/esprit (srp_phat was removed: use gcc_phat). "
                f"A value saved in the overrides file {self.config_overrides_path} beats the environment variable, "
                "so change or delete localization_algorithm there too."
            )
        self.localization_strategy = self.localization_strategy.strip().lower()
        if self.localization_strategy not in {"fixed", "geometry_aware", "cascade"}:
            raise ValueError("MINIMAPPR_LOCALIZATION_STRATEGY must be fixed, geometry_aware, or cascade")
        if self.localization_band_min_hz < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_BAND_MIN_HZ must be >= 0")
        if self.localization_band_max_hz < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_BAND_MAX_HZ must be >= 0")
        if self.localization_band_max_hz > 0.0 and self.localization_band_max_hz <= self.localization_band_min_hz:
            raise ValueError("MINIMAPPR_LOCALIZATION_BAND_MAX_HZ must be > MIN when enabled")
        if self.localization_cross_node_band_max_hz < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_CROSS_NODE_BAND_MAX_HZ must be >= 0")
        if 0.0 < self.localization_cross_node_band_max_hz <= self.localization_band_min_hz:
            raise ValueError("MINIMAPPR_LOCALIZATION_CROSS_NODE_BAND_MAX_HZ must be > MIN when set")
        if not 0.0 <= self.localization_cross_node_window_taper_fraction <= 1.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_CROSS_NODE_WINDOW_TAPER_FRACTION must be in [0, 1]")
        if not 0.0 <= self.localization_intra_array_window_taper_fraction <= 1.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_INTRA_ARRAY_WINDOW_TAPER_FRACTION must be in [0, 1]")
        if not 0.0 < self.localization_cross_node_phat_beta <= 1.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_CROSS_NODE_PHAT_BETA must be in (0, 1]")
        if not 0.0 < self.localization_intra_array_phat_beta <= 1.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_INTRA_ARRAY_PHAT_BETA must be in (0, 1]")
        if self.localization_planar_half_space not in PLANAR_HALF_SPACE_VALUES:
            raise ValueError("MINIMAPPR_LOCALIZATION_PLANAR_HALF_SPACE must be upper, lower or none")
        if self.localization_polarity_check_decisive_lobe_ratio <= 1.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_POLARITY_CHECK_DECISIVE_LOBE_RATIO must be > 1")
        if self.localization_polarity_check_min_decisive_pairs < 1:
            raise ValueError("MINIMAPPR_LOCALIZATION_POLARITY_CHECK_MIN_DECISIVE_PAIRS must be >= 1")
        if not 0.5 < self.localization_polarity_check_inverted_fraction <= 1.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_POLARITY_CHECK_INVERTED_FRACTION must be in (0.5, 1]")
        if self.localization_srp_grid_resolution_m <= 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_SRP_GRID_RESOLUTION_M must be > 0")
        if self.localization_search_padding_m <= 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_SEARCH_PADDING_M must be > 0")
        if self.localization_far_field_default_range_m <= 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_FAR_FIELD_DEFAULT_RANGE_M must be > 0")
        # Phase 2 envelope cross-validation: the range knobs must form a coherent
        # ladder default ≤ far-field-max ≤ sanity-gate, and the covariance ceiling
        # and range-proportional caps must be physical.
        if self.localization_far_field_max_range_m < self.localization_far_field_default_range_m:
            raise ValueError(
                "MINIMAPPR_LOCALIZATION_FAR_FIELD_MAX_RANGE_M must be >= FAR_FIELD_DEFAULT_RANGE_M"
            )
        if self.localization_max_range_m <= 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_MAX_RANGE_M must be > 0")
        if self.localization_max_range_m < self.localization_far_field_max_range_m:
            raise ValueError(
                "MINIMAPPR_LOCALIZATION_MAX_RANGE_M must be >= FAR_FIELD_MAX_RANGE_M"
            )
        if self.localization_max_position_std_m <= 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_MAX_POSITION_STD_M must be > 0")
        if self.localization_std_range_factor < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_STD_RANGE_FACTOR must be >= 0")
        if self.localization_position_std_floor_m < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_POSITION_STD_FLOOR_M must be >= 0")
        if self.localization_position_std_floor_m > self.localization_max_position_std_m:
            raise ValueError(
                "MINIMAPPR_LOCALIZATION_POSITION_STD_FLOOR_M must be <= MAX_POSITION_STD_M"
            )
        if not (0.0 <= self.localization_min_reportable_confidence <= 1.0):
            raise ValueError(
                "MINIMAPPR_LOCALIZATION_MIN_REPORTABLE_CONFIDENCE must be in [0, 1]"
            )
        if self.localization_max_reportable_gdop < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_MAX_REPORTABLE_GDOP must be >= 0")
        if self.localization_amplitude_prior_min_range_m < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_AMPLITUDE_PRIOR_MIN_RANGE_M must be >= 0")
        if self.localization_amplitude_prior_max_range_m < self.localization_amplitude_prior_min_range_m:
            raise ValueError(
                "MINIMAPPR_LOCALIZATION_AMPLITUDE_PRIOR_MAX_RANGE_M must be >= MIN_RANGE_M"
            )
        if self.localization_amplitude_prior_std_factor < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_AMPLITUDE_PRIOR_STD_FACTOR must be >= 0")
        if self.localization_subspace_freq_min_hz <= 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_SUBSPACE_FREQ_MIN_HZ must be > 0")
        if self.localization_subspace_freq_max_hz <= self.localization_subspace_freq_min_hz:
            raise ValueError("MINIMAPPR_LOCALIZATION_SUBSPACE_FREQ_MAX_HZ must be > MIN frequency")
        if self.localization_music_azimuth_step_deg <= 0.0 or self.localization_music_azimuth_step_deg > 45.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_MUSIC_AZ_STEP_DEG must be in (0,45]")
        if self.localization_music_elevation_step_deg <= 0.0 or self.localization_music_elevation_step_deg > 45.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_MUSIC_EL_STEP_DEG must be in (0,45]")
        if self.localization_refine_confidence_threshold < 0.0 or self.localization_refine_confidence_threshold > 1.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_REFINE_CONFIDENCE_THRESHOLD must be in [0,1]")
        if self.localization_single_node_solver not in {"rust", "python_cartesian"}:
            raise ValueError(
                "MINIMAPPR_LOCALIZATION_SINGLE_NODE_SOLVER must be 'rust' or 'python_cartesian'"
            )
        if not (0.0 <= self.localization_obs_factor_bearing_floor <= 1.0):
            raise ValueError("MINIMAPPR_LOCALIZATION_OBS_FACTOR_BEARING_FLOOR must be in [0, 1]")
        if not (
            math.isfinite(self.localization_curvature_evidence_timing_floor_seconds)
            and self.localization_curvature_evidence_timing_floor_seconds >= 0.0
        ):
            raise ValueError("MINIMAPPR_LOCALIZATION_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS must be finite and >= 0")
        if not (
            math.isfinite(self.localization_compact_array_minimum_near_field_range_apertures)
            and self.localization_compact_array_minimum_near_field_range_apertures >= 0.0
        ):
            raise ValueError(
                "MINIMAPPR_LOCALIZATION_COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_APERTURES must be finite and >= 0"
            )
        if self.localization_node_bearing_strength < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_NODE_BEARING_STRENGTH must be >= 0")
        if self.localization_amplitude_ratio_strength < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_AMPLITUDE_RATIO_STRENGTH must be >= 0")
        if self.wavelength_penalty_floor < 0.0 or self.wavelength_penalty_floor > 1.0:
            raise ValueError("MINIMAPPR_WAVELENGTH_PENALTY_FLOOR must be in [0,1]")
        if self.gcc_phat_interp_factor < 1:
            raise ValueError("MINIMAPPR_GCC_PHAT_INTERP_FACTOR must be >= 1")
        if self.localization_buffer_wait_max_seconds < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_BUFFER_WAIT_MAX_SECONDS must be >= 0")
        # --- coverage race fix ---
        if self.localization_coverage_stall_budget_seconds < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_COVERAGE_STALL_BUDGET_SECONDS must be >= 0")
        if self.localization_coverage_total_cap_seconds < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_COVERAGE_TOTAL_CAP_SECONDS must be >= 0")
        # --- end coverage race fix ---
        if not 0.0 <= self.localization_pair_min_covered_fraction <= 1.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_PAIR_MIN_COVERED_FRACTION must be in [0, 1]")
        if self.localization_pair_coverage_gap_dilation_seconds < 0.0:
            raise ValueError("MINIMAPPR_LOCALIZATION_PAIR_COVERAGE_GAP_DILATION_SECONDS must be >= 0")
        self.beamformer_type = self.beamformer_type.strip().lower()
        if self.beamformer_type == "das":
            # Preserve the more descriptive config name internally while
            # still accepting the historical shorthand.
            self.beamformer_type = "delay_and_sum"
        if self.beamformer_type == "band_split":
            self.beamformer_type = "band_split_das"
        _valid_beamformers = {
            "delay_and_sum",
            "das",
            "freq_domain_das",
            "band_split_das",
            "band_split",
            "superdirective",
            "gevd",
        }
        if self.beamformer_type not in _valid_beamformers:
            raise ValueError(
                f"MINIMAPPR_BEAMFORMER_TYPE must be one of {sorted(_valid_beamformers)}"
            )
        if self.classifier_diagonal_loading_scale < 1.0:
            raise ValueError("MINIMAPPR_CLASSIFIER_DIAGONAL_LOADING_SCALE must be >= 1.0")
        if self.classifier_stage_timeout_seconds <= 0.0:
            raise ValueError("MINIMAPPR_CLASSIFIER_STAGE_TIMEOUT_SECONDS must be > 0")
        if not (0.0 <= self.drone_head_min_confidence <= 1.0):
            raise ValueError("MINIMAPPR_DRONE_HEAD_MIN_CONFIDENCE must be in [0, 1]")
        if not (0.0 <= self.drone_head_min_frame_fraction <= 1.0):
            raise ValueError("MINIMAPPR_DRONE_HEAD_MIN_FRAME_FRACTION must be in [0, 1]")
        if not (0.0 <= self.drone_head_ambient_margin <= 1.0):
            raise ValueError("MINIMAPPR_DRONE_HEAD_AMBIENT_MARGIN must be in [0, 1]")
        if not (0.0 <= self.drone_head_min_mean_confidence <= 1.0):
            raise ValueError("MINIMAPPR_DRONE_HEAD_MIN_MEAN_CONFIDENCE must be in [0, 1]")
        if not (0.0 <= self.stt_trigger_min_confidence <= 1.0):
            raise ValueError("MINIMAPPR_STT_TRIGGER_MIN_CONFIDENCE must be in [0, 1]")
        if not self.stt_model_id.strip():
            raise ValueError("MINIMAPPR_STT_MODEL_ID must not be empty")
        if self.transcript_retention_seconds <= 0.0:
            raise ValueError("MINIMAPPR_TRANSCRIPT_RETENTION_SECONDS must be > 0")
        for field_name in (
            "retention_yamnet_audio_seconds",
            "retention_birdnet_audio_seconds",
            "retention_drone_audio_seconds",
            "retention_alert_audio_seconds",
            "retention_detection_metadata_seconds",
            "retention_effector_snapshot_seconds",
            "retention_alert_actions_seconds",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be > 0")
        if self.omni_scan_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_OMNI_SCAN_INTERVAL_SECONDS must be > 0")
        if self.omni_scan_window_seconds <= 0.0:
            raise ValueError("MINIMAPPR_OMNI_SCAN_WINDOW_SECONDS must be > 0")
        if self.omni_scan_min_rms < 0.0:
            raise ValueError("MINIMAPPR_OMNI_SCAN_MIN_RMS must be >= 0")
        if not (math.isfinite(self.omni_scan_shortest_clip_seconds) and self.omni_scan_shortest_clip_seconds >= 0.0):
            raise ValueError("MINIMAPPR_OMNI_SCAN_SHORTEST_CLIP_SECONDS must be a finite value >= 0")
        for _short_block_key in ("trigger_short_block_seconds", "localization_trigger_short_block_seconds"):
            if not (math.isfinite(getattr(self, _short_block_key)) and getattr(self, _short_block_key) > 0.0):
                raise ValueError(f"{_short_block_key} must be a finite value > 0")
        if self.t3t4_min_repeats < 2:
            raise ValueError("MINIMAPPR_T3T4_MIN_REPEATS must be >= 2")
        if not 0.0 <= self.t3t4_min_confidence <= 1.0:
            raise ValueError("MINIMAPPR_T3T4_MIN_CONFIDENCE must be in [0, 1]")
        if self.t3t4_tone_band_low_hz <= 0.0 or self.t3t4_tone_band_high_hz <= self.t3t4_tone_band_low_hz:
            raise ValueError("MINIMAPPR_T3T4_TONE_BAND_HIGH_HZ must be > MINIMAPPR_T3T4_TONE_BAND_LOW_HZ > 0")
        # Same rule as temporal_alarm_tone_gate.require_reference_below_band.
        if self.t3t4_tone_band_high_hz >= 3.0 * self.t3t4_tone_band_low_hz:
            raise ValueError(
                "MINIMAPPR_T3T4_TONE_BAND_HIGH_HZ must be < 3 * MINIMAPPR_T3T4_TONE_BAND_LOW_HZ: "
                "the alarm detector compares the band with a frequency below it"
            )
        if not 0.0 < self.t3t4_tolerance <= 1.0:
            raise ValueError("MINIMAPPR_T3T4_TOLERANCE must be in (0, 1]")
        if self.t3t4_hysteresis_hi_ratio < 1.0:
            raise ValueError("MINIMAPPR_T3T4_HYSTERESIS_HI_RATIO must be >= 1")
        if not 1.0 <= self.t3t4_hysteresis_lo_ratio <= self.t3t4_hysteresis_hi_ratio:
            raise ValueError(
                "MINIMAPPR_T3T4_HYSTERESIS_LO_RATIO must be in [1, MINIMAPPR_T3T4_HYSTERESIS_HI_RATIO]"
            )
        if not 0.0 <= self.t3t4_pulse_level_ratio <= 1.0:
            raise ValueError("MINIMAPPR_T3T4_PULSE_LEVEL_RATIO must be in [0, 1]")
        for field_name in (
            "fusion_event_queue_size",
            "fusion_localization_queue_size",
            "fusion_classification_queue_size",
            "fusion_rules_queue_size",
        ):
            if getattr(self, field_name) < 1:
                raise ValueError(f"{field_name} must be >= 1")
        if self.fusion_report_window_localized_emission_cap < 0:
            raise ValueError("MINIMAPPR_FUSION_REPORT_WINDOW_LOCALIZED_EMISSION_CAP must be >= 0 (0 disables)")
        normalized_alt_mode = str(self.gps_2d_altitude_mode).strip().lower()
        if normalized_alt_mode not in ("site_origin", "raw"):
            raise ValueError("MINIMAPPR_GPS_2D_ALTITUDE_MODE must be 'site_origin' or 'raw'")
        self.gps_2d_altitude_mode = normalized_alt_mode
        if self.pre_classification_highpass_hz < 0.0:
            raise ValueError("MINIMAPPR_PRE_CLASSIFICATION_HIGHPASS_HZ must be >= 0")
        if self.pre_classification_lowpass_hz < 0.0:
            raise ValueError("MINIMAPPR_PRE_CLASSIFICATION_LOWPASS_HZ must be >= 0")
        if self.beamformed_classification_min_sensor_count < 1:
            raise ValueError("MINIMAPPR_BEAMFORMED_CLASSIFICATION_MIN_SENSOR_COUNT must be >= 1")
        if self.beamformed_classification_confidence_margin < 0.0:
            raise ValueError("MINIMAPPR_BEAMFORMED_CLASSIFICATION_CONFIDENCE_MARGIN must be >= 0")
        if self.mvdr_diagonal_loading <= 0.0:
            raise ValueError("MINIMAPPR_MVDR_DIAGONAL_LOADING must be > 0")
        if self.beamform_render_highpass_hz < 0.0:
            raise ValueError("MINIMAPPR_BEAMFORM_RENDER_HIGHPASS_HZ must be >= 0")
        if self.beamform_low_crossover_width_hz < 0.0:
            raise ValueError("MINIMAPPR_BEAMFORM_LOW_CROSSOVER_WIDTH_HZ must be >= 0")
        if self.beamform_high_crossover_width_min_hz < 0.0:
            raise ValueError("MINIMAPPR_BEAMFORM_HIGH_CROSSOVER_WIDTH_MIN_HZ must be >= 0")
        if not 0.0 <= self.beamform_high_crossover_width_fraction < 1.0:
            raise ValueError("MINIMAPPR_BEAMFORM_HIGH_CROSSOVER_WIDTH_FRACTION must be in [0,1)")
        if self.sensor_energy_threshold_multiplier <= 0.0:
            raise ValueError("MINIMAPPR_SENSOR_ENERGY_THRESHOLD_MULTIPLIER must be > 0")
        if self.fallback_localization_confidence < 0.0 or self.fallback_localization_confidence > 1.0:
            raise ValueError("MINIMAPPR_FALLBACK_LOCALIZATION_CONFIDENCE must be in [0,1]")
        if self.reporting_window_seconds <= 0.0:
            raise ValueError("MINIMAPPR_REPORTING_WINDOW_SECONDS must be > 0")
        self.omni_suppression_scope = self.omni_suppression_scope.strip().lower()
        if self.omni_suppression_scope not in {"site", "node"}:
            raise ValueError("MINIMAPPR_OMNI_SUPPRESSION_SCOPE must be 'site' or 'node'")
        if self.omni_suppression_max_distance_m < 0.0:
            raise ValueError("MINIMAPPR_OMNI_SUPPRESSION_MAX_DISTANCE_M must be >= 0")
        if self.birdnet_chunk_overlap_seconds < 0.0:
            raise ValueError("MINIMAPPR_BIRDNET_CHUNK_OVERLAP_SECONDS must be >= 0")
        if self.birdnet_chunk_max_retries_per_chunk < 0:
            raise ValueError("MINIMAPPR_BIRDNET_CHUNK_MAX_RETRIES_PER_CHUNK must be >= 0")
        if self.birdnet_chunk_min_retry_progress_seconds < 0.0:
            raise ValueError("MINIMAPPR_BIRDNET_CHUNK_MIN_RETRY_PROGRESS_SECONDS must be >= 0")
        if (
            self.birdnet_chunked_dispatch_enabled
            and self.birdnet_enabled
            and self.birdnet_chunk_overlap_seconds >= self.classification_window_seconds
        ):
            raise ValueError(
                "MINIMAPPR_BIRDNET_CHUNK_OVERLAP_SECONDS must be < MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS"
            )
        if (
            self.birdnet_chunked_dispatch_enabled
            and self.birdnet_enabled
            and self.birdnet_chunk_overlap_seconds > 2.0
        ):
            raise ValueError(
                "MINIMAPPR_BIRDNET_CHUNK_OVERLAP_SECONDS must be <= 2.0 for BirdNET chunked dispatch"
            )
        if self.taxonomy_refresh_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_TAXONOMY_REFRESH_INTERVAL_SECONDS must be > 0")
        if self.retention_long_security_confidence < 0.0 or self.retention_long_security_confidence > 1.0:
            raise ValueError("MINIMAPPR_RETENTION_LONG_SECURITY_CONFIDENCE must be in [0,1]")
        if self.yamnet_min_confidence < 0.0 or self.yamnet_min_confidence > 1.0:
            raise ValueError("MINIMAPPR_YAMNET_MIN_CONFIDENCE must be in [0,1]")
        if not math.isfinite(self.yamnet_input_target_rms) or self.yamnet_input_target_rms <= 0.0:
            raise ValueError("MINIMAPPR_YAMNET_INPUT_TARGET_RMS must be finite and > 0")
        if not math.isfinite(self.yamnet_max_input_gain) or self.yamnet_max_input_gain <= 0.0:
            raise ValueError("MINIMAPPR_YAMNET_MAX_INPUT_GAIN must be finite and > 0")
        if (
            not math.isfinite(self.classification_texture_gate_contrast_db)
            or self.classification_texture_gate_contrast_db < 0.0
        ):
            raise ValueError(
                "MINIMAPPR_CLASSIFICATION_TEXTURE_GATE_CONTRAST_DB must be finite and >= 0"
            )
        if (
            self.classification_texture_gate_flatness_min < 0.0
            or self.classification_texture_gate_flatness_min > 1.0
        ):
            raise ValueError("MINIMAPPR_CLASSIFICATION_TEXTURE_GATE_FLATNESS_MIN must be in [0,1]")
        if (
            self.classification_texture_gate_confidence_factor < 0.0
            or self.classification_texture_gate_confidence_factor > 1.0
        ):
            raise ValueError(
                "MINIMAPPR_CLASSIFICATION_TEXTURE_GATE_CONFIDENCE_FACTOR must be in [0,1]"
            )
        if self.classification_priority_track_radius_m <= 0.0:
            raise ValueError("MINIMAPPR_CLASSIFICATION_PRIORITY_TRACK_RADIUS_M must be > 0")
        if self.classification_priority_track_cache_seconds < 0.0:
            raise ValueError("MINIMAPPR_CLASSIFICATION_PRIORITY_TRACK_CACHE_SECONDS must be >= 0")
        if self.classification_priority_buckets < 1:
            raise ValueError("MINIMAPPR_CLASSIFICATION_PRIORITY_BUCKETS must be >= 1")
        for _weight_name in (
            "classification_priority_track_weight",
            "classification_priority_confidence_weight",
            "classification_priority_tier_weight",
            "classification_priority_signal_weight",
            "classification_priority_corroboration_weight",
        ):
            _weight = getattr(self, _weight_name)
            if not math.isfinite(_weight) or _weight < 0.0:
                raise ValueError(f"MINIMAPPR_{_weight_name.upper()} must be finite and >= 0")
        if self.birdnet_trigger_min_confidence < 0.0 or self.birdnet_trigger_min_confidence > 1.0:
            raise ValueError("MINIMAPPR_BIRDNET_TRIGGER_MIN_CONFIDENCE must be in [0,1]")
        if self.birdnet_geo_min_confidence < 0.0 or self.birdnet_geo_min_confidence > 1.0:
            raise ValueError("MINIMAPPR_BIRDNET_GEO_MIN_CONFIDENCE must be in [0,1]")
        if self.birdnet_pool_size < 1:
            raise ValueError("MINIMAPPR_BIRDNET_POOL_SIZE must be >= 1")
        if not 0.0 <= self.birdnet_session_overlap_seconds < 3.0:
            raise ValueError("MINIMAPPR_BIRDNET_SESSION_OVERLAP_SECONDS must be in [0, 3.0)")
        if (
            not math.isfinite(self.birdnet_batch_max_wait_seconds)
            or self.birdnet_batch_max_wait_seconds < 0.0
        ):
            raise ValueError("MINIMAPPR_BIRDNET_BATCH_MAX_WAIT_SECONDS must be finite and >= 0")
        if self.birdnet_batch_max_size < 1:
            raise ValueError("MINIMAPPR_BIRDNET_BATCH_MAX_SIZE must be >= 1")
        # Batch collection happens inside the classification stage timeout, so a
        # window near it starves the inference that follows and times out every
        # batched item. Clamp rather than raise (mirroring the STT clamp above):
        # the default window must stay valid under any stage timeout, including
        # the very short ones tests and low-latency deployments use.
        _max_safe_batch_wait = 0.5 * self.classifier_stage_timeout_seconds
        if self.birdnet_batch_max_wait_seconds > _max_safe_batch_wait:
            _config_logger.warning(
                "birdnet_batch_max_wait_seconds (%.3fs) leaves too little of "
                "classifier_stage_timeout_seconds (%.3fs) for inference; clamping to %.3fs",
                self.birdnet_batch_max_wait_seconds,
                self.classifier_stage_timeout_seconds,
                _max_safe_batch_wait,
            )
            self.birdnet_batch_max_wait_seconds = _max_safe_batch_wait
        # ── BirdNET+ V3.0 (Field Mode W1-birdnet-v3) ──
        if self.birdnet_model_version not in BIRDNET_MODEL_VERSIONS:
            raise ValueError(f"MINIMAPPR_BIRDNET_MODEL_VERSION must be one of {BIRDNET_MODEL_VERSIONS}")
        if not 0.0 < self.birdnet_v3_min_window_seconds <= self.birdnet_v3_max_window_seconds:
            raise ValueError("BirdNET V3 windows need 0 < min_window_seconds <= max_window_seconds")
        if not 0.0 <= self.birdnet_v3_window_overlap_seconds < self.birdnet_v3_max_window_seconds:
            raise ValueError("MINIMAPPR_BIRDNET_V3_WINDOW_OVERLAP_SECONDS must be in [0, max_window_seconds)")
        if not 0.0 <= self.birdnet_v3_max_nonfinite_sample_fraction <= 1.0:
            raise ValueError("MINIMAPPR_BIRDNET_V3_MAX_NONFINITE_SAMPLE_FRACTION must be in [0,1]")
        if not 0.0 <= self.birdnet_v3_pad_noise_floor_percentile <= 100.0:
            raise ValueError("MINIMAPPR_BIRDNET_V3_PAD_NOISE_FLOOR_PERCENTILE must be in [0,100]")
        if self.birdnet_v3_num_threads < 1:
            raise ValueError("MINIMAPPR_BIRDNET_V3_NUM_THREADS must be >= 1")
        # ── end BirdNET+ V3.0 ──
        # --- Field Mode W2-tracker ---
        _validate_field_mode_tracker_settings(self)
        # --- end Field Mode W2-tracker ---
        # --- Field Mode W2-onset-srp ---
        if self.onset_analysis_pre_trigger_seconds < 0.0 or self.onset_analysis_post_trigger_seconds <= 0.0:
            raise ValueError("onset analysis span needs pre >= 0 and post > 0 seconds")
        if not 0.0 < self.onset_band_min_hz < self.onset_band_max_hz:
            raise ValueError("onset band needs 0 < onset_band_min_hz < onset_band_max_hz")
        if not 0.0 < self.onset_echo_min_lag_seconds < self.onset_echo_max_lag_seconds:
            raise ValueError("onset echo lags need 0 < min < max")
        for _onset_key in (
            "onset_subband_count", "onset_max_onsets_per_window", "onset_srp_grid_ring_count",
            "onset_srp_peaks_per_frame", "onset_cluster_max_count",
        ):
            if getattr(self, _onset_key) < 1:
                raise ValueError(f"{_onset_key} must be >= 1")
        for _onset_key in (
            "onset_hop_seconds", "onset_frame_seconds", "onset_srp_azimuth_step_deg",
            "onset_srp_elevation_step_deg", "onset_srp_grid_min_range_m", "onset_cluster_radius_m",
            "onset_cluster_angle_deg",
        ):
            if getattr(self, _onset_key) <= 0.0:
                raise ValueError(f"{_onset_key} must be > 0")
        if self.onset_srp_grid_max_range_m <= self.onset_srp_grid_min_range_m:
            raise ValueError("onset_srp_grid_max_range_m must exceed onset_srp_grid_min_range_m")
        for _onset_key in (
            "onset_srp_peak_min_relative_height", "onset_cluster_min_weight_fraction",
            "onset_echo_min_independent_fraction",
        ):
            if not 0.0 <= getattr(self, _onset_key) <= 1.0:
                raise ValueError(f"{_onset_key} must be in [0, 1]")
        # --- Field Mode S-fixes onset ---
        _validate_onset_s_fixes_settings(self)
        # --- end Field Mode S-fixes onset ---
        # --- end Field Mode W2-onset-srp ---
        # --- Field Mode W3-birdnet-cutover ---
        from minimappr.classifiers.birdnet_threshold_set import birdnet_cutover_setting_errors  # noqa: PLC0415

        _birdnet_cutover_errors = birdnet_cutover_setting_errors(self)
        if _birdnet_cutover_errors:
            raise ValueError("; ".join(_birdnet_cutover_errors))
        # --- end Field Mode W3-birdnet-cutover ---
        # --- Field Mode W3-entity ---
        entity_reporting_errors = entity_reporting_setting_errors(self)
        if entity_reporting_errors:
            raise ValueError("; ".join(entity_reporting_errors))
        # --- end Field Mode W3-entity ---
        localization_overhaul_errors = localization_overhaul_setting_errors(self)
        if localization_overhaul_errors:
            raise ValueError("; ".join(localization_overhaul_errors))
        # --- recording objects + speech contracts --- (core/recording_objects_settings_registry.py)
        normalize_recording_objects_setting_types(self)
        recording_objects_errors = recording_objects_setting_errors(self)
        if recording_objects_errors:
            raise ValueError("; ".join(recording_objects_errors))
        detector_family_errors = detector_family_defaults.detector_family_setting_errors(self)
        if detector_family_errors:
            raise ValueError("; ".join(detector_family_errors))
        faint_continuous_errors = faint_continuous_defaults.faint_continuous_detection_setting_errors(self)
        if faint_continuous_errors:
            raise ValueError("; ".join(faint_continuous_errors))
        fast_target_tracking_errors = fast_target_tracking_defaults.fast_target_tracking_setting_errors(self)
        if fast_target_tracking_errors:
            raise ValueError("; ".join(fast_target_tracking_errors))
        continuous_clip_errors = continuous_classifier_clip_defaults.continuous_classifier_clip_setting_errors(self)
        if continuous_clip_errors:
            raise ValueError("; ".join(continuous_clip_errors))
        front_end_fidelity_errors = front_end_fidelity_defaults.front_end_fidelity_setting_errors(self)
        if front_end_fidelity_errors:
            raise ValueError("; ".join(front_end_fidelity_errors))
        sensor_participation_errors = sensor_participation_defaults.sensor_participation_setting_errors(self)
        if sensor_participation_errors:
            raise ValueError("; ".join(sensor_participation_errors))
        detection_progress_errors = detection_progress_defaults.detection_progress_setting_errors(self)
        if detection_progress_errors:
            raise ValueError("; ".join(detection_progress_errors))
        height_constrained_errors = height_constrained_defaults.height_constrained_setting_errors(self)
        if height_constrained_errors:
            raise ValueError("; ".join(height_constrained_errors))
        # --- Field Mode W3-attribution ---
        if self.onset_attribution_loco_max_reruns_per_window < 0:
            raise ValueError("onset_attribution_loco_max_reruns_per_window must be >= 0")
        for _attribution_key in (
            "onset_attribution_dominance_margin_db", "onset_attribution_spreading_tolerance_db",
            "onset_attribution_loco_stft_frame_seconds", "onset_attribution_loco_mask_release_seconds",
            "onset_attribution_loco_mask_max_seconds",
        ):
            if getattr(self, _attribution_key) <= 0.0:
                raise ValueError(f"{_attribution_key} must be > 0")
        for _attribution_key in (
            "onset_attribution_loco_min_confidence", "onset_attribution_loco_label_margin",
            "onset_attribution_loco_collapse_ratio",
        ):
            if not 0.0 <= getattr(self, _attribution_key) <= 1.0:
                raise ValueError(f"{_attribution_key} must be in [0, 1]")
        if not 0.0 < self.onset_attribution_loco_noise_floor_percentile < 100.0:
            raise ValueError("onset_attribution_loco_noise_floor_percentile must be in (0, 100)")
        if self.onset_attribution_loco_mask_band_padding_hz < 0.0:
            raise ValueError("onset_attribution_loco_mask_band_padding_hz must be >= 0")
        if self.onset_window_label_reconciliation_timeout_seconds <= 0.0:
            raise ValueError("onset_window_label_reconciliation_timeout_seconds must be > 0")
        if self.onset_sibling_report_max_per_analysis_window < 1:
            raise ValueError("onset_sibling_report_max_per_analysis_window must be >= 1")
        if not 0.0 <= self.localization_collinear_mirror_max_aspect_ratio <= 1.0:
            raise ValueError("localization_collinear_mirror_max_aspect_ratio must be in [0, 1]")
        for _trigger_key in (
            "trigger_noise_floor_relative_snr_db", "trigger_noise_floor_rise_seconds",
            "trigger_noise_floor_fall_seconds", "trigger_noise_floor_minimum_rms",
        ):
            if getattr(self, _trigger_key) <= 0.0:
                raise ValueError(f"{_trigger_key} must be > 0")
        if self.trigger_noise_floor_warmup_seconds < 0.0:
            raise ValueError("trigger_noise_floor_warmup_seconds must be >= 0")
        if self.trigger_noise_floor_fluctuation_multiplier < 0.0:
            raise ValueError("trigger_noise_floor_fluctuation_multiplier must be >= 0")
        # --- end Field Mode W3-attribution ---
        if self.detection_min_confidence < 0.0 or self.detection_min_confidence > 1.0:
            raise ValueError("MINIMAPPR_DETECTION_MIN_CONFIDENCE must be in [0,1]")
        if self.cop_detections_max_items < 1:
            raise ValueError("MINIMAPPR_COP_DETECTIONS_MAX_ITEMS must be >= 1")
        if self.cop_tracks_max_items < 1:
            raise ValueError("MINIMAPPR_COP_TRACKS_MAX_ITEMS must be >= 1")
        if self.cop_detections_max_age_seconds <= 0.0:
            raise ValueError("MINIMAPPR_COP_DETECTIONS_MAX_AGE_SECONDS must be > 0")
        if self.cop_tracks_max_age_seconds <= 0.0:
            raise ValueError("MINIMAPPR_COP_TRACKS_MAX_AGE_SECONDS must be > 0")

        self.cors_allow_origins = tuple(origin.strip() for origin in self.cors_allow_origins if origin.strip())
        if not self.cors_allow_origins:
            raise ValueError("MINIMAPPR_CORS_ALLOW_ORIGINS must include at least one origin")
        if "*" in self.cors_allow_origins and self.cors_allow_credentials:
            raise ValueError("CORS allow_credentials cannot be true when allow_origins includes '*'")

        self.retention_permanent_labels = tuple(
            sorted({label.strip().lower() for label in self.retention_permanent_labels if label.strip()})
        )
        if not self.retention_permanent_labels:
            raise ValueError("MINIMAPPR_RETENTION_PERMANENT_LABELS must include at least one label")
        for field_name in (
            "retention_ephemeral_seconds",
            "retention_short_seconds",
            "retention_long_seconds",
            "retention_experiment_seconds",
            "retention_bit_reports_seconds",
            "retention_audio_outages_seconds",
            "retention_detection_list_changes_seconds",
            "retention_pings_seconds",
            "retention_track_updates_seconds",
            "retention_alerts_seconds",
            "retention_environment_seconds",
            "retention_dropped_tracks_seconds",
        ):
            value = getattr(self, field_name)
            if value < -1:
                raise ValueError(f"{field_name} must be >= -1")
        if self.detection_list_changes_kept < 1:
            raise ValueError("detection_list_changes_kept must be >= 1")
        if self.sqlite_journal_size_limit_bytes < -1:
            raise ValueError("sqlite_journal_size_limit_bytes must be >= -1")
        if not 0.0 <= self.review_queue_clock_tolerance_seconds < math.inf:
            raise ValueError("review_queue_clock_tolerance_seconds must be a finite number >= 0")
        if self.analytics_read_connections < 2:
            raise ValueError("analytics_read_connections must be >= 2")
        if self.analytics_light_request_calls < 0:
            raise ValueError("analytics_light_request_calls must be >= 0")
        # The cursor is part of an address, which servers and proxies limit.
        if not 1 <= self.calls_named_in_a_page_cursor <= 500:
            raise ValueError("calls_named_in_a_page_cursor must be in [1, 500]")
        if 0 <= self.retention_long_seconds < self.retention_detection_metadata_seconds:
            raise ValueError(
                "retention_long_seconds must be >= retention_detection_metadata_seconds (or -1 to keep): "
                "long-tier detections would otherwise expire before ordinary short-tier ones"
            )

        if self.kalman_process_noise < 0.0:
            raise ValueError("kalman_process_noise must be >= 0 (MINIMAPPR_KALMAN_PROCESS_NOISE)")
        if self.kalman_measurement_noise <= 0.0:
            raise ValueError("kalman_measurement_noise must be > 0 (MINIMAPPR_KALMAN_MEASUREMENT_NOISE)")
        if self.kalman_initial_position_variance <= 0.0:
            raise ValueError("kalman_initial_position_variance must be > 0 (MINIMAPPR_KALMAN_INITIAL_POSITION_VARIANCE)")
        if self.kalman_initial_velocity_variance <= 0.0:
            raise ValueError("kalman_initial_velocity_variance must be > 0 (MINIMAPPR_KALMAN_INITIAL_VELOCITY_VARIANCE)")
        if not (0.0 <= self.linear_position_alpha <= 1.0):
            raise ValueError("MINIMAPPR_LINEAR_POSITION_ALPHA must be in [0,1]")
        if not (0.0 <= self.linear_velocity_alpha <= 1.0):
            raise ValueError("MINIMAPPR_LINEAR_VELOCITY_ALPHA must be in [0,1]")
        if self.track_drop_multiplier <= 1.0:
            raise ValueError("MINIMAPPR_TRACK_DROP_MULTIPLIER must be > 1")
        if self.track_reap_multiplier <= self.track_drop_multiplier:
            raise ValueError("MINIMAPPR_TRACK_REAP_MULTIPLIER must be > MINIMAPPR_TRACK_DROP_MULTIPLIER")
        tqi_weights = (
            self.tqi_weight_confidence,
            self.tqi_weight_corroboration,
            self.tqi_weight_recency,
            self.tqi_weight_sensor,
        )
        if any(weight < 0.0 for weight in tqi_weights):
            raise ValueError("TQI weights must be >= 0")
        if sum(tqi_weights) <= 0.0:
            raise ValueError("TQI weights must sum to > 0")

        self.federation_server_id = self.federation_server_id.strip()
        if not self.federation_server_id:
            raise ValueError("MINIMAPPR_FEDERATION_SERVER_ID must not be empty")
        if self.federation_publish_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_FEDERATION_PUBLISH_INTERVAL_SECONDS must be > 0")
        if self.federation_heartbeat_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_FEDERATION_HEARTBEAT_INTERVAL_SECONDS must be > 0")
        if self.federation_link_timeout_seconds <= 0.0:
            raise ValueError("MINIMAPPR_FEDERATION_LINK_TIMEOUT_SECONDS must be > 0")
        if self.federation_request_timeout_seconds <= 0.0:
            raise ValueError("MINIMAPPR_FEDERATION_REQUEST_TIMEOUT_SECONDS must be > 0")
        if self.federation_track_ttl_seconds <= 0.0:
            raise ValueError("MINIMAPPR_FEDERATION_TRACK_TTL_SECONDS must be > 0")
        if self.federation_deconflict_mahalanobis_gate <= 0.0:
            raise ValueError("MINIMAPPR_FEDERATION_DECONFLICT_MAHALANOBIS_GATE must be > 0")
        if self.federation_tqi_hysteresis < 0.0:
            raise ValueError("MINIMAPPR_FEDERATION_TQI_HYSTERESIS must be >= 0")
        for peer in self.federation_peers:
            if peer.peer_id == self.federation_server_id:
                raise ValueError("Federation peer_id cannot match MINIMAPPR_FEDERATION_SERVER_ID")

        if self.effector_slew_dwell_seconds < 0.0:
            raise ValueError("MINIMAPPR_EFFECTOR_SLEW_DWELL_SECONDS must be >= 0")
        if self.effector_min_slew_interval_seconds < 0.0:
            raise ValueError("MINIMAPPR_EFFECTOR_MIN_SLEW_INTERVAL_SECONDS must be >= 0")
        if self.effector_manual_hold_seconds < 0.0:
            raise ValueError("MINIMAPPR_EFFECTOR_MANUAL_HOLD_SECONDS must be >= 0")
        if self.effector_aim_max_target_age_seconds <= 0.0:
            raise ValueError("MINIMAPPR_EFFECTOR_AIM_MAX_TARGET_AGE_SECONDS must be > 0")
        if self.effector_aim_bearing_only_max_node_distance_m < 0.0:
            raise ValueError("MINIMAPPR_EFFECTOR_AIM_BEARING_ONLY_MAX_NODE_DISTANCE_M must be >= 0")
        # Written so that NaN fails too: without a limit Follow would not end by itself.
        if not 0.0 < self.effector_follow_reaim_interval_seconds < math.inf:
            raise ValueError("MINIMAPPR_EFFECTOR_FOLLOW_REAIM_INTERVAL_SECONDS must be > 0")
        if not 0.0 < self.effector_follow_time_limit_seconds < math.inf:
            raise ValueError("MINIMAPPR_EFFECTOR_FOLLOW_TIME_LIMIT_SECONDS must be > 0")
        if not 0.0 <= self.effector_follow_minimum_turn_degrees < 180.0:
            raise ValueError("MINIMAPPR_EFFECTOR_FOLLOW_MINIMUM_TURN_DEGREES must be in [0, 180)")
        if self.effector_status_poll_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_EFFECTOR_STATUS_POLL_INTERVAL_SECONDS must be > 0")
        if self.hass_mqtt_port < 1 or self.hass_mqtt_port > 65535:
            raise ValueError("MINIMAPPR_HASS_MQTT_PORT must be in [1, 65535]")
        self._validate_hass()

    def _validate_hass(self) -> None:
        """Home Assistant bridge validation.

        Enabled-with-no-broker raises rather than degrading to a silent no-op:
        an operator who ticked the box and typed no host has a config error, and
        discovering that from an absent entity in HA is far worse than a startup
        failure naming the field.
        """
        if self.hass_enabled and not self.hass_mqtt_host.strip():
            raise ValueError("MINIMAPPR_HASS_ENABLED requires MINIMAPPR_HASS_MQTT_HOST")
        if self.hass_mqtt_keepalive_seconds < 1:
            raise ValueError("MINIMAPPR_HASS_MQTT_KEEPALIVE_SECONDS must be >= 1")
        if self.hass_publish_interval_seconds < 1.0:
            raise ValueError("MINIMAPPR_HASS_PUBLISH_INTERVAL_SECONDS must be >= 1.0")
        if self.hass_publish_min_interval_seconds < 0.0:
            raise ValueError("MINIMAPPR_HASS_PUBLISH_MIN_INTERVAL_SECONDS must be >= 0")
        if self.hass_reconcile_interval_seconds <= 0.0:
            raise ValueError("MINIMAPPR_HASS_RECONCILE_INTERVAL_SECONDS must be > 0")
        if self.hass_queue_size < 1:
            raise ValueError("MINIMAPPR_HASS_QUEUE_SIZE must be >= 1")
        if self.hass_reconnect_backoff_initial_seconds <= 0.0:
            raise ValueError("MINIMAPPR_HASS_RECONNECT_BACKOFF_INITIAL_SECONDS must be > 0")
        if self.hass_reconnect_backoff_max_seconds < self.hass_reconnect_backoff_initial_seconds:
            raise ValueError(
                "MINIMAPPR_HASS_RECONNECT_BACKOFF_MAX_SECONDS must be >= "
                "MINIMAPPR_HASS_RECONNECT_BACKOFF_INITIAL_SECONDS"
            )
        if self.hass_detection_off_delay_seconds < 1:
            raise ValueError("MINIMAPPR_HASS_DETECTION_OFF_DELAY_SECONDS must be >= 1")
        if self.hass_track_slot_count < 0 or self.hass_track_slot_count > 64:
            raise ValueError("MINIMAPPR_HASS_TRACK_SLOT_COUNT must be in [0, 64]")
        if self.hass_zone_spl_window_seconds <= 0.0:
            raise ValueError("MINIMAPPR_HASS_ZONE_SPL_WINDOW_SECONDS must be > 0")

        from minimappr.core.hass.topics import is_valid_topic_level

        for env_name, value in (
            ("MINIMAPPR_HASS_DISCOVERY_PREFIX", self.hass_discovery_prefix),
            ("MINIMAPPR_HASS_BASE_TOPIC", self.hass_base_topic),
            ("MINIMAPPR_HASS_DEVICE_ID", self.hass_device_id),
        ):
            if not is_valid_topic_level(value):
                raise ValueError(f"{env_name} must be a single non-empty topic level (no +, #, or /)")

    @property
    def beamformed_classification_enabled(self) -> bool:
        """Back-compat derived flag: True only when beamformed audio feeds the
        classifier. ``omni`` / ``nearest_node_omni`` sources disable beamforming."""
        return self.classification_audio_source == "beamformed"

    @classmethod
    def from_env(cls) -> "Settings":
        _reject_runtime_profile_env()
        _reject_removed_classifier_env()
        classification_audio_source = _resolve_classification_audio_source_env()
        peers_config_path = Path(_env_str("MINIMAPPR_FEDERATION_PEERS_CONFIG_PATH", "data/federation_peers.json"))
        peers = _load_federation_peers(
            raw_json=os.getenv("MINIMAPPR_FEDERATION_PEERS_JSON"),
            config_path=peers_config_path,
        )
        allow_non_tmpfs_journal_raw = os.getenv("MINIMAPPR_SIDECAR_ALLOW_NON_TMPFS_JOURNAL")
        persist_observations_on_ingest_raw = os.getenv("MINIMAPPR_PERSIST_OBSERVATIONS_ON_INGEST")
        legacy_ingest_gain_raw = os.getenv("MINIMAPPR_INGEST_GAIN_MULTIPLIER")
        if legacy_ingest_gain_raw is not None:
            _config_logger.warning(
                "MINIMAPPR_INGEST_GAIN_MULTIPLIER is deprecated; express calibrated fixed "
                "gain in the sensor ingest profile or per-node stages. The explicit legacy "
                "value remains active during migration."
            )
        ingest_storage_mode = _env_str("MINIMAPPR_INGEST_STORAGE_MODE", "spool").strip().lower()
        if ingest_storage_mode not in {"spool", "journal"}:
            raise ValueError(
                "MINIMAPPR_INGEST_STORAGE_MODE must be one of {'spool', 'journal'}"
            )
        ingest_port = _env_int(
            "MINIMAPPR_INGEST_PORT",
            _env_int("MINIMAPPR_SIDECAR_PORT", 8081),
        )
        ingest_backend_raw = os.getenv("MINIMAPPR_INGEST_BACKEND")
        if ingest_backend_raw is None:
            # Preserve the historical sidecar deployment toggle while adding
            # the explicit backend selector for split-process operation.
            ingest_backend = (
                "rust"
                if (
                    _env_bool("MINIMAPPR_INGEST_SIDECAR_ENABLED", True)
                    and not _env_bool("MINIMAPPR_DIRECT_INGEST_ENABLED", True)
                )
                else "python"
            )
        else:
            ingest_backend = ingest_backend_raw
        kwargs: dict[str, object] = dict(
            process_role=_env_str("MINIMAPPR_PROCESS_ROLE", "combined"),
            log_level=_env_str("MINIMAPPR_LOG_LEVEL", "INFO"),
            log_file_dir=_env_str("MINIMAPPR_LOG_FILE_DIR", ""),
            log_file_max_bytes=_env_int("MINIMAPPR_LOG_FILE_MAX_BYTES", 20_000_000),
            log_file_backup_count=_env_int("MINIMAPPR_LOG_FILE_BACKUP_COUNT", 5),
            log_queue_capacity_lines=_env_int("MINIMAPPR_LOG_QUEUE_CAPACITY_LINES", 10_000),
            pipeline_drop_summary_interval_seconds=_env_float(
                "MINIMAPPR_PIPELINE_DROP_SUMMARY_INTERVAL_SECONDS", 300.0
            ),
            host=_env_str("MINIMAPPR_HOST", "0.0.0.0"),
            port=_env_int("MINIMAPPR_PORT", 8080),
            tcp_keepalive_idle_seconds=_env_int("MINIMAPPR_TCP_KEEPALIVE_IDLE_SECONDS", 30),
            tcp_keepalive_probe_interval_seconds=_env_int("MINIMAPPR_TCP_KEEPALIVE_PROBE_INTERVAL_SECONDS", 10),
            tcp_keepalive_probe_count=_env_int("MINIMAPPR_TCP_KEEPALIVE_PROBE_COUNT", 3),
            shutdown_upload_wait_seconds=_env_int("MINIMAPPR_SHUTDOWN_UPLOAD_WAIT_SECONDS", 8),
            ingest_host=_env_str("MINIMAPPR_INGEST_HOST", "0.0.0.0"),
            ingest_port=ingest_port,
            ingest_max_concurrent=_env_int("MINIMAPPR_INGEST_MAX_CONCURRENT", 64),
            ingest_request_timeout_seconds=_env_float("MINIMAPPR_INGEST_REQUEST_TIMEOUT_SECONDS", 5.0),
            ingest_retransmit_in_flight_wait_seconds=_env_float(
                "MINIMAPPR_INGEST_RETRANSMIT_IN_FLIGHT_WAIT_SECONDS", 2.0
            ),
            ingest_outage_min_seconds=_env_float("MINIMAPPR_INGEST_OUTAGE_MIN_SECONDS", 2.0),
            ingest_outage_late_audio_window_seconds=_env_float(
                "MINIMAPPR_INGEST_OUTAGE_LATE_AUDIO_WINDOW_SECONDS", 10.0
            ),
            ingest_outage_records_per_node_per_day=_env_int("MINIMAPPR_INGEST_OUTAGE_RECORDS_PER_NODE_PER_DAY", 200),
            node_override_sync_interval_seconds=_env_float("MINIMAPPR_NODE_OVERRIDE_SYNC_INTERVAL_SECONDS", 2.0),
            ingest_base_url=_env_str("MINIMAPPR_INGEST_BASE_URL", ""),
            ingest_backend=ingest_backend,
            db_path=Path(_env_str("MINIMAPPR_DB_PATH", "data/minimappr.db")),
            snippet_dir=Path(_env_str("MINIMAPPR_SNIPPET_DIR", "data/snippets")),
            training_dataset_dir=Path(_env_str("MINIMAPPR_TRAINING_DATASET_DIR", "data/training")),
            snippet_retention_seconds=_env_int("MINIMAPPR_SNIPPET_RETENTION_SECONDS", 86_400),
            retention_yamnet_audio_seconds=_env_int("MINIMAPPR_RETENTION_YAMNET_AUDIO_SECONDS", 86_400),
            retention_birdnet_audio_seconds=_env_int("MINIMAPPR_RETENTION_BIRDNET_AUDIO_SECONDS", 2_592_000),
            retention_drone_audio_seconds=_env_int("MINIMAPPR_RETENTION_DRONE_AUDIO_SECONDS", 2_592_000),
            retention_alert_audio_seconds=_env_int("MINIMAPPR_RETENTION_ALERT_AUDIO_SECONDS", 2_592_000),
            retention_detection_metadata_seconds=_env_int("MINIMAPPR_RETENTION_DETECTION_METADATA_SECONDS", 63_072_000),
            retention_effector_snapshot_seconds=_env_int("MINIMAPPR_RETENTION_EFFECTOR_SNAPSHOT_SECONDS", 2_592_000),
            retention_alert_actions_seconds=_env_int("MINIMAPPR_RETENTION_ALERT_ACTIONS_SECONDS", 2_592_000),
            ingest_spool_dir=Path(_env_str("MINIMAPPR_INGEST_SPOOL_DIR", "data/spool")),
            ingest_spool_ready_ttl_seconds=_env_float("MINIMAPPR_INGEST_SPOOL_READY_TTL_SECONDS", 60.0),
            ingest_spool_failed_ttl_seconds=_env_float("MINIMAPPR_INGEST_SPOOL_FAILED_TTL_SECONDS", 86_400.0),
            ingest_spool_tmp_ttl_seconds=_env_float("MINIMAPPR_INGEST_SPOOL_TMP_TTL_SECONDS", 300.0),
            ingest_spool_poll_interval_seconds=_env_float("MINIMAPPR_INGEST_SPOOL_POLL_INTERVAL_SECONDS", 0.05),
            ingest_spool_cleanup_interval_seconds=_env_float(
                "MINIMAPPR_INGEST_SPOOL_CLEANUP_INTERVAL_SECONDS", 5.0
            ),
            ingest_spool_worker_count=_env_int("MINIMAPPR_INGEST_SPOOL_WORKER_COUNT", 1),
            ingest_storage_mode=ingest_storage_mode,
            ingest_consumer_name=_env_str("MINIMAPPR_INGEST_CONSUMER_NAME", "python-ingest"),
            direct_ingest_enabled=_env_bool("MINIMAPPR_DIRECT_INGEST_ENABLED", True),
            ingest_sidecar_enabled=_env_bool("MINIMAPPR_INGEST_SIDECAR_ENABLED", True),
            ingest_sidecar_binary_path=Path(
                _env_str("MINIMAPPR_INGEST_SIDECAR_BINARY_PATH", DEFAULT_INGEST_SIDECAR_BINARY_PATH)
            ),
            ingest_sidecar_port=ingest_port,
            ingest_sidecar_memory_only_live_path=_env_bool(
                "MINIMAPPR_SIDECAR_MEMORY_ONLY_LIVE_PATH",
                True,
            ),
            ingest_sidecar_total_journal_budget_bytes=_env_int(
                "MINIMAPPR_SIDECAR_TOTAL_JOURNAL_BUDGET_BYTES", 268_435_456
            ),
            ingest_sidecar_admission_reserve_bytes=_env_int(
                "MINIMAPPR_SIDECAR_ADMISSION_RESERVE_BYTES", 16_777_216
            ),
            ingest_sidecar_allow_non_tmpfs_journal=(
                _env_bool("MINIMAPPR_SIDECAR_ALLOW_NON_TMPFS_JOURNAL", False)
                if allow_non_tmpfs_journal_raw is not None
                else None
            ),
            ingest_sidecar_ready_timeout_seconds=_env_float(
                "MINIMAPPR_SIDECAR_READY_TIMEOUT_SECONDS",
                5.0,
            ),
            ingest_sidecar_ready_poll_interval_seconds=_env_float(
                "MINIMAPPR_SIDECAR_READY_POLL_INTERVAL_SECONDS",
                0.1,
            ),
            ingest_sidecar_healthcheck_timeout_seconds=_env_float(
                "MINIMAPPR_SIDECAR_HEALTHCHECK_TIMEOUT_SECONDS",
                0.5,
            ),
            persist_observations_on_ingest=(
                _env_bool("MINIMAPPR_PERSIST_OBSERVATIONS_ON_INGEST", True)
                if persist_observations_on_ingest_raw is not None
                else None
            ),
            retention_policy_path=Path(_env_str("MINIMAPPR_RETENTION_POLICY_PATH", "data/retention_policy.json")),
            rules_config_path=Path(_env_str("MINIMAPPR_RULES_CONFIG_PATH", "data/rules.json")),
            taxonomy_config_path=Path(_env_str("MINIMAPPR_TAXONOMY_CONFIG_PATH", "data/taxonomy.json")),
            large_artifact_dir=Path(_env_str("MINIMAPPR_LARGE_ARTIFACT_DIR", "data/artifacts")),
            map_overlay_dir=Path(_env_str("MINIMAPPR_MAP_OVERLAY_DIR", "data/overlays")),
            capture_final_tracks_settle_seconds=_env_float(
                "MINIMAPPR_CAPTURE_FINAL_TRACKS_SETTLE_SECONDS",
                30.0,
            ),
            iamf_ambi_profile=_env_str("MINIMAPPR_IAMF_AMBI_PROFILE", "parametric_v2"),
            cors_allow_origins=_env_list(
                "MINIMAPPR_CORS_ALLOW_ORIGINS",
                ("http://localhost:8080", "http://127.0.0.1:8080"),
            ),
            cors_allow_credentials=_env_bool("MINIMAPPR_CORS_ALLOW_CREDENTIALS", False),
            trigger_rms=_env_float("MINIMAPPR_TRIGGER_RMS", 0.001),
            trigger_cooldown_seconds=_env_float("MINIMAPPR_TRIGGER_COOLDOWN_SECONDS", 0.8),
            localization_window_seconds=_env_float("MINIMAPPR_LOCALIZATION_WINDOW_SECONDS", 0.08),
            classification_window_seconds=_env_float("MINIMAPPR_CLASSIFICATION_WINDOW_SECONDS", 30.0),
            max_sensor_buffer_seconds=_env_float("MINIMAPPR_MAX_SENSOR_BUFFER_SECONDS", 32.0),
            preprocess_enabled=_env_bool("MINIMAPPR_PREPROCESS_ENABLED", True),
            ingest_gain_multiplier=_env_float("MINIMAPPR_INGEST_GAIN_MULTIPLIER", 1.0),
            audio_highpass_hz=_env_float("MINIMAPPR_AUDIO_HIGHPASS_HZ", 50.0),
            audio_lowpass_hz=_env_float("MINIMAPPR_AUDIO_LOWPASS_HZ", 0.0),
            min_sensors_for_3d=_env_int("MINIMAPPR_MIN_SENSORS_FOR_3D", 4),
            min_sensors_for_2d=_env_int("MINIMAPPR_MIN_SENSORS_FOR_2D", 3),
            localization_max_tau_seconds=_env_float_alias(
                ("MINIMAPPR_LOCALIZATION_MAX_TAU_SECONDS", "MINIMAPPR_LOCALIZATION_MAX_TAU_S"),
                0.02,
            ),
            localization_algorithm=_env_str("MINIMAPPR_LOCALIZATION_ALGORITHM", "gcc_phat"),
            localization_strategy=_env_str("MINIMAPPR_LOCALIZATION_STRATEGY", "geometry_aware"),
            localization_band_min_hz=_env_float("MINIMAPPR_LOCALIZATION_BAND_MIN_HZ", 50.0),
            localization_skip_window_highpass_when_ingest_highpassed=_env_bool(
                "MINIMAPPR_LOCALIZATION_SKIP_WINDOW_HIGHPASS_WHEN_INGEST_HIGHPASSED", False
            ),
            localization_band_max_hz=_env_float("MINIMAPPR_LOCALIZATION_BAND_MAX_HZ", 0.0),
            localization_cross_node_band_max_hz=_env_float("MINIMAPPR_LOCALIZATION_CROSS_NODE_BAND_MAX_HZ", 11_000.0),
            localization_cross_node_window_taper_fraction=_env_float(
                "MINIMAPPR_LOCALIZATION_CROSS_NODE_WINDOW_TAPER_FRACTION", 0.2
            ),
            localization_intra_array_window_taper_fraction=_env_float(
                "MINIMAPPR_LOCALIZATION_INTRA_ARRAY_WINDOW_TAPER_FRACTION", INTRA_ARRAY_WINDOW_TAPER_FRACTION_DEFAULT
            ),
            localization_intra_array_phat_beta=_env_float(
                "MINIMAPPR_LOCALIZATION_INTRA_ARRAY_PHAT_BETA", INTRA_ARRAY_PHAT_BETA_DEFAULT
            ),
            localization_polarity_check_decisive_lobe_ratio=_env_float(
                "MINIMAPPR_LOCALIZATION_POLARITY_CHECK_DECISIVE_LOBE_RATIO", 2.0
            ),
            localization_polarity_check_min_decisive_pairs=_env_int(
                "MINIMAPPR_LOCALIZATION_POLARITY_CHECK_MIN_DECISIVE_PAIRS", 30
            ),
            localization_polarity_check_inverted_fraction=_env_float(
                "MINIMAPPR_LOCALIZATION_POLARITY_CHECK_INVERTED_FRACTION", 0.8
            ),
            localization_cross_node_phat_beta=_env_float("MINIMAPPR_LOCALIZATION_CROSS_NODE_PHAT_BETA", 0.7),
            localization_srp_grid_resolution_m=_env_float("MINIMAPPR_LOCALIZATION_SRP_GRID_RESOLUTION_M", 0.5),
            localization_search_padding_m=_env_float("MINIMAPPR_LOCALIZATION_SEARCH_PADDING_M", 2.0),
            localization_far_field_default_range_m=_env_float(
                "MINIMAPPR_LOCALIZATION_FAR_FIELD_DEFAULT_RANGE_M",
                50.0,
            ),
            localization_far_field_max_range_m=_env_float(
                "MINIMAPPR_LOCALIZATION_FAR_FIELD_MAX_RANGE_M",
                overhaul_defaults.DEFAULT_LOCALIZATION_FAR_FIELD_MAX_RANGE_M,
            ),
            localization_max_range_m=_env_float(
                "MINIMAPPR_LOCALIZATION_MAX_RANGE_M", overhaul_defaults.DEFAULT_LOCALIZATION_MAX_RANGE_M
            ),
            localization_max_position_std_m=_env_float(
                "MINIMAPPR_LOCALIZATION_MAX_POSITION_STD_M",
                overhaul_defaults.DEFAULT_LOCALIZATION_MAX_POSITION_STD_M,
            ),
            localization_std_range_factor=_env_float(
                "MINIMAPPR_LOCALIZATION_STD_RANGE_FACTOR",
                1.0,
            ),
            localization_bearing_cone_far_field_envelope_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_BEARING_CONE_FAR_FIELD_ENVELOPE_ENABLED",
                False,
            ),
            localization_position_std_floor_m=_env_float(
                "MINIMAPPR_LOCALIZATION_POSITION_STD_FLOOR_M",
                30.0,
            ),
            localization_min_reportable_confidence=_env_float(
                "MINIMAPPR_LOCALIZATION_MIN_REPORTABLE_CONFIDENCE",
                0.0,
            ),
            localization_max_reportable_gdop=_env_float(
                "MINIMAPPR_LOCALIZATION_MAX_REPORTABLE_GDOP",
                0.0,
            ),
            localization_amplitude_range_prior_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_AMPLITUDE_RANGE_PRIOR_ENABLED",
                False,
            ),
            localization_amplitude_reference_level_db=_env_float(
                "MINIMAPPR_LOCALIZATION_AMPLITUDE_REFERENCE_LEVEL_DB",
                100.0,
            ),
            localization_amplitude_prior_min_range_m=_env_float(
                "MINIMAPPR_LOCALIZATION_AMPLITUDE_PRIOR_MIN_RANGE_M",
                5.0,
            ),
            localization_amplitude_prior_max_range_m=_env_float(
                "MINIMAPPR_LOCALIZATION_AMPLITUDE_PRIOR_MAX_RANGE_M",
                1000.0,
            ),
            localization_amplitude_prior_std_factor=_env_float(
                "MINIMAPPR_LOCALIZATION_AMPLITUDE_PRIOR_STD_FACTOR",
                2.0,
            ),
            multi_node_bearing_fusion_enabled=_env_bool(
                "MINIMAPPR_MULTI_NODE_BEARING_FUSION_ENABLED",
                False,
            ),
            multi_node_bearing_window_seconds=_env_float(
                "MINIMAPPR_MULTI_NODE_BEARING_WINDOW_SECONDS",
                1.5,
            ),
            multi_node_bearing_ttl_seconds=_env_float(
                "MINIMAPPR_MULTI_NODE_BEARING_TTL_SECONDS",
                4.0,
            ),
            multi_node_bearing_min_separation_deg=_env_float(
                "MINIMAPPR_MULTI_NODE_BEARING_MIN_SEPARATION_DEG",
                5.0,
            ),
            multi_node_bearing_max_condition=_env_float(
                "MINIMAPPR_MULTI_NODE_BEARING_MAX_CONDITION",
                1e4,
            ),
            multi_node_bearing_max_miss_sigma=_env_float(
                "MINIMAPPR_MULTI_NODE_BEARING_MAX_MISS_SIGMA",
                3.0,
            ),
            multi_node_bearing_min_lateral_std_m=_env_float(
                "MINIMAPPR_MULTI_NODE_BEARING_MIN_LATERAL_STD_M",
                1.0,
            ),
            localization_cross_node_tdoa_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_CROSS_NODE_TDOA_ENABLED",
                True,
            ),
            localization_cross_node_clock_margin_sigma=_env_float(
                "MINIMAPPR_LOCALIZATION_CROSS_NODE_CLOCK_MARGIN_SIGMA",
                pair_search_window_defaults.DEFAULT_CROSS_NODE_CLOCK_MARGIN_SIGMA,
            ),
            localization_cross_node_clock_margin_max_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS",
                pair_search_window_defaults.DEFAULT_CROSS_NODE_CLOCK_MARGIN_MAX_SECONDS,
            ),
            localization_cross_node_admission_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_CROSS_NODE_ADMISSION_ENABLED",
                False,
            ),
            localization_cross_node_relative_energy_floor=_env_float(
                "MINIMAPPR_LOCALIZATION_CROSS_NODE_RELATIVE_ENERGY_FLOOR",
                0.25,
            ),
            localization_cross_node_max_extra_sensors=_env_int(
                "MINIMAPPR_LOCALIZATION_CROSS_NODE_MAX_EXTRA_SENSORS",
                4,
            ),
            localization_music_azimuth_step_deg=_env_float("MINIMAPPR_LOCALIZATION_MUSIC_AZ_STEP_DEG", 6.0),
            localization_music_elevation_step_deg=_env_float("MINIMAPPR_LOCALIZATION_MUSIC_EL_STEP_DEG", 8.0),
            localization_subspace_freq_min_hz=_env_float("MINIMAPPR_LOCALIZATION_SUBSPACE_FREQ_MIN_HZ", 300.0),
            localization_subspace_freq_max_hz=_env_float("MINIMAPPR_LOCALIZATION_SUBSPACE_FREQ_MAX_HZ", 3500.0),
            localization_planar_half_space=_env_str(
                "MINIMAPPR_LOCALIZATION_PLANAR_HALF_SPACE", DEFAULT_PLANAR_HALF_SPACE
            ),
            localization_refine_confidence_threshold=_env_float(
                "MINIMAPPR_LOCALIZATION_REFINE_CONFIDENCE_THRESHOLD",
                0.62,
            ),
            localization_single_node_solver=_env_str(
                "MINIMAPPR_LOCALIZATION_SINGLE_NODE_SOLVER", "python_cartesian"
            ).strip().lower(),
            localization_node_bearing_strength=_env_float(
                "MINIMAPPR_LOCALIZATION_NODE_BEARING_STRENGTH",
                1.0,
            ),
            localization_obs_factor_bearing_floor=_env_float(
                "MINIMAPPR_LOCALIZATION_OBS_FACTOR_BEARING_FLOOR",
                1.0,
            ),
            localization_curvature_evidence_timing_floor_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS",
                far_field_model_selection_defaults.DEFAULT_CURVATURE_EVIDENCE_TIMING_FLOOR_SECONDS,
            ),
            localization_compact_array_minimum_near_field_range_apertures=_env_float(
                "MINIMAPPR_LOCALIZATION_COMPACT_ARRAY_MINIMUM_NEAR_FIELD_RANGE_APERTURES",
                far_field_model_selection_defaults.DEFAULT_MINIMUM_NEAR_FIELD_RANGE_APERTURES,
            ),
            localization_network_curvature_guard_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_NETWORK_CURVATURE_GUARD_ENABLED",
                False,
            ),
            localization_cone_radial_std_floor_m=_env_float(
                "MINIMAPPR_LOCALIZATION_CONE_RADIAL_STD_FLOOR_M",
                CONE_RADIAL_STD_FLOOR_M,
            ),
            localization_tdoa_outlier_scale_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_TDOA_OUTLIER_SCALE_SECONDS",
                DEFAULT_TDOA_OUTLIER_SCALE_SECONDS,
            ),
            localization_sound_speed_uncertainty_fraction=_env_float(
                "MINIMAPPR_LOCALIZATION_SOUND_SPEED_UNCERTAINTY_FRACTION",
                DEFAULT_SOUND_SPEED_UNCERTAINTY_FRACTION,
            ),
            localization_assumed_sound_speed_uncertainty_fraction=_env_float(
                "MINIMAPPR_LOCALIZATION_ASSUMED_SOUND_SPEED_UNCERTAINTY_FRACTION",
                DEFAULT_ASSUMED_SOUND_SPEED_UNCERTAINTY_FRACTION,
            ),
            localization_phase_slope_max_tau_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_PHASE_SLOPE_MAX_TAU_SECONDS",
                DEFAULT_PHASE_SLOPE_MAX_TAU_SECONDS,
            ),
            localization_search_height_above_sensors_m=_env_float(
                "MINIMAPPR_LOCALIZATION_SEARCH_HEIGHT_ABOVE_SENSORS_M",
                0.0,
            ),
            localization_amplitude_ratio_strength=_env_float(
                "MINIMAPPR_LOCALIZATION_AMPLITUDE_RATIO_STRENGTH",
                0.15,
            ),
            wavelength_gating_enabled=_env_bool("MINIMAPPR_WAVELENGTH_GATING_ENABLED", True),
            wavelength_penalty_floor=_env_float("MINIMAPPR_WAVELENGTH_PENALTY_FLOOR", 0.25),
            skip_localization_for_classification=_env_bool(
                "MINIMAPPR_SKIP_LOCALIZATION_FOR_CLASSIFICATION",
                False,
            ),
            classification_audio_source=classification_audio_source,
            min_localization_confidence=_env_float(
                "MINIMAPPR_MIN_LOCALIZATION_CONFIDENCE", overhaul_defaults.DEFAULT_MIN_LOCALIZATION_CONFIDENCE
            ),
            beamformer_type=_env_str("MINIMAPPR_BEAMFORMER_TYPE", "band_split_das"),
            beamform_render_highpass_hz=_env_float("MINIMAPPR_BEAMFORM_RENDER_HIGHPASS_HZ", 100.0),
            beamform_low_crossover_width_hz=_env_float("MINIMAPPR_BEAMFORM_LOW_CROSSOVER_WIDTH_HZ", 100.0),
            beamform_high_crossover_width_min_hz=_env_float(
                "MINIMAPPR_BEAMFORM_HIGH_CROSSOVER_WIDTH_MIN_HZ",
                400.0,
            ),
            beamform_high_crossover_width_fraction=_env_float(
                "MINIMAPPR_BEAMFORM_HIGH_CROSSOVER_WIDTH_FRACTION",
                0.15,
            ),
            beamformed_classification_min_sensor_count=_env_int(
                "MINIMAPPR_BEAMFORMED_CLASSIFICATION_MIN_SENSOR_COUNT",
                2,
            ),
            beamformed_classification_confidence_margin=_env_float(
                "MINIMAPPR_BEAMFORMED_CLASSIFICATION_CONFIDENCE_MARGIN",
                0.0,
            ),
            classifier_render_high_band_reference_mic_enabled=_env_bool(
                "MINIMAPPR_CLASSIFIER_RENDER_HIGH_BAND_REFERENCE_MIC_ENABLED", False
            ),
            mvdr_diagonal_loading=_env_float("MINIMAPPR_MVDR_DIAGONAL_LOADING", 1e-3),
            classifier_diagonal_loading_scale=_env_float("MINIMAPPR_CLASSIFIER_DIAGONAL_LOADING_SCALE", 10.0),
            classifier_stage_timeout_seconds=_env_float_alias(
                (
                    "MINIMAPPR_CLASSIFIER_STAGE_TIMEOUT_SECONDS",
                    "MINIMAPPR_CLASSIFICATION_STAGE_TIMEOUT_SECONDS",
                ),
                30.0,
            ),
            pre_classification_highpass_hz=_env_float("MINIMAPPR_PRE_CLASSIFICATION_HIGHPASS_HZ", 0.0),
            pre_classification_lowpass_hz=_env_float("MINIMAPPR_PRE_CLASSIFICATION_LOWPASS_HZ", 0.0),
            gcc_phat_interp_factor=_env_int("MINIMAPPR_GCC_PHAT_INTERP_FACTOR", 4),
            localization_buffer_wait_max_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_BUFFER_WAIT_MAX_SECONDS", 0.30
            ),
            # --- coverage race fix ---
            localization_coverage_wait_all_streaming_nodes_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_COVERAGE_WAIT_ALL_STREAMING_NODES_ENABLED", True
            ),
            localization_coverage_stall_budget_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_COVERAGE_STALL_BUDGET_SECONDS", 0.5
            ),
            localization_coverage_total_cap_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_COVERAGE_TOTAL_CAP_SECONDS", 0.0
            ),
            # --- end coverage race fix ---
            localization_pair_min_covered_fraction=_env_float("MINIMAPPR_LOCALIZATION_PAIR_MIN_COVERED_FRACTION", 0.85),
            localization_pair_coverage_gap_dilation_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_PAIR_COVERAGE_GAP_DILATION_SECONDS", 0.0
            ),
            default_temperature_c=_env_float("MINIMAPPR_DEFAULT_TEMPERATURE_C", 20.0),
            default_humidity=_env_float("MINIMAPPR_DEFAULT_HUMIDITY", 0.5),
            environment_reading_max_age_seconds=_env_float("MINIMAPPR_ENVIRONMENT_READING_MAX_AGE_SECONDS", 300.0),
            site_origin_source=_env_str("MINIMAPPR_SITE_ORIGIN_SOURCE", "auto"),
            site_origin_lat=_env_float("MINIMAPPR_SITE_ORIGIN_LAT", 44.98698840878797),
            site_origin_lon=_env_float("MINIMAPPR_SITE_ORIGIN_LON", -93.2579197515542),
            site_origin_alt_m=_env_float("MINIMAPPR_SITE_ORIGIN_ALT_M", 285.75),
            coordinate_mode=_env_str("MINIMAPPR_COORDINATE_MODE", "flat"),
            classifier_routing_config_path=Path(
                _env_str("MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH", "data/classifier_routing.json")
            ),
            audio_processing_config_path=Path(
                _env_str("MINIMAPPR_AUDIO_PROCESSING_CONFIG_PATH", "data/audio_processing.json")
            ),
            birdnet_enabled=_env_bool("MINIMAPPR_BIRDNET_ENABLED", True),
            drone_head_enabled=_env_bool("MINIMAPPR_DRONE_HEAD_ENABLED", True),
            drone_head_model_path=Path(
                _env_str("MINIMAPPR_DRONE_HEAD_MODEL_PATH", "data/models/drone_head.onnx")
            ),
            drone_head_min_confidence=_env_float("MINIMAPPR_DRONE_HEAD_MIN_CONFIDENCE", 0.7),
            drone_head_min_frame_fraction=_env_float(
                "MINIMAPPR_DRONE_HEAD_MIN_FRAME_FRACTION", 0.2
            ),
            drone_head_ambient_margin=_env_float("MINIMAPPR_DRONE_HEAD_AMBIENT_MARGIN", 0.0),
            drone_head_min_mean_confidence=_env_float(
                "MINIMAPPR_DRONE_HEAD_MIN_MEAN_CONFIDENCE", 0.0
            ),
            stt_enabled=_env_bool("MINIMAPPR_STT_ENABLED", False),
            stt_model_id=_env_str("MINIMAPPR_STT_MODEL_ID", "onnx-community/moonshine-base-ONNX"),
            stt_model_cache_dir=Path(
                _env_str("MINIMAPPR_STT_MODEL_CACHE_DIR", "data/models/huggingface")
            ),
            stt_trigger_min_confidence=_env_float("MINIMAPPR_STT_TRIGGER_MIN_CONFIDENCE", 0.5),
            speech_audio_dir=Path(_env_str("MINIMAPPR_SPEECH_AUDIO_DIR", "data/speech")),
            evidence_clip_dir=_env_str("MINIMAPPR_EVIDENCE_CLIP_DIR", "") or None,
            transcript_retention_seconds=_env_float(
                "MINIMAPPR_TRANSCRIPT_RETENTION_SECONDS", 604_800.0
            ),
            omni_scan_enabled=_env_bool("MINIMAPPR_OMNI_SCAN_ENABLED", True),
            omni_scan_interval_seconds=_env_float("MINIMAPPR_OMNI_SCAN_INTERVAL_SECONDS", 30.0),
            omni_scan_window_seconds=_env_float("MINIMAPPR_OMNI_SCAN_WINDOW_SECONDS", 21.0),
            omni_scan_min_rms=_env_float("MINIMAPPR_OMNI_SCAN_MIN_RMS", 0.001),
            omni_scan_shortest_clip_seconds=_env_float("MINIMAPPR_OMNI_SCAN_SHORTEST_CLIP_SECONDS", 3.0),
            omni_scan_clearest_channel_gate_enabled=_env_bool("MINIMAPPR_OMNI_SCAN_CLEAREST_CHANNEL_GATE_ENABLED", False),
            t3t4_enabled=_env_bool("MINIMAPPR_T3T4_ENABLED", True),
            t3t4_min_confidence=_env_float("MINIMAPPR_T3T4_MIN_CONFIDENCE", 0.5),
            t3t4_min_repeats=_env_int("MINIMAPPR_T3T4_MIN_REPEATS", 3),
            t3t4_tone_band_low_hz=_env_float("MINIMAPPR_T3T4_TONE_BAND_LOW_HZ", 2700.0),
            t3t4_tone_band_high_hz=_env_float("MINIMAPPR_T3T4_TONE_BAND_HIGH_HZ", 4000.0),
            t3t4_tolerance=_env_float("MINIMAPPR_T3T4_TOLERANCE", 0.18),
            t3t4_hysteresis_hi_ratio=_env_float("MINIMAPPR_T3T4_HYSTERESIS_HI_RATIO", 5.0),
            t3t4_hysteresis_lo_ratio=_env_float("MINIMAPPR_T3T4_HYSTERESIS_LO_RATIO", 2.5),
            t3t4_pulse_level_ratio=_env_float("MINIMAPPR_T3T4_PULSE_LEVEL_RATIO", 0.4),
            yamnet_min_confidence=_env_float("MINIMAPPR_YAMNET_MIN_CONFIDENCE", 0.25),
            yamnet_input_target_rms=_env_float("MINIMAPPR_YAMNET_INPUT_TARGET_RMS", YAMNET_DEFAULT_TARGET_RMS),
            yamnet_max_input_gain=_env_float("MINIMAPPR_YAMNET_MAX_INPUT_GAIN", YAMNET_DEFAULT_MAX_INPUT_GAIN),
            classification_texture_gate_enabled=_env_bool(
                "MINIMAPPR_CLASSIFICATION_TEXTURE_GATE_ENABLED",
                True,
            ),
            classification_texture_gate_contrast_db=_env_float(
                "MINIMAPPR_CLASSIFICATION_TEXTURE_GATE_CONTRAST_DB",
                8.0,
            ),
            classification_texture_gate_flatness_min=_env_float(
                "MINIMAPPR_CLASSIFICATION_TEXTURE_GATE_FLATNESS_MIN",
                0.2,
            ),
            classification_texture_gate_confidence_factor=_env_float(
                "MINIMAPPR_CLASSIFICATION_TEXTURE_GATE_CONFIDENCE_FACTOR",
                1.0,
            ),
            classification_priority_enabled=_env_bool(
                "MINIMAPPR_CLASSIFICATION_PRIORITY_ENABLED",
                True,
            ),
            classification_priority_track_radius_m=_env_float(
                "MINIMAPPR_CLASSIFICATION_PRIORITY_TRACK_RADIUS_M",
                50.0,
            ),
            classification_priority_track_cache_seconds=_env_float(
                "MINIMAPPR_CLASSIFICATION_PRIORITY_TRACK_CACHE_SECONDS",
                1.0,
            ),
            classification_priority_buckets=_env_int(
                "MINIMAPPR_CLASSIFICATION_PRIORITY_BUCKETS",
                10,
            ),
            classification_priority_track_weight=_env_float(
                "MINIMAPPR_CLASSIFICATION_PRIORITY_TRACK_WEIGHT",
                0.35,
            ),
            classification_priority_confidence_weight=_env_float(
                "MINIMAPPR_CLASSIFICATION_PRIORITY_CONFIDENCE_WEIGHT",
                0.25,
            ),
            classification_priority_tier_weight=_env_float(
                "MINIMAPPR_CLASSIFICATION_PRIORITY_TIER_WEIGHT",
                0.15,
            ),
            classification_priority_signal_weight=_env_float(
                "MINIMAPPR_CLASSIFICATION_PRIORITY_SIGNAL_WEIGHT",
                0.15,
            ),
            classification_priority_corroboration_weight=_env_float(
                "MINIMAPPR_CLASSIFICATION_PRIORITY_CORROBORATION_WEIGHT",
                0.10,
            ),
            birdnet_trigger_min_confidence=_env_float("MINIMAPPR_BIRDNET_TRIGGER_MIN_CONFIDENCE", 0.50),
            birdnet_geo_min_confidence=_env_float("MINIMAPPR_BIRDNET_GEO_MIN_CONFIDENCE", 0.01),
            birdnet_pool_size=_env_int("MINIMAPPR_BIRDNET_POOL_SIZE", 2),
            birdnet_session_overlap_seconds=_env_float(
                "MINIMAPPR_BIRDNET_SESSION_OVERLAP_SECONDS",
                1.5,
            ),
            birdnet_batch_max_wait_seconds=_env_float(
                "MINIMAPPR_BIRDNET_BATCH_MAX_WAIT_SECONDS",
                0.5,
            ),
            birdnet_batch_max_size=_env_int("MINIMAPPR_BIRDNET_BATCH_MAX_SIZE", 16),
            birdnet_direct_inference=_env_bool("MINIMAPPR_BIRDNET_DIRECT_INFERENCE", True),
            birdnet_direct_num_threads=_env_int("MINIMAPPR_BIRDNET_DIRECT_NUM_THREADS", 4),
            # ── BirdNET+ V3.0 (Field Mode W1-birdnet-v3) ──
            birdnet_model_version=_env_str("MINIMAPPR_BIRDNET_MODEL_VERSION", "2.4"),
            birdnet_v3_model_path=Path(
                _env_str("MINIMAPPR_BIRDNET_V3_MODEL_PATH", str(DEFAULT_BIRDNET_V3_MODEL_PATH))
            ),
            birdnet_v3_labels_path=Path(
                _env_str("MINIMAPPR_BIRDNET_V3_LABELS_PATH", str(DEFAULT_BIRDNET_V3_LABELS_PATH))
            ),
            birdnet_v3_species_list_path=_env_str("MINIMAPPR_BIRDNET_V3_SPECIES_LIST_PATH", ""),
            birdnet_v3_min_window_seconds=_env_float("MINIMAPPR_BIRDNET_V3_MIN_WINDOW_SECONDS", 2.0),
            birdnet_v3_max_window_seconds=_env_float("MINIMAPPR_BIRDNET_V3_MAX_WINDOW_SECONDS", 6.0),
            birdnet_v3_window_overlap_seconds=_env_float("MINIMAPPR_BIRDNET_V3_WINDOW_OVERLAP_SECONDS", 3.0),
            birdnet_v3_max_nonfinite_sample_fraction=_env_float(
                "MINIMAPPR_BIRDNET_V3_MAX_NONFINITE_SAMPLE_FRACTION", 0.01
            ),
            birdnet_v3_pad_noise_floor_percentile=_env_float(
                "MINIMAPPR_BIRDNET_V3_PAD_NOISE_FLOOR_PERCENTILE", 10.0
            ),
            birdnet_v3_num_threads=_env_int("MINIMAPPR_BIRDNET_V3_NUM_THREADS", 4),
            # ── end BirdNET+ V3.0 ──
            # --- Field Mode W2-onset-srp ---
            localization_onset_clustering_enabled=_env_bool("MINIMAPPR_LOCALIZATION_ONSET_CLUSTERING_ENABLED", False),
            onset_analysis_pre_trigger_seconds=_env_float("MINIMAPPR_ONSET_ANALYSIS_PRE_TRIGGER_SECONDS", 0.3),
            onset_analysis_post_trigger_seconds=_env_float("MINIMAPPR_ONSET_ANALYSIS_POST_TRIGGER_SECONDS", 1.2),
            onset_buffer_wait_max_seconds=_env_float("MINIMAPPR_ONSET_BUFFER_WAIT_MAX_SECONDS", 3.0),
            onset_subband_count=_env_int("MINIMAPPR_ONSET_SUBBAND_COUNT", 32),
            onset_hop_seconds=_env_float("MINIMAPPR_ONSET_HOP_SECONDS", 0.01),
            onset_band_min_hz=_env_float("MINIMAPPR_ONSET_BAND_MIN_HZ", 500.0),
            onset_band_max_hz=_env_float("MINIMAPPR_ONSET_BAND_MAX_HZ", 12000.0),
            onset_flux_threshold_mad_multiplier=_env_float("MINIMAPPR_ONSET_FLUX_THRESHOLD_MAD_MULTIPLIER", 4.0),
            onset_min_separation_seconds=_env_float("MINIMAPPR_ONSET_MIN_SEPARATION_SECONDS", 0.04),
            onset_max_onsets_per_window=_env_int("MINIMAPPR_ONSET_MAX_ONSETS_PER_WINDOW", 16),
            onset_frame_seconds=_env_float("MINIMAPPR_ONSET_FRAME_SECONDS", 0.08),
            onset_frame_pre_roll_seconds=_env_float("MINIMAPPR_ONSET_FRAME_PRE_ROLL_SECONDS", 0.01),
            onset_active_band_snr_db=_env_float("MINIMAPPR_ONSET_ACTIVE_BAND_SNR_DB", 6.0),
            onset_narrowband_bandwidth_hz=_env_float("MINIMAPPR_ONSET_NARROWBAND_BANDWIDTH_HZ", 300.0),
            onset_srp_azimuth_step_deg=_env_float("MINIMAPPR_ONSET_SRP_AZIMUTH_STEP_DEG", 2.0),
            onset_srp_elevation_step_deg=_env_float("MINIMAPPR_ONSET_SRP_ELEVATION_STEP_DEG", 10.0),
            onset_srp_grid_min_range_m=_env_float("MINIMAPPR_ONSET_SRP_GRID_MIN_RANGE_M", 1.0),
            onset_srp_grid_max_range_m=_env_float("MINIMAPPR_ONSET_SRP_GRID_MAX_RANGE_M", 300.0),
            onset_srp_grid_ring_count=_env_int("MINIMAPPR_ONSET_SRP_GRID_RING_COUNT", 40),
            onset_srp_peaks_per_frame=_env_int("MINIMAPPR_ONSET_SRP_PEAKS_PER_FRAME", 3),
            onset_srp_peak_min_relative_height=_env_float("MINIMAPPR_ONSET_SRP_PEAK_MIN_RELATIVE_HEIGHT", 0.6),
            onset_cluster_radius_m=_env_float("MINIMAPPR_ONSET_CLUSTER_RADIUS_M", 3.0),
            onset_cluster_range_fraction=_env_float("MINIMAPPR_ONSET_CLUSTER_RANGE_FRACTION", 0.2),
            onset_cluster_angle_deg=_env_float("MINIMAPPR_ONSET_CLUSTER_ANGLE_DEG", 10.0),
            onset_cluster_min_weight_fraction=_env_float("MINIMAPPR_ONSET_CLUSTER_MIN_WEIGHT_FRACTION", 0.15),
            onset_cluster_max_count=_env_int("MINIMAPPR_ONSET_CLUSTER_MAX_COUNT", 4),
            onset_echo_min_lag_seconds=_env_float("MINIMAPPR_ONSET_ECHO_MIN_LAG_SECONDS", 0.003),
            onset_echo_max_lag_seconds=_env_float("MINIMAPPR_ONSET_ECHO_MAX_LAG_SECONDS", 0.03),
            onset_echo_min_independent_fraction=_env_float("MINIMAPPR_ONSET_ECHO_MIN_INDEPENDENT_FRACTION", 0.5),
            onset_level_consistency_margin_db=_env_float("MINIMAPPR_ONSET_LEVEL_CONSISTENCY_MARGIN_DB", 8.0),
            onset_persistence_min_independent_onsets=_env_int("MINIMAPPR_ONSET_PERSISTENCE_MIN_INDEPENDENT_ONSETS", 2),
            onset_dedupe_ttl_seconds=_env_float("MINIMAPPR_ONSET_DEDUPE_TTL_SECONDS", 6.0),
            # --- Field Mode S-fixes onset ---
            onset_frame_max_intra_node_weight_share=_env_float("MINIMAPPR_ONSET_FRAME_MAX_INTRA_NODE_WEIGHT_SHARE", 0.35),
            onset_srp_node_grid_ring_count=_env_int("MINIMAPPR_ONSET_SRP_NODE_GRID_RING_COUNT", 8),
            onset_srp_node_grid_min_range_m=_env_float("MINIMAPPR_ONSET_SRP_NODE_GRID_MIN_RANGE_M", 0.5),
            onset_srp_node_grid_max_range_m=_env_float("MINIMAPPR_ONSET_SRP_NODE_GRID_MAX_RANGE_M", 8.0),
            onset_srp_node_grid_azimuth_step_deg=_env_float("MINIMAPPR_ONSET_SRP_NODE_GRID_AZIMUTH_STEP_DEG", 5.0),
            onset_srp_node_grid_elevation_step_deg=_env_float("MINIMAPPR_ONSET_SRP_NODE_GRID_ELEVATION_STEP_DEG", 10.0),
            onset_ground_prior_enabled=_env_bool("MINIMAPPR_ONSET_GROUND_PRIOR_ENABLED", True),
            onset_node_height_above_ground_m=_env_float("MINIMAPPR_ONSET_NODE_HEIGHT_ABOVE_GROUND_M", 1.5),
            onset_source_max_height_above_ground_m=_env_float("MINIMAPPR_ONSET_SOURCE_MAX_HEIGHT_ABOVE_GROUND_M", 50.0),
            onset_planar_layout_max_flatness_ratio=_env_float("MINIMAPPR_ONSET_PLANAR_LAYOUT_MAX_FLATNESS_RATIO", 0.1),
            onset_height_mirror_min_score_ratio=_env_float("MINIMAPPR_ONSET_HEIGHT_MIRROR_MIN_SCORE_RATIO", 1.05),
            onset_range_profile_enabled=_env_bool("MINIMAPPR_ONSET_RANGE_PROFILE_ENABLED", True),
            onset_range_profile_min_range_m=_env_float("MINIMAPPR_ONSET_RANGE_PROFILE_MIN_RANGE_M", 0.5),
            onset_range_profile_max_range_m=_env_float("MINIMAPPR_ONSET_RANGE_PROFILE_MAX_RANGE_M", 1000.0),
            onset_range_profile_sample_count=_env_int("MINIMAPPR_ONSET_RANGE_PROFILE_SAMPLE_COUNT", 96),
            onset_range_profile_cone_half_angle_deg=_env_float("MINIMAPPR_ONSET_RANGE_PROFILE_CONE_HALF_ANGLE_DEG", 3.0),
            onset_range_profile_cone_step_deg=_env_float("MINIMAPPR_ONSET_RANGE_PROFILE_CONE_STEP_DEG", 1.0),
            onset_range_profile_support_ratio=_env_float("MINIMAPPR_ONSET_RANGE_PROFILE_SUPPORT_RATIO", 0.9),
            onset_range_observable_max_interval_ratio=_env_float("MINIMAPPR_ONSET_RANGE_OBSERVABLE_MAX_INTERVAL_RATIO", 2.0),
            onset_range_observable_interval_floor_aperture_fraction=_env_float("MINIMAPPR_ONSET_RANGE_OBSERVABLE_INTERVAL_FLOOR_APERTURE_FRACTION", 0.5),
            onset_near_node_level_tolerance_db=_env_float("MINIMAPPR_ONSET_NEAR_NODE_LEVEL_TOLERANCE_DB", 10.0),
            onset_same_source_max_tdoa_difference_seconds=_env_float(
                "MINIMAPPR_ONSET_SAME_SOURCE_MAX_TDOA_DIFFERENCE_SECONDS", 0.0015
            ),
            onset_compact_array_max_aperture_m=_env_float(
                "MINIMAPPR_ONSET_COMPACT_ARRAY_MAX_APERTURE_M",
                far_field_model_selection_defaults.COMPACT_ARRAY_MAX_APERTURE_M,
            ),
            # --- end Field Mode S-fixes onset ---
            # --- end Field Mode W2-onset-srp ---
            # --- Field Mode W3-attribution ---
            onset_attribution_enabled=_env_bool("MINIMAPPR_ONSET_ATTRIBUTION_ENABLED", False),
            onset_attribution_audible_snr_db=_env_float("MINIMAPPR_ONSET_ATTRIBUTION_AUDIBLE_SNR_DB", 3.0),
            onset_attribution_dominance_margin_db=_env_float("MINIMAPPR_ONSET_ATTRIBUTION_DOMINANCE_MARGIN_DB", 10.0),
            onset_attribution_spreading_tolerance_db=_env_float(
                "MINIMAPPR_ONSET_ATTRIBUTION_SPREADING_TOLERANCE_DB", 6.0
            ),
            onset_attribution_loco_enabled=_env_bool("MINIMAPPR_ONSET_ATTRIBUTION_LOCO_ENABLED", True),
            onset_attribution_loco_max_reruns_per_window=_env_int(
                "MINIMAPPR_ONSET_ATTRIBUTION_LOCO_MAX_RERUNS_PER_WINDOW", 4
            ),
            onset_attribution_loco_min_confidence=_env_float("MINIMAPPR_ONSET_ATTRIBUTION_LOCO_MIN_CONFIDENCE", 0.3),
            onset_attribution_loco_label_margin=_env_float("MINIMAPPR_ONSET_ATTRIBUTION_LOCO_LABEL_MARGIN", 0.1),
            onset_attribution_loco_collapse_ratio=_env_float("MINIMAPPR_ONSET_ATTRIBUTION_LOCO_COLLAPSE_RATIO", 0.5),
            onset_attribution_loco_stft_frame_seconds=_env_float(
                "MINIMAPPR_ONSET_ATTRIBUTION_LOCO_STFT_FRAME_SECONDS", 0.02
            ),
            onset_attribution_loco_noise_floor_percentile=_env_float(
                "MINIMAPPR_ONSET_ATTRIBUTION_LOCO_NOISE_FLOOR_PERCENTILE", 20.0
            ),
            onset_attribution_loco_mask_active_snr_db=_env_float(
                "MINIMAPPR_ONSET_ATTRIBUTION_LOCO_MASK_ACTIVE_SNR_DB", 6.0
            ),
            onset_attribution_loco_mask_release_seconds=_env_float(
                "MINIMAPPR_ONSET_ATTRIBUTION_LOCO_MASK_RELEASE_SECONDS", 0.05
            ),
            onset_attribution_loco_mask_max_seconds=_env_float("MINIMAPPR_ONSET_ATTRIBUTION_LOCO_MASK_MAX_SECONDS", 1.0),
            onset_attribution_loco_mask_band_padding_hz=_env_float(
                "MINIMAPPR_ONSET_ATTRIBUTION_LOCO_MASK_BAND_PADDING_HZ", 150.0
            ),
            onset_attribution_promote_band_distinct_tentative=_env_bool(
                "MINIMAPPR_ONSET_ATTRIBUTION_PROMOTE_BAND_DISTINCT_TENTATIVE", True
            ),
            onset_window_label_reconciliation_enabled=_env_bool(
                "MINIMAPPR_ONSET_WINDOW_LABEL_RECONCILIATION_ENABLED", False
            ),
            onset_window_label_reconciliation_timeout_seconds=_env_float(
                "MINIMAPPR_ONSET_WINDOW_LABEL_RECONCILIATION_TIMEOUT_SECONDS", 2.0
            ),
            onset_sibling_report_max_per_analysis_window=_env_int(
                "MINIMAPPR_ONSET_SIBLING_REPORT_MAX_PER_ANALYSIS_WINDOW",
                DEFAULT_MAX_REPORTED_SIBLINGS_PER_ANALYSIS_WINDOW,
            ),
            localization_collinear_mirror_max_aspect_ratio=_env_float(
                "MINIMAPPR_LOCALIZATION_COLLINEAR_MIRROR_MAX_ASPECT_RATIO", 0.2
            ),
            trigger_noise_floor_relative_enabled=_env_bool("MINIMAPPR_TRIGGER_NOISE_FLOOR_RELATIVE_ENABLED", True),
            trigger_noise_floor_relative_snr_db=_env_float(
                "MINIMAPPR_TRIGGER_NOISE_FLOOR_RELATIVE_SNR_DB",
                overhaul_defaults.DEFAULT_NOISE_FLOOR_RELATIVE_TRIGGER_SNR_DB,
            ),
            trigger_noise_floor_rise_seconds=_env_float("MINIMAPPR_TRIGGER_NOISE_FLOOR_RISE_SECONDS", 20.0),
            trigger_noise_floor_fall_seconds=_env_float("MINIMAPPR_TRIGGER_NOISE_FLOOR_FALL_SECONDS", 0.5),
            trigger_noise_floor_warmup_seconds=_env_float("MINIMAPPR_TRIGGER_NOISE_FLOOR_WARMUP_SECONDS", 1.0),
            trigger_noise_floor_minimum_rms=_env_float("MINIMAPPR_TRIGGER_NOISE_FLOOR_MINIMUM_RMS", 1e-5),
            trigger_noise_floor_fluctuation_multiplier=_env_float(
                "MINIMAPPR_TRIGGER_NOISE_FLOOR_FLUCTUATION_MULTIPLIER", 1.5
            ),
            trigger_noise_floor_median_channel_level_enabled=_env_bool(
                "MINIMAPPR_TRIGGER_NOISE_FLOOR_MEDIAN_CHANNEL_LEVEL_ENABLED", True
            ),
            trigger_cross_channel_similarity_enabled=_env_bool(
                "MINIMAPPR_TRIGGER_CROSS_CHANNEL_SIMILARITY_ENABLED", True
            ),
            trigger_short_block_excess_enabled=_env_bool("MINIMAPPR_TRIGGER_SHORT_BLOCK_EXCESS_ENABLED", False),
            trigger_short_block_seconds=_env_float(
                "MINIMAPPR_TRIGGER_SHORT_BLOCK_SECONDS", overhaul_defaults.DEFAULT_TRIGGER_SHORT_BLOCK_SECONDS
            ),
            # --- end Field Mode W3-attribution ---
            detection_min_confidence=_env_float("MINIMAPPR_DETECTION_MIN_CONFIDENCE", 0.4),
            cop_detections_max_items=_env_int("MINIMAPPR_COP_DETECTIONS_MAX_ITEMS", 150),
            cop_tracks_max_items=_env_int("MINIMAPPR_COP_TRACKS_MAX_ITEMS", 150),
            cop_detections_max_age_seconds=_env_float("MINIMAPPR_COP_DETECTIONS_MAX_AGE_SECONDS", 86_400.0),
            cop_tracks_max_age_seconds=_env_float("MINIMAPPR_COP_TRACKS_MAX_AGE_SECONDS", 86_400.0),
            heuristic_ambient_rms_threshold=_env_float("MINIMAPPR_HEURISTIC_AMBIENT_RMS_THRESHOLD", 0.01),
            heuristic_impulse_crest_threshold=_env_float("MINIMAPPR_HEURISTIC_IMPULSE_CREST_THRESHOLD", 10.0),
            heuristic_impulse_bandwidth_threshold_hz=_env_float(
                "MINIMAPPR_HEURISTIC_IMPULSE_BANDWIDTH_THRESHOLD_HZ",
                1200.0,
            ),
            heuristic_bird_centroid_min_hz=_env_float("MINIMAPPR_HEURISTIC_BIRD_CENTROID_MIN_HZ", 2200.0),
            heuristic_bird_zcr_min=_env_float("MINIMAPPR_HEURISTIC_BIRD_ZCR_MIN", 0.12),
            heuristic_speech_centroid_min_hz=_env_float("MINIMAPPR_HEURISTIC_SPEECH_CENTROID_MIN_HZ", 200.0),
            heuristic_speech_centroid_max_hz=_env_float("MINIMAPPR_HEURISTIC_SPEECH_CENTROID_MAX_HZ", 2200.0),
            heuristic_speech_zcr_min=_env_float("MINIMAPPR_HEURISTIC_SPEECH_ZCR_MIN", 0.04),
            heuristic_speech_zcr_max=_env_float("MINIMAPPR_HEURISTIC_SPEECH_ZCR_MAX", 0.2),
            heuristic_speech_flatness_max=_env_float("MINIMAPPR_HEURISTIC_SPEECH_FLATNESS_MAX", 0.75),
            heuristic_machine_centroid_max_hz=_env_float("MINIMAPPR_HEURISTIC_MACHINE_CENTROID_MAX_HZ", 450.0),
            heuristic_machine_flatness_max=_env_float("MINIMAPPR_HEURISTIC_MACHINE_FLATNESS_MAX", 0.55),
            heuristic_unknown_min_score=_env_float("MINIMAPPR_HEURISTIC_UNKNOWN_MIN_SCORE", 0.2),
            heuristic_unknown_score=_env_float("MINIMAPPR_HEURISTIC_UNKNOWN_SCORE", 0.6),
            association_distance_m=_env_float("MINIMAPPR_ASSOCIATION_DISTANCE_M", 8.0),
            association_max_gate_m=_env_float("MINIMAPPR_ASSOCIATION_MAX_GATE_M", 32.0),
            association_chi2_gate=_env_float("MINIMAPPR_ASSOCIATION_CHI2_GATE", 9.0),
            association_gate_scales_with_covariance_enabled=_env_bool(
                "MINIMAPPR_ASSOCIATION_GATE_SCALES_WITH_COVARIANCE_ENABLED", False
            ),
            track_stale_seconds=_env_float("MINIMAPPR_TRACK_STALE_SECONDS", 20.0),
            tracking_filter=_env_str("MINIMAPPR_TRACKING_FILTER", "kalman"),
            kalman_process_noise=_env_float("MINIMAPPR_KALMAN_PROCESS_NOISE", 2.0),
            kalman_measurement_noise=_env_float("MINIMAPPR_KALMAN_MEASUREMENT_NOISE", 1.5),
            kalman_initial_position_variance=_env_float(
                "MINIMAPPR_KALMAN_INITIAL_POSITION_VARIANCE",
                4.0,
            ),
            kalman_initial_velocity_variance=_env_float(
                "MINIMAPPR_KALMAN_INITIAL_VELOCITY_VARIANCE",
                16.0,
            ),
            linear_position_alpha=_env_float("MINIMAPPR_LINEAR_POSITION_ALPHA", 0.4),
            linear_velocity_alpha=_env_float("MINIMAPPR_LINEAR_VELOCITY_ALPHA", 0.5),
            tqi_weight_confidence=_env_float("MINIMAPPR_TQI_WEIGHT_CONFIDENCE", 0.3),
            tqi_weight_corroboration=_env_float("MINIMAPPR_TQI_WEIGHT_CORROBORATION", 0.3),
            tqi_weight_recency=_env_float("MINIMAPPR_TQI_WEIGHT_RECENCY", 0.2),
            tqi_weight_sensor=_env_float("MINIMAPPR_TQI_WEIGHT_SENSOR", 0.2),
            track_drop_multiplier=_env_float("MINIMAPPR_TRACK_DROP_MULTIPLIER", 3.0),
            track_reap_multiplier=_env_float("MINIMAPPR_TRACK_REAP_MULTIPLIER", 5.0),
            # --- Field Mode W2-tracker ---
            tracking_perched_position_diffusion_m2_per_second=_env_float("MINIMAPPR_TRACKING_PERCHED_POSITION_DIFFUSION_M2_PER_SECOND", 0.05),
            tracking_perched_relocation_snap_distance_m=_env_float("MINIMAPPR_TRACKING_PERCHED_RELOCATION_SNAP_DISTANCE_M", 6.0),
            tracking_perched_relocation_gate_max_m=_env_float("MINIMAPPR_TRACKING_PERCHED_RELOCATION_GATE_MAX_M", 30.0),
            tracking_perched_relocation_min_silence_seconds=_env_float("MINIMAPPR_TRACKING_PERCHED_RELOCATION_MIN_SILENCE_SECONDS", 2.0),
            tracking_perched_relocation_ghost_seconds=_env_float("MINIMAPPR_TRACKING_PERCHED_RELOCATION_GHOST_SECONDS", 30.0),
            tracking_species_log_odds_enabled=_env_bool("MINIMAPPR_TRACKING_SPECIES_LOG_ODDS_ENABLED", False),
            tracking_species_log_odds_label_categories=_env_str("MINIMAPPR_TRACKING_SPECIES_LOG_ODDS_LABEL_CATEGORIES", "wildlife"),
            tracking_species_log_odds_prior_probability=_env_float("MINIMAPPR_TRACKING_SPECIES_LOG_ODDS_PRIOR_PROBABILITY", 0.1),
            tracking_species_log_odds_per_update_cap=_env_float("MINIMAPPR_TRACKING_SPECIES_LOG_ODDS_PER_UPDATE_CAP", 3.0),
            tracking_species_log_odds_total_cap=_env_float("MINIMAPPR_TRACKING_SPECIES_LOG_ODDS_TOTAL_CAP", 6.0),
            tracking_species_log_odds_evidence_top_k=_env_int("MINIMAPPR_TRACKING_SPECIES_LOG_ODDS_EVIDENCE_TOP_K", 3),
            tracking_species_display_min_belief=_env_float("MINIMAPPR_TRACKING_SPECIES_DISPLAY_MIN_BELIEF", 0.5),
            tracking_species_belief_exposed_top_n=_env_int("MINIMAPPR_TRACKING_SPECIES_BELIEF_EXPOSED_TOP_N", 5),
            tracking_partial_constraint_binding_enabled=_env_bool("MINIMAPPR_TRACKING_PARTIAL_CONSTRAINT_BINDING_ENABLED", False),
            tracking_partial_binding_window_seconds=_env_float("MINIMAPPR_TRACKING_PARTIAL_BINDING_WINDOW_SECONDS", 25.0),
            tracking_partial_binding_bearing_sigma_deg=_env_float("MINIMAPPR_TRACKING_PARTIAL_BINDING_BEARING_SIGMA_DEG", 10.0),
            tracking_partial_binding_hyperbola_sigma_m=_env_float("MINIMAPPR_TRACKING_PARTIAL_BINDING_HYPERBOLA_SIGMA_M", 2.0),
            tracking_partial_binding_snr_level_margin_db=_env_float("MINIMAPPR_TRACKING_PARTIAL_BINDING_SNR_LEVEL_MARGIN_DB", 7.0),
            tracking_partial_binding_max_normalized_residual=_env_float("MINIMAPPR_TRACKING_PARTIAL_BINDING_MAX_NORMALIZED_RESIDUAL", 3.0),
            tracking_partial_binding_species_top_k=_env_int("MINIMAPPR_TRACKING_PARTIAL_BINDING_SPECIES_TOP_K", 3),
            tracking_partial_binding_soft_update_gain=_env_float("MINIMAPPR_TRACKING_PARTIAL_BINDING_SOFT_UPDATE_GAIN", 0.3),
            tracking_partial_binding_ambiguity_score_ratio=_env_float("MINIMAPPR_TRACKING_PARTIAL_BINDING_AMBIGUITY_SCORE_RATIO", 0.5),
            birdnet_two_threshold_enabled=_env_bool("MINIMAPPR_BIRDNET_TWO_THRESHOLD_ENABLED", False),
            birdnet_localize_to_track_min_confidence=_env_float("MINIMAPPR_BIRDNET_LOCALIZE_TO_TRACK_MIN_CONFIDENCE", 0.15),
            # --- end Field Mode W2-tracker ---
            # --- Field Mode W3-birdnet-cutover ---
            birdnet_v3_trigger_min_confidence=_env_float(
                "MINIMAPPR_BIRDNET_V3_TRIGGER_MIN_CONFIDENCE", BIRDNET_V3_DEFAULT_TRIGGER_MIN_CONFIDENCE
            ),
            birdnet_v3_localize_to_track_min_confidence=_env_float(
                "MINIMAPPR_BIRDNET_V3_LOCALIZE_TO_TRACK_MIN_CONFIDENCE", BIRDNET_V3_DEFAULT_LOCALIZE_TO_TRACK_MIN_CONFIDENCE
            ),
            birdnet_v3_species_display_min_belief=_env_float(
                "MINIMAPPR_BIRDNET_V3_SPECIES_DISPLAY_MIN_BELIEF", BIRDNET_V3_DEFAULT_SPECIES_DISPLAY_MIN_BELIEF
            ),
            birdnet_v3_label_migration_enabled=_env_bool("MINIMAPPR_BIRDNET_V3_LABEL_MIGRATION_ENABLED", True),
            birdnet_two_threshold_require_tracker_companions=_env_bool(
                "MINIMAPPR_BIRDNET_TWO_THRESHOLD_REQUIRE_TRACKER_COMPANIONS", False
            ),
            # --- end Field Mode W3-birdnet-cutover ---
            # --- Field Mode W3-entity ---
            entity_reporting_enabled=_env_bool("MINIMAPPR_ENTITY_REPORTING_ENABLED", True),
            entity_reporting_label_categories=_env_str("MINIMAPPR_ENTITY_REPORTING_LABEL_CATEGORIES", "wildlife"),
            entity_absorption_window_seconds=_env_float("MINIMAPPR_ENTITY_ABSORPTION_WINDOW_SECONDS", 60.0),
            entity_absorption_max_fix_distance_m=_env_float("MINIMAPPR_ENTITY_ABSORPTION_MAX_FIX_DISTANCE_M", 12.0),
            entity_absorption_max_node_distance_m=_env_float("MINIMAPPR_ENTITY_ABSORPTION_MAX_NODE_DISTANCE_M", 50.0),
            entity_absorption_max_bearing_difference_deg=_env_float("MINIMAPPR_ENTITY_ABSORPTION_MAX_BEARING_DIFFERENCE_DEG", 20.0),
            entity_pinpointed_max_horizontal_uncertainty_m=_env_float("MINIMAPPR_ENTITY_PINPOINTED_MAX_HORIZONTAL_UNCERTAINTY_M", 15.0),
            entity_spatial_state_hold_seconds=_env_float("MINIMAPPR_ENTITY_SPATIAL_STATE_HOLD_SECONDS", 120.0),
            entity_expiry_seconds=_env_float("MINIMAPPR_ENTITY_EXPIRY_SECONDS", 300.0),
            entity_bearing_default_half_width_deg=_env_float("MINIMAPPR_ENTITY_BEARING_DEFAULT_HALF_WIDTH_DEG", 15.0),
            entity_bearing_min_half_width_deg=_env_float("MINIMAPPR_ENTITY_BEARING_MIN_HALF_WIDTH_DEG", 5.0),
            entity_bearing_max_half_width_deg=_env_float("MINIMAPPR_ENTITY_BEARING_MAX_HALF_WIDTH_DEG", 45.0),
            entity_uncertainty_sigma_multiplier=_env_float("MINIMAPPR_ENTITY_UNCERTAINTY_SIGMA_MULTIPLIER", 2.0),
            entity_notification_grace_seconds=_env_float("MINIMAPPR_ENTITY_NOTIFICATION_GRACE_SECONDS", 4.0),
            entity_maintenance_interval_seconds=_env_float("MINIMAPPR_ENTITY_MAINTENANCE_INTERVAL_SECONDS", 1.0),
            entity_max_tracked_entities=_env_int("MINIMAPPR_ENTITY_MAX_TRACKED_ENTITIES", 512),
            # --- end Field Mode W3-entity ---
            # --- Field Mode S-fixes tracking ---
            tracking_species_association_gate_enabled=_env_bool("MINIMAPPR_TRACKING_SPECIES_ASSOCIATION_GATE_ENABLED", True),
            tracking_species_association_confident_probability=_env_float(
                "MINIMAPPR_TRACKING_SPECIES_ASSOCIATION_CONFIDENT_PROBABILITY", 0.5
            ),
            tracking_species_association_detection_claim_probability=_env_float(
                "MINIMAPPR_TRACKING_SPECIES_ASSOCIATION_DETECTION_CLAIM_PROBABILITY", 0.15
            ),
            tracking_perched_concurrent_perch_guard_enabled=_env_bool(
                "MINIMAPPR_TRACKING_PERCHED_CONCURRENT_PERCH_GUARD_ENABLED", True
            ),
            tracking_perched_concurrent_activity_seconds=_env_float(
                "MINIMAPPR_TRACKING_PERCHED_CONCURRENT_ACTIVITY_SECONDS", 30.0
            ),
            entity_absorption_min_species_belief=_env_float("MINIMAPPR_ENTITY_ABSORPTION_MIN_SPECIES_BELIEF", 0.3),
            entity_absorption_covariance_gate_enabled=_env_bool("MINIMAPPR_ENTITY_ABSORPTION_COVARIANCE_GATE_ENABLED", True),
            entity_absorption_chi2_gate=_env_float("MINIMAPPR_ENTITY_ABSORPTION_CHI2_GATE", 9.21),
            entity_absorption_min_fix_distance_m=_env_float("MINIMAPPR_ENTITY_ABSORPTION_MIN_FIX_DISTANCE_M", 3.0),
            entity_concurrent_fix_window_seconds=_env_float("MINIMAPPR_ENTITY_CONCURRENT_FIX_WINDOW_SECONDS", 2.0),
            entity_bearing_evidence_absorption_enabled=_env_bool("MINIMAPPR_ENTITY_BEARING_EVIDENCE_ABSORPTION_ENABLED", True),
            entity_canonical_row_fused_position_enabled=_env_bool(
                "MINIMAPPR_ENTITY_CANONICAL_ROW_FUSED_POSITION_ENABLED", True
            ),
            # --- end Field Mode S-fixes tracking ---
            fusion_worker_count=_env_int("MINIMAPPR_FUSION_WORKER_COUNT", 2),
            fusion_event_queue_size=_env_int("MINIMAPPR_FUSION_EVENT_QUEUE_SIZE", 512),
            fusion_localization_queue_size=_env_int("MINIMAPPR_FUSION_LOCALIZATION_QUEUE_SIZE", 1024),
            fusion_classification_queue_size=_env_int("MINIMAPPR_FUSION_CLASSIFICATION_QUEUE_SIZE", 64),
            fusion_rules_queue_size=_env_int("MINIMAPPR_FUSION_RULES_QUEUE_SIZE", 512),
            birdnet_chunked_dispatch_enabled=_env_bool("MINIMAPPR_BIRDNET_CHUNKED_DISPATCH_ENABLED", False),
            birdnet_chunk_overlap_seconds=_env_float("MINIMAPPR_BIRDNET_CHUNK_OVERLAP_SECONDS", 2.0),
            birdnet_chunk_max_retries_per_chunk=_env_int("MINIMAPPR_BIRDNET_CHUNK_MAX_RETRIES_PER_CHUNK", 1),
            birdnet_chunk_min_retry_progress_seconds=_env_float(
                "MINIMAPPR_BIRDNET_CHUNK_MIN_RETRY_PROGRESS_SECONDS",
                8.0,
            ),
            birdnet_chunk_retry_on_classifier_error=_env_bool(
                "MINIMAPPR_BIRDNET_CHUNK_RETRY_ON_CLASSIFIER_ERROR",
                False,
            ),
            cluster_aware_localization=_env_bool("MINIMAPPR_CLUSTER_AWARE_LOCALIZATION", True),
            drop_on_backpressure=_env_bool("MINIMAPPR_FUSION_DROP_ON_BACKPRESSURE", True),
            fusion_backpressure_drop_policy=_env_str(
                "MINIMAPPR_FUSION_BACKPRESSURE_DROP_POLICY",
                "oldest",
            ),
            fusion_report_window_localized_emission_cap=_env_int(
                "MINIMAPPR_FUSION_REPORT_WINDOW_LOCALIZED_EMISSION_CAP",
                3,
            ),
            gps_2d_altitude_mode=_env_str("MINIMAPPR_GPS_2D_ALTITUDE_MODE", "site_origin"),
            fusion_offline_replay_mode=_env_bool("MINIMAPPR_FUSION_OFFLINE_REPLAY_MODE", False),
            sensor_energy_threshold_multiplier=_env_float("MINIMAPPR_SENSOR_ENERGY_THRESHOLD_MULTIPLIER", 0.45),
            fallback_localization_confidence=_env_float("MINIMAPPR_FALLBACK_LOCALIZATION_CONFIDENCE", 0.25),
            reporting_window_seconds=_env_float("MINIMAPPR_REPORTING_WINDOW_SECONDS", 30.0),
            omni_suppression_scope=_env_str("MINIMAPPR_OMNI_SUPPRESSION_SCOPE", "site"),
            omni_suppression_max_distance_m=_env_float("MINIMAPPR_OMNI_SUPPRESSION_MAX_DISTANCE_M", 0.0),
            taxonomy_refresh_interval_seconds=_env_float("MINIMAPPR_TAXONOMY_REFRESH_INTERVAL_SECONDS", 10.0),
            retention_permanent_labels=_env_list(
                "MINIMAPPR_RETENTION_PERMANENT_LABELS",
                ("gunshot", "explosion", "artillery", "fusillade"),
            ),
            retention_long_security_confidence=_env_float("MINIMAPPR_RETENTION_LONG_SECURITY_CONFIDENCE", 0.6),
            cleanup_interval_seconds=_env_float("MINIMAPPR_CLEANUP_INTERVAL_SECONDS", 15.0),
            sqlite_maintenance_interval_seconds=_env_float(
                "MINIMAPPR_SQLITE_MAINTENANCE_INTERVAL_SECONDS", 3600.0
            ),
            retention_policy_rows_per_cycle=_env_int("MINIMAPPR_RETENTION_POLICY_ROWS_PER_CYCLE", 500),
            snippet_orphan_sweep_interval_seconds=_env_float(
                "MINIMAPPR_SNIPPET_ORPHAN_SWEEP_INTERVAL_SECONDS", 3600.0
            ),
            node_degraded_after_seconds=_env_float("MINIMAPPR_NODE_DEGRADED_AFTER_SECONDS", 15.0),
            node_offline_after_seconds=_env_float("MINIMAPPR_NODE_OFFLINE_AFTER_SECONDS", 45.0),
            legacy_ingest_fallback_position_m=_env_vec3_optional(
                "MINIMAPPR_LEGACY_INGEST_FALLBACK_POSITION_M", (0.0, 0.0, 0.0)
            ),
            event_stale_seconds=_env_float("MINIMAPPR_EVENT_STALE_SECONDS", 30.0),
            retention_ephemeral_seconds=_env_int("MINIMAPPR_RETENTION_EPHEMERAL_SECONDS", 900),
            retention_short_seconds=_env_int("MINIMAPPR_RETENTION_SHORT_SECONDS", 86_400),
            retention_long_seconds=_env_int("MINIMAPPR_RETENTION_LONG_SECONDS", 63_072_000),
            retention_experiment_seconds=_env_int("MINIMAPPR_RETENTION_EXPERIMENT_SECONDS", 21_600),
            retention_bit_reports_seconds=_env_int("MINIMAPPR_RETENTION_BIT_REPORTS_SECONDS", 604_800),
            retention_audio_outages_seconds=_env_int("MINIMAPPR_RETENTION_AUDIO_OUTAGES_SECONDS", 7_776_000),
            retention_detection_list_changes_seconds=_env_int(
                "MINIMAPPR_RETENTION_DETECTION_LIST_CHANGES_SECONDS",
                storage_limit_defaults.DEFAULT_DETECTION_LIST_CHANGES_RETENTION_SECONDS,
            ),
            detection_list_changes_kept=_env_int(
                "MINIMAPPR_DETECTION_LIST_CHANGES_KEPT", storage_limit_defaults.DEFAULT_DETECTION_LIST_CHANGES_KEPT
            ),
            sqlite_journal_size_limit_bytes=_env_int(
                "MINIMAPPR_SQLITE_JOURNAL_SIZE_LIMIT_BYTES",
                storage_limit_defaults.DEFAULT_SQLITE_JOURNAL_SIZE_LIMIT_BYTES,
            ),
            review_queue_clock_tolerance_seconds=_env_float(
                "MINIMAPPR_REVIEW_QUEUE_CLOCK_TOLERANCE_SECONDS", DEFAULT_REVIEW_QUEUE_CLOCK_TOLERANCE_SECONDS
            ),
            analytics_read_connections=_env_int(
                "MINIMAPPR_ANALYTICS_READ_CONNECTIONS", storage_limit_defaults.DEFAULT_ANALYTICS_READ_CONNECTIONS
            ),
            analytics_light_request_calls=_env_int(
                "MINIMAPPR_ANALYTICS_LIGHT_REQUEST_CALLS", storage_limit_defaults.DEFAULT_ANALYTICS_LIGHT_REQUEST_CALLS
            ),
            calls_named_in_a_page_cursor=_env_int(
                "MINIMAPPR_CALLS_NAMED_IN_A_PAGE_CURSOR", storage_limit_defaults.DEFAULT_CALLS_NAMED_IN_A_PAGE_CURSOR
            ),
            retention_pings_seconds=_env_int("MINIMAPPR_RETENTION_PINGS_SECONDS", 86_400),
            retention_track_updates_seconds=_env_int("MINIMAPPR_RETENTION_TRACK_UPDATES_SECONDS", 604_800),
            retention_alerts_seconds=_env_int("MINIMAPPR_RETENTION_ALERTS_SECONDS", 2_592_000),
            retention_environment_seconds=_env_int("MINIMAPPR_RETENTION_ENVIRONMENT_SECONDS", 604_800),
            retention_dropped_tracks_seconds=_env_int("MINIMAPPR_RETENTION_DROPPED_TRACKS_SECONDS", 604_800),
            federation_enabled=_env_bool("MINIMAPPR_FEDERATION_ENABLED", False),
            federation_server_id=_env_str("MINIMAPPR_FEDERATION_SERVER_ID", "srv-local"),
            federation_peers_config_path=peers_config_path,
            federation_peers=peers,
            federation_publish_interval_seconds=_env_float("MINIMAPPR_FEDERATION_PUBLISH_INTERVAL_SECONDS", 1.0),
            federation_heartbeat_interval_seconds=_env_float("MINIMAPPR_FEDERATION_HEARTBEAT_INTERVAL_SECONDS", 2.0),
            federation_link_timeout_seconds=_env_float("MINIMAPPR_FEDERATION_LINK_TIMEOUT_SECONDS", 8.0),
            federation_request_timeout_seconds=_env_float("MINIMAPPR_FEDERATION_REQUEST_TIMEOUT_SECONDS", 2.5),
            federation_track_ttl_seconds=_env_float("MINIMAPPR_FEDERATION_TRACK_TTL_SECONDS", 20.0),
            federation_deconflict_mahalanobis_gate=_env_float(
                "MINIMAPPR_FEDERATION_DECONFLICT_MAHALANOBIS_GATE",
                4.5,
            ),
            federation_tqi_hysteresis=_env_float("MINIMAPPR_FEDERATION_TQI_HYSTERESIS", 0.05),
            federation_deconflict_use_3d=_env_bool("MINIMAPPR_FEDERATION_DECONFLICT_USE_3D", False),
            federation_auth_token=_env_str("MINIMAPPR_FEDERATION_AUTH_TOKEN", ""),
            hass_enabled=_env_bool("MINIMAPPR_HASS_ENABLED", False),
            hass_base_url=_env_str("MINIMAPPR_HASS_BASE_URL", ""),
            hass_token=_env_str("MINIMAPPR_HASS_TOKEN", ""),
            hass_mqtt_host=_env_str("MINIMAPPR_HASS_MQTT_HOST", ""),
            hass_mqtt_port=_env_int("MINIMAPPR_HASS_MQTT_PORT", 1883),
            hass_mqtt_username=_env_str("MINIMAPPR_HASS_MQTT_USERNAME", ""),
            hass_mqtt_password=_env_str("MINIMAPPR_HASS_MQTT_PASSWORD", ""),
            hass_mqtt_client_id=_env_str("MINIMAPPR_HASS_MQTT_CLIENT_ID", "minimappr"),
            hass_mqtt_keepalive_seconds=_env_int("MINIMAPPR_HASS_MQTT_KEEPALIVE_SECONDS", 60),
            hass_mqtt_tls_enabled=_env_bool("MINIMAPPR_HASS_MQTT_TLS_ENABLED", False),
            hass_mqtt_tls_insecure=_env_bool("MINIMAPPR_HASS_MQTT_TLS_INSECURE", False),
            hass_discovery_prefix=_env_str("MINIMAPPR_HASS_DISCOVERY_PREFIX", "homeassistant"),
            hass_base_topic=_env_str("MINIMAPPR_HASS_BASE_TOPIC", "minimappr"),
            hass_device_id=_env_str("MINIMAPPR_HASS_DEVICE_ID", "minimappr"),
            hass_device_name=_env_str("MINIMAPPR_HASS_DEVICE_NAME", "MinimapPR"),
            hass_publish_interval_seconds=_env_float("MINIMAPPR_HASS_PUBLISH_INTERVAL_SECONDS", 5.0),
            hass_publish_min_interval_seconds=_env_float(
                "MINIMAPPR_HASS_PUBLISH_MIN_INTERVAL_SECONDS", 1.0
            ),
            hass_reconcile_interval_seconds=_env_float(
                "MINIMAPPR_HASS_RECONCILE_INTERVAL_SECONDS", 60.0
            ),
            hass_queue_size=_env_int("MINIMAPPR_HASS_QUEUE_SIZE", 2000),
            hass_reconnect_backoff_initial_seconds=_env_float(
                "MINIMAPPR_HASS_RECONNECT_BACKOFF_INITIAL_SECONDS", 1.0
            ),
            hass_reconnect_backoff_max_seconds=_env_float(
                "MINIMAPPR_HASS_RECONNECT_BACKOFF_MAX_SECONDS", 60.0
            ),
            hass_detection_off_delay_seconds=_env_int(
                "MINIMAPPR_HASS_DETECTION_OFF_DELAY_SECONDS", 30
            ),
            hass_detection_classes=_env_list(
                "MINIMAPPR_HASS_DETECTION_CLASSES",
                ("security", "human", "vehicle", "wildlife"),
            ),
            hass_track_slot_count=_env_int("MINIMAPPR_HASS_TRACK_SLOT_COUNT", 8),
            hass_zone_spl_window_seconds=_env_float("MINIMAPPR_HASS_ZONE_SPL_WINDOW_SECONDS", 60.0),
            hass_discovery_ledger_path=Path(
                _env_str("MINIMAPPR_HASS_DISCOVERY_LEDGER_PATH", "data/hass_discovery_ledger.json")
            ),
            hass_publish_zone_occupancy=_env_bool("MINIMAPPR_HASS_PUBLISH_ZONE_OCCUPANCY", True),
            hass_publish_zone_spl=_env_bool("MINIMAPPR_HASS_PUBLISH_ZONE_SPL", True),
            hass_publish_detection_classes=_env_bool(
                "MINIMAPPR_HASS_PUBLISH_DETECTION_CLASSES", True
            ),
            hass_publish_node_status=_env_bool("MINIMAPPR_HASS_PUBLISH_NODE_STATUS", True),
            hass_publish_system_health=_env_bool("MINIMAPPR_HASS_PUBLISH_SYSTEM_HEALTH", True),
            hass_publish_events=_env_bool("MINIMAPPR_HASS_PUBLISH_EVENTS", True),
            hass_publish_track_slots=_env_bool("MINIMAPPR_HASS_PUBLISH_TRACK_SLOTS", False),
            effectors_enabled=_env_bool("MINIMAPPR_EFFECTORS_ENABLED", True),
            effector_snapshot_dir=Path(_env_str("MINIMAPPR_EFFECTOR_SNAPSHOT_DIR", "data/effector_snapshots")),
            effector_slew_dwell_seconds=_env_float("MINIMAPPR_EFFECTOR_SLEW_DWELL_SECONDS", 10.0),
            effector_min_slew_interval_seconds=_env_float("MINIMAPPR_EFFECTOR_MIN_SLEW_INTERVAL_SECONDS", 3.0),
            effector_status_poll_interval_seconds=_env_float(
                "MINIMAPPR_EFFECTOR_STATUS_POLL_INTERVAL_SECONDS", 5.0
            ),
            effector_manual_hold_seconds=_env_float("MINIMAPPR_EFFECTOR_MANUAL_HOLD_SECONDS", 120.0),
            effector_aim_max_target_age_seconds=_env_float("MINIMAPPR_EFFECTOR_AIM_MAX_TARGET_AGE_SECONDS", 20.0),
            effector_aim_bearing_only_max_node_distance_m=_env_float(
                "MINIMAPPR_EFFECTOR_AIM_BEARING_ONLY_MAX_NODE_DISTANCE_M", 3.0
            ),
            effector_follow_reaim_interval_seconds=_env_float(
                "MINIMAPPR_EFFECTOR_FOLLOW_REAIM_INTERVAL_SECONDS", 4.0
            ),
            effector_follow_time_limit_seconds=_env_float("MINIMAPPR_EFFECTOR_FOLLOW_TIME_LIMIT_SECONDS", 300.0),
            effector_follow_minimum_turn_degrees=_env_float("MINIMAPPR_EFFECTOR_FOLLOW_MINIMUM_TURN_DEGREES", 2.0),
            ble_tracking_enabled=_env_bool("MINIMAPPR_BLE_TRACKING_ENABLED", True),
            ble_tracking_period_s=_env_float("MINIMAPPR_BLE_TRACKING_PERIOD_S", 2.0),
            ble_track_association_distance_m=_env_float(
                "MINIMAPPR_BLE_TRACK_ASSOCIATION_DISTANCE_M", 12.0
            ),
            ble_track_max_gate_m=_env_float("MINIMAPPR_BLE_TRACK_MAX_GATE_M", 40.0),
            # --- localization overhaul ---
            localization_max_solve_sensors=_env_int(
                "MINIMAPPR_LOCALIZATION_MAX_SOLVE_SENSORS",
                overhaul_defaults.DEFAULT_LOCALIZATION_MAX_SOLVE_SENSORS,
            ),
            localization_min_pair_baseline_m=_env_float(
                "MINIMAPPR_LOCALIZATION_MIN_PAIR_BASELINE_M",
                overhaul_defaults.DEFAULT_LOCALIZATION_MIN_PAIR_BASELINE_M,
            ),
            localization_cross_node_max_timeline_residual_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_CROSS_NODE_MAX_TIMELINE_RESIDUAL_SECONDS",
                overhaul_defaults.DEFAULT_LOCALIZATION_CROSS_NODE_MAX_TIMELINE_RESIDUAL_SECONDS,
            ),
            localization_timeline_residual_window_frames=_env_int(
                "MINIMAPPR_LOCALIZATION_TIMELINE_RESIDUAL_WINDOW_FRAMES",
                overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_RESIDUAL_WINDOW_FRAMES,
            ),
            localization_timeline_residual_percentile=_env_float(
                "MINIMAPPR_LOCALIZATION_TIMELINE_RESIDUAL_PERCENTILE",
                overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_RESIDUAL_PERCENTILE,
            ),
            localization_timeline_residual_over_limit_clear_ratio=_env_float(
                "MINIMAPPR_LOCALIZATION_TIMELINE_RESIDUAL_OVER_LIMIT_CLEAR_RATIO",
                overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_RESIDUAL_OVER_LIMIT_CLEAR_RATIO,
            ),
            localization_clock_class_uncertainty_seconds=_env_json_dict(
                "MINIMAPPR_LOCALIZATION_CLOCK_CLASS_UNCERTAINTY_SECONDS",
                overhaul_defaults.default_localization_clock_class_uncertainty_seconds(),
            ),
            localization_clock_unknown_uncertainty_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_CLOCK_UNKNOWN_UNCERTAINTY_SECONDS",
                overhaul_defaults.DEFAULT_LOCALIZATION_CLOCK_UNKNOWN_UNCERTAINTY_SECONDS,
            ),
            localization_timestamp_step_threshold_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_TIMESTAMP_STEP_THRESHOLD_SECONDS",
                overhaul_defaults.DEFAULT_LOCALIZATION_TIMESTAMP_STEP_THRESHOLD_SECONDS,
            ),
            localization_timestamp_step_recovery_holdoff_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_TIMESTAMP_STEP_RECOVERY_HOLDOFF_SECONDS",
                overhaul_defaults.DEFAULT_LOCALIZATION_TIMESTAMP_STEP_RECOVERY_HOLDOFF_SECONDS,
            ),
            localization_clock_pair_weighting_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_CLOCK_PAIR_WEIGHTING_ENABLED",
                overhaul_defaults.DEFAULT_LOCALIZATION_CLOCK_PAIR_WEIGHTING_ENABLED,
            ),
            localization_timeline_step_reanchor_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_TIMELINE_STEP_REANCHOR_ENABLED",
                overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_STEP_REANCHOR_ENABLED,
            ),
            localization_timestamp_step_confirm_frames=_env_int(
                "MINIMAPPR_LOCALIZATION_TIMESTAMP_STEP_CONFIRM_FRAMES",
                overhaul_defaults.DEFAULT_LOCALIZATION_TIMESTAMP_STEP_CONFIRM_FRAMES,
            ),
            localization_late_frame_reanchor_stale_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_LATE_FRAME_REANCHOR_STALE_SECONDS",
                overhaul_defaults.DEFAULT_LOCALIZATION_LATE_FRAME_REANCHOR_STALE_SECONDS,
            ),
            localization_timeline_drift_slew_fraction=_env_float(
                "MINIMAPPR_LOCALIZATION_TIMELINE_DRIFT_SLEW_FRACTION",
                overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_DRIFT_SLEW_FRACTION,
            ),
            localization_timeline_rate_fit_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_TIMELINE_RATE_FIT_ENABLED",
                overhaul_defaults.DEFAULT_LOCALIZATION_TIMELINE_RATE_FIT_ENABLED,
            ),
            localization_trigger_noise_floor_relative_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_TRIGGER_NOISE_FLOOR_RELATIVE_ENABLED",
                overhaul_defaults.DEFAULT_LOCALIZATION_TRIGGER_NOISE_FLOOR_RELATIVE_ENABLED,
            ),
            localization_trigger_noise_floor_relative_db=_env_float(
                "MINIMAPPR_LOCALIZATION_TRIGGER_NOISE_FLOOR_RELATIVE_DB",
                overhaul_defaults.DEFAULT_NOISE_FLOOR_RELATIVE_TRIGGER_SNR_DB,
            ),
            localization_trigger_short_block_excess_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_TRIGGER_SHORT_BLOCK_EXCESS_ENABLED", False
            ),
            localization_trigger_short_block_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_TRIGGER_SHORT_BLOCK_SECONDS",
                overhaul_defaults.DEFAULT_TRIGGER_SHORT_BLOCK_SECONDS,
            ),
            localization_trigger_median_channel_level_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_TRIGGER_MEDIAN_CHANNEL_LEVEL_ENABLED", True
            ),
            localization_trigger_cross_channel_similarity_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_TRIGGER_CROSS_CHANNEL_SIMILARITY_ENABLED", True
            ),
            localization_solver_floor_relative_db=_env_float(
                "MINIMAPPR_LOCALIZATION_SOLVER_FLOOR_RELATIVE_DB",
                overhaul_defaults.DEFAULT_LOCALIZATION_SOLVER_FLOOR_RELATIVE_DB,
            ),
            localization_sensor_registry_stale_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_SENSOR_REGISTRY_STALE_SECONDS",
                overhaul_defaults.DEFAULT_LOCALIZATION_SENSOR_REGISTRY_STALE_SECONDS,
            ),
            localization_coverage_delivery_margin_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_COVERAGE_DELIVERY_MARGIN_SECONDS",
                overhaul_defaults.DEFAULT_LOCALIZATION_COVERAGE_DELIVERY_MARGIN_SECONDS,
            ),
            localization_event_span_clock_margin_sigma=_env_float(
                "MINIMAPPR_LOCALIZATION_EVENT_SPAN_CLOCK_MARGIN_SIGMA",
                overhaul_defaults.DEFAULT_LOCALIZATION_EVENT_SPAN_CLOCK_MARGIN_SIGMA,
            ),
            localization_event_span_max_cross_node_lag_seconds=_env_float(
                "MINIMAPPR_LOCALIZATION_EVENT_SPAN_MAX_CROSS_NODE_LAG_SECONDS",
                overhaul_defaults.DEFAULT_LOCALIZATION_EVENT_SPAN_MAX_CROSS_NODE_LAG_SECONDS,
            ),
            localization_coverage_max_pending_per_buffer=_env_int(
                "MINIMAPPR_LOCALIZATION_COVERAGE_MAX_PENDING_PER_BUFFER",
                overhaul_defaults.DEFAULT_LOCALIZATION_COVERAGE_MAX_PENDING_PER_BUFFER,
            ),
            sidecar_geometry_push_estimate_move_threshold_m=_env_float(
                "MINIMAPPR_SIDECAR_GEOMETRY_PUSH_ESTIMATE_MOVE_THRESHOLD_M",
                overhaul_defaults.DEFAULT_SIDECAR_GEOMETRY_PUSH_ESTIMATE_MOVE_THRESHOLD_M,
            ),
            sidecar_geometry_reconcile_interval_seconds=_env_float(
                "MINIMAPPR_SIDECAR_GEOMETRY_RECONCILE_INTERVAL_SECONDS",
                overhaul_defaults.DEFAULT_SIDECAR_GEOMETRY_RECONCILE_INTERVAL_SECONDS,
            ),
            localized_handoff_duplicate_merge_max_separation_m=_env_float(
                "MINIMAPPR_LOCALIZED_HANDOFF_DUPLICATE_MERGE_MAX_SEPARATION_M",
                overhaul_defaults.DEFAULT_LOCALIZED_HANDOFF_DUPLICATE_MERGE_MAX_SEPARATION_M,
            ),
            omni_audio_bearing_min_localization_confidence=_env_float(
                "MINIMAPPR_OMNI_AUDIO_BEARING_MIN_LOCALIZATION_CONFIDENCE",
                overhaul_defaults.DEFAULT_OMNI_AUDIO_BEARING_MIN_LOCALIZATION_CONFIDENCE,
            ),
            tracking_mode_by_category=_env_json_dict(
                "MINIMAPPR_TRACKING_MODE_BY_CATEGORY",
                overhaul_defaults.default_tracking_mode_by_category(),
            ),
            position_observation_queue_max_items=_env_int(
                "MINIMAPPR_POSITION_OBSERVATION_QUEUE_MAX_ITEMS",
                overhaul_defaults.DEFAULT_POSITION_OBSERVATION_QUEUE_MAX_ITEMS,
            ),
            position_observation_unclassified_track_policy=_env_str(
                "MINIMAPPR_POSITION_OBSERVATION_UNCLASSIFIED_TRACK_POLICY",
                overhaul_defaults.DEFAULT_POSITION_OBSERVATION_UNCLASSIFIED_TRACK_POLICY,
            ),
            position_observation_solve_ledger_max_entries=_env_int(
                "MINIMAPPR_POSITION_OBSERVATION_SOLVE_LEDGER_MAX_ENTRIES",
                DEFAULT_POSITION_OBSERVATION_SOLVE_LEDGER_MAX_ENTRIES,
            ),
            position_observation_solve_id_memory_max_entries=_env_int(
                "MINIMAPPR_POSITION_OBSERVATION_SOLVE_ID_MEMORY_MAX_ENTRIES",
                DEFAULT_POSITION_OBSERVATION_SOLVE_ID_MEMORY_MAX_ENTRIES,
            ),
            position_observation_held_fix_max_wait_seconds=_env_float(
                "MINIMAPPR_POSITION_OBSERVATION_HELD_FIX_MAX_WAIT_SECONDS",
                DEFAULT_POSITION_OBSERVATION_HELD_FIX_MAX_WAIT_SECONDS,
            ),
            position_observation_event_solve_hold_enabled=_env_bool(
                "MINIMAPPR_POSITION_OBSERVATION_EVENT_SOLVE_HOLD_ENABLED",
                DEFAULT_POSITION_OBSERVATION_EVENT_SOLVE_HOLD_ENABLED,
            ),
            association_fix_pair_gate_enabled=_env_bool(
                "MINIMAPPR_ASSOCIATION_FIX_PAIR_GATE_ENABLED",
                DEFAULT_ASSOCIATION_FIX_PAIR_GATE_ENABLED,
            ),
            association_fix_pair_gate_by_category=_env_json_dict(
                "MINIMAPPR_ASSOCIATION_FIX_PAIR_GATE_BY_CATEGORY",
                default_association_fix_pair_gate_by_category(),
            ),
            point_network_clip_classification_enabled=_env_bool(
                "MINIMAPPR_POINT_NETWORK_CLIP_CLASSIFICATION_ENABLED",
                overhaul_defaults.DEFAULT_POINT_NETWORK_CLIP_CLASSIFICATION_ENABLED,
            ),
            # --- end localization overhaul ---
            # --- use-case plan 0A ---
            localization_detector_family_policies=_env_json_dict(
                "MINIMAPPR_LOCALIZATION_DETECTOR_FAMILY_POLICIES",
                detector_family_defaults.default_localization_detector_family_policies(),
            ),
            localization_impulse_family_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_IMPULSE_FAMILY_ENABLED",
                detector_family_defaults.DEFAULT_LOCALIZATION_IMPULSE_FAMILY_ENABLED,
            ),
            localization_sustained_narrowband_family_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_SUSTAINED_NARROWBAND_FAMILY_ENABLED",
                detector_family_defaults.DEFAULT_LOCALIZATION_SUSTAINED_NARROWBAND_FAMILY_ENABLED,
            ),
            localization_continuous_source_cadence_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_CONTINUOUS_SOURCE_CADENCE_ENABLED",
                detector_family_defaults.DEFAULT_LOCALIZATION_CONTINUOUS_SOURCE_CADENCE_ENABLED,
            ),
            classifier_event_clip_enabled=_env_bool(
                "MINIMAPPR_CLASSIFIER_EVENT_CLIP_ENABLED",
                detector_family_defaults.DEFAULT_CLASSIFIER_EVENT_CLIP_ENABLED,
            ),
            classifier_event_clip_seconds=_env_float(
                "MINIMAPPR_CLASSIFIER_EVENT_CLIP_SECONDS",
                detector_family_defaults.DEFAULT_CLASSIFIER_EVENT_CLIP_SECONDS,
            ),
            classifier_event_clip_pre_onset_seconds=_env_float(
                "MINIMAPPR_CLASSIFIER_EVENT_CLIP_PRE_ONSET_SECONDS",
                detector_family_defaults.DEFAULT_CLASSIFIER_EVENT_CLIP_PRE_ONSET_SECONDS,
            ),
            classifier_event_clip_min_interval_seconds=_env_float(
                "MINIMAPPR_CLASSIFIER_EVENT_CLIP_MIN_INTERVAL_SECONDS",
                detector_family_defaults.DEFAULT_CLASSIFIER_EVENT_CLIP_MIN_INTERVAL_SECONDS,
            ),
            classifier_score_pooling=_env_str(
                "MINIMAPPR_CLASSIFIER_SCORE_POOLING",
                detector_family_defaults.DEFAULT_CLASSIFIER_SCORE_POOLING.value,
            ),
            localization_recent_event_solve_ledger_max_entries=_env_int(
                "MINIMAPPR_LOCALIZATION_RECENT_EVENT_SOLVE_LEDGER_MAX_ENTRIES",
                detector_family_defaults.DEFAULT_LOCALIZATION_RECENT_EVENT_SOLVE_LEDGER_MAX_ENTRIES,
            ),
            # --- end use-case plan 0A ---
            # --- use-case plan 3E ---
            classifier_continuous_clip_enabled=_env_bool(
                "MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_ENABLED",
                continuous_classifier_clip_defaults.DEFAULT_CLASSIFIER_CONTINUOUS_CLIP_ENABLED,
            ),
            classifier_continuous_clip_min_interval_seconds=_env_float(
                "MINIMAPPR_CLASSIFIER_CONTINUOUS_CLIP_MIN_INTERVAL_SECONDS",
                continuous_classifier_clip_defaults.DEFAULT_CLASSIFIER_CONTINUOUS_CLIP_MIN_INTERVAL_SECONDS,
            ),
            drone_head_min_winning_frame_count=_env_int(
                "MINIMAPPR_DRONE_HEAD_MIN_WINNING_FRAME_COUNT",
                continuous_classifier_clip_defaults.DRONE_HEAD_DEFAULT_MIN_WINNING_FRAME_COUNT,
            ),
            # --- end use-case plan 3E ---
            # --- use-case Wave 2 integration ---
            omni_scan_noise_floor_relative_enabled=_env_bool(
                "MINIMAPPR_OMNI_SCAN_NOISE_FLOOR_RELATIVE_ENABLED",
                faint_continuous_defaults.DEFAULT_OMNI_SCAN_NOISE_FLOOR_RELATIVE_ENABLED,
            ),
            omni_scan_relative_db=_env_float(
                "MINIMAPPR_OMNI_SCAN_RELATIVE_DB",
                faint_continuous_defaults.DEFAULT_OMNI_SCAN_RELATIVE_DB,
            ),
            multi_node_bearing_propagation_margin_seconds=_env_float(
                "MINIMAPPR_MULTI_NODE_BEARING_PROPAGATION_MARGIN_SECONDS",
                faint_continuous_defaults.DEFAULT_MULTI_NODE_BEARING_PROPAGATION_MARGIN_SECONDS,
            ),
            multi_node_bearing_maximum_propagation_window_seconds=_env_float(
                "MINIMAPPR_MULTI_NODE_BEARING_MAXIMUM_PROPAGATION_WINDOW_SECONDS",
                faint_continuous_defaults.DEFAULT_MULTI_NODE_BEARING_MAXIMUM_PROPAGATION_WINDOW_SECONDS,
            ),
            multi_node_bearing_assumed_source_speed_std_mps=_env_float(
                "MINIMAPPR_MULTI_NODE_BEARING_ASSUMED_SOURCE_SPEED_STD_MPS",
                faint_continuous_defaults.DEFAULT_MULTI_NODE_BEARING_ASSUMED_SOURCE_SPEED_STD_MPS,
            ),
            multi_node_bearing_maximum_emission_spread_seconds=_env_float(
                "MINIMAPPR_MULTI_NODE_BEARING_MAXIMUM_EMISSION_SPREAD_SECONDS",
                faint_continuous_defaults.DEFAULT_MULTI_NODE_BEARING_MAXIMUM_EMISSION_SPREAD_SECONDS,
            ),
            dsp_stream_inactivity_evict_seconds=_env_int(
                "MINIMAPPR_DSP_STREAM_INACTIVITY_EVICT_SECONDS",
                faint_continuous_defaults.DEFAULT_DSP_STREAM_INACTIVITY_EVICT_SECONDS,
            ),
            # --- end use-case Wave 2 integration ---
            # --- use-case plan 0B ---
            tracking_two_point_velocity_initialization_enabled=_env_bool(
                "MINIMAPPR_TRACKING_TWO_POINT_VELOCITY_INITIALIZATION_ENABLED",
                fast_target_tracking_defaults.DEFAULT_TRACKING_TWO_POINT_VELOCITY_INITIALIZATION_ENABLED,
            ),
            tracking_aerial_category_enabled=_env_bool(
                "MINIMAPPR_TRACKING_AERIAL_CATEGORY_ENABLED",
                fast_target_tracking_defaults.DEFAULT_TRACKING_AERIAL_CATEGORY_ENABLED,
            ),
            track_stale_seconds_aerial=_env_float(
                "MINIMAPPR_TRACK_STALE_SECONDS_AERIAL",
                fast_target_tracking_defaults.DEFAULT_TRACK_STALE_SECONDS_AERIAL,
            ),
            kalman_process_noise_aerial=_env_float(
                "MINIMAPPR_KALMAN_PROCESS_NOISE_AERIAL",
                fast_target_tracking_defaults.DEFAULT_KALMAN_PROCESS_NOISE_AERIAL,
            ),
            tracking_speed_aware_association_gate_enabled=_env_bool(
                "MINIMAPPR_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_ENABLED",
                fast_target_tracking_defaults.DEFAULT_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_ENABLED,
            ),
            tracking_speed_aware_association_gate_scale=_env_float(
                "MINIMAPPR_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_SCALE",
                fast_target_tracking_defaults.DEFAULT_TRACKING_SPEED_AWARE_ASSOCIATION_GATE_SCALE,
            ),
            live_track_publishing_enabled=_env_bool(
                "MINIMAPPR_LIVE_TRACK_PUBLISHING_ENABLED",
                fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_PUBLISHING_ENABLED,
            ),
            live_track_provisional_tracks_visible_enabled=_env_bool(
                "MINIMAPPR_LIVE_TRACK_PROVISIONAL_TRACKS_VISIBLE_ENABLED",
                fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_PROVISIONAL_TRACKS_VISIBLE_ENABLED,
            ),
            # --- end use-case plan 0B ---
            # --- use-case Wave 3 integration ---
            tracking_two_point_velocity_initialization_max_birth_speed_mps=_env_float(
                "MINIMAPPR_TRACKING_TWO_POINT_VELOCITY_INITIALIZATION_MAX_BIRTH_SPEED_MPS",
                fast_target_tracking_defaults.DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_BIRTH_SPEED_MPS,
            ),
            tracking_two_point_velocity_initialization_max_pairing_seconds=_env_float(
                "MINIMAPPR_TRACKING_TWO_POINT_VELOCITY_INITIALIZATION_MAX_PAIRING_SECONDS",
                fast_target_tracking_defaults.DEFAULT_TWO_POINT_VELOCITY_INITIALIZATION_MAX_PAIRING_SECONDS,
            ),
            live_track_publish_min_interval_seconds=_env_float(
                "MINIMAPPR_LIVE_TRACK_PUBLISH_MIN_INTERVAL_SECONDS",
                fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_PUBLISH_MIN_INTERVAL_SECONDS,
            ),
            live_track_stale_after_seconds=_env_float(
                "MINIMAPPR_LIVE_TRACK_STALE_AFTER_SECONDS",
                fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_STALE_AFTER_SECONDS,
            ),
            live_track_removal_sweep_interval_seconds=_env_float(
                "MINIMAPPR_LIVE_TRACK_REMOVAL_SWEEP_INTERVAL_SECONDS",
                fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_REMOVAL_SWEEP_INTERVAL_SECONDS,
            ),
            live_track_publish_queue_max_items=_env_int(
                "MINIMAPPR_LIVE_TRACK_PUBLISH_QUEUE_MAX_ITEMS",
                fast_target_tracking_defaults.DEFAULT_LIVE_TRACK_PUBLISH_QUEUE_MAX_ITEMS,
            ),
            # --- end use-case Wave 3 integration ---
            # --- use-case Wave 4 ---
            classifier_render_f32le_enabled=_env_bool(
                "MINIMAPPR_CLASSIFIER_RENDER_F32LE_ENABLED",
                front_end_fidelity_defaults.DEFAULT_CLASSIFIER_RENDER_F32LE_ENABLED,
            ),
            raw_audio_frame_pcm24le_enabled=_env_bool(
                "MINIMAPPR_RAW_AUDIO_FRAME_PCM24LE_ENABLED",
                front_end_fidelity_defaults.DEFAULT_RAW_AUDIO_FRAME_PCM24LE_ENABLED,
            ),
            localization_clock_measured_residual_uncertainty_enabled=_env_bool(
                "MINIMAPPR_LOCALIZATION_CLOCK_MEASURED_RESIDUAL_UNCERTAINTY_ENABLED",
                front_end_fidelity_defaults.DEFAULT_LOCALIZATION_CLOCK_MEASURED_RESIDUAL_UNCERTAINTY_ENABLED,
            ),
            shared_sound_speed_enabled=_env_bool(
                "MINIMAPPR_SHARED_SOUND_SPEED_ENABLED",
                front_end_fidelity_defaults.DEFAULT_SHARED_SOUND_SPEED_ENABLED,
            ),
            reported_position_fix_enabled=_env_bool(
                "MINIMAPPR_REPORTED_POSITION_FIX_ENABLED",
                front_end_fidelity_defaults.DEFAULT_REPORTED_POSITION_FIX_ENABLED,
            ),
            position_fix_gps_uere_m=_env_float(
                "MINIMAPPR_POSITION_FIX_GPS_UERE_M",
                front_end_fidelity_defaults.DEFAULT_POSITION_FIX_GPS_UERE_M,
            ),
            position_fix_stationary_std_floor_m=_env_float(
                "MINIMAPPR_POSITION_FIX_STATIONARY_STD_FLOOR_M",
                front_end_fidelity_defaults.DEFAULT_POSITION_FIX_STATIONARY_STD_FLOOR_M,
            ),
            position_fix_kde_admission_max_sigma_m=_env_float(
                "MINIMAPPR_POSITION_FIX_KDE_ADMISSION_MAX_SIGMA_M",
                front_end_fidelity_defaults.DEFAULT_POSITION_FIX_KDE_ADMISSION_MAX_SIGMA_M,
            ),
            # --- end use-case Wave 4 ---
        )
        kwargs.update(recording_objects_settings_from_env())  # recording objects + speech contracts
        kwargs.update(sensor_participation_defaults.sensor_participation_settings_from_env())
        kwargs.update(detection_progress_defaults.detection_progress_settings_from_env())
        kwargs.update(height_constrained_defaults.height_constrained_settings_from_env())

        overrides_path = config_overrides_path(os.getenv("MINIMAPPR_CONFIG_PATH"))
        kwargs["config_overrides_path"] = overrides_path

        # Overlay persisted UI-set overrides (highest precedence). Restricted to
        # the allowlist; each applied key is logged so file-over-env precedence is
        # never silent. cls(**kwargs) below re-runs __post_init__ validation on the
        # merged result.
        file_overrides = allowlisted_overrides(load_overrides(overrides_path))
        for key, value in file_overrides.items():
            kwargs[key] = value
            _config_logger.info("Applying persisted config override: %s=%r", key, value)
        if "retention_detection_metadata_seconds" in file_overrides:
            kwargs["retention_long_seconds"] = long_tier_retention_seconds(
                long_seconds=kwargs["retention_long_seconds"],
                detection_metadata_seconds=kwargs["retention_detection_metadata_seconds"],
            )

        return cls(**kwargs)

    def localization_config(self) -> LocalizationConfig:
        return LocalizationConfig(
            trigger_rms=self.trigger_rms,
            trigger_cooldown_seconds=self.trigger_cooldown_seconds,
            localization_window_seconds=self.localization_window_seconds,
            classification_window_seconds=self.classification_window_seconds,
            max_sensor_buffer_seconds=self.max_sensor_buffer_seconds,
            default_temperature_c=self.default_temperature_c,
            default_humidity=self.default_humidity,
            audio_highpass_hz=self.audio_highpass_hz,
            audio_lowpass_hz=self.audio_lowpass_hz,
            preprocess_enabled=self.preprocess_enabled,
            ingest_gain_multiplier=self.ingest_gain_multiplier,
            min_sensors_for_3d=self.min_sensors_for_3d,
            min_sensors_for_2d=self.min_sensors_for_2d,
            localization_max_tau_seconds=self.localization_max_tau_seconds,
            localization_algorithm=self.localization_algorithm,
            localization_strategy=self.localization_strategy,
            localization_band_min_hz=self.localization_band_min_hz,
            localization_skip_window_highpass_when_ingest_highpassed=self.localization_skip_window_highpass_when_ingest_highpassed,
            localization_band_max_hz=self.localization_band_max_hz,
            localization_cross_node_band_max_hz=self.localization_cross_node_band_max_hz,
            localization_cross_node_window_taper_fraction=self.localization_cross_node_window_taper_fraction,
            localization_intra_array_window_taper_fraction=self.localization_intra_array_window_taper_fraction,
            localization_intra_array_phat_beta=self.localization_intra_array_phat_beta,
            localization_cross_node_phat_beta=self.localization_cross_node_phat_beta,
            localization_srp_grid_resolution_m=self.localization_srp_grid_resolution_m,
            localization_search_padding_m=self.localization_search_padding_m,
            localization_far_field_default_range_m=self.localization_far_field_default_range_m,
            localization_far_field_max_range_m=self.localization_far_field_max_range_m,
            localization_max_range_m=self.localization_max_range_m,
            localization_max_position_std_m=self.localization_max_position_std_m,
            localization_std_range_factor=self.localization_std_range_factor,
            localization_position_std_floor_m=self.localization_position_std_floor_m,
            localization_bearing_cone_far_field_envelope_enabled=(
                self.localization_bearing_cone_far_field_envelope_enabled
            ),
            localization_min_reportable_confidence=self.localization_min_reportable_confidence,
            localization_max_reportable_gdop=self.localization_max_reportable_gdop,
            localization_amplitude_range_prior_enabled=self.localization_amplitude_range_prior_enabled,
            localization_amplitude_reference_level_db=self.localization_amplitude_reference_level_db,
            localization_amplitude_prior_min_range_m=self.localization_amplitude_prior_min_range_m,
            localization_amplitude_prior_max_range_m=self.localization_amplitude_prior_max_range_m,
            localization_amplitude_prior_std_factor=self.localization_amplitude_prior_std_factor,
            localization_music_azimuth_step_deg=self.localization_music_azimuth_step_deg,
            localization_music_elevation_step_deg=self.localization_music_elevation_step_deg,
            localization_subspace_freq_min_hz=self.localization_subspace_freq_min_hz,
            localization_subspace_freq_max_hz=self.localization_subspace_freq_max_hz,
            localization_planar_half_space=self.localization_planar_half_space,
            localization_refine_confidence_threshold=self.localization_refine_confidence_threshold,
            localization_node_bearing_strength=self.localization_node_bearing_strength,
            localization_amplitude_ratio_strength=self.localization_amplitude_ratio_strength,
            localization_obs_factor_bearing_floor=self.localization_obs_factor_bearing_floor,
            localization_curvature_evidence_timing_floor_seconds=(
                self.localization_curvature_evidence_timing_floor_seconds
            ),
            localization_compact_array_minimum_near_field_range_apertures=(
                self.localization_compact_array_minimum_near_field_range_apertures
            ),
            localization_network_curvature_guard_enabled=(
                self.localization_network_curvature_guard_enabled
            ),
            localization_cone_radial_std_floor_m=self.localization_cone_radial_std_floor_m,
            localization_tdoa_outlier_scale_seconds=self.localization_tdoa_outlier_scale_seconds,
            localization_sound_speed_uncertainty_fraction=self.localization_sound_speed_uncertainty_fraction,
            localization_assumed_sound_speed_uncertainty_fraction=self.localization_assumed_sound_speed_uncertainty_fraction,
            localization_phase_slope_max_tau_seconds=self.localization_phase_slope_max_tau_seconds,
            localization_cross_node_tdoa_enabled=self.localization_cross_node_tdoa_enabled,
            localization_cross_node_clock_margin_sigma=self.localization_cross_node_clock_margin_sigma,
            localization_cross_node_clock_margin_max_seconds=self.localization_cross_node_clock_margin_max_seconds,
            localization_cross_node_admission_enabled=self.localization_cross_node_admission_enabled,
            localization_cross_node_relative_energy_floor=self.localization_cross_node_relative_energy_floor,
            localization_cross_node_max_extra_sensors=self.localization_cross_node_max_extra_sensors,
            wavelength_gating_enabled=self.wavelength_gating_enabled,
            wavelength_penalty_floor=self.wavelength_penalty_floor,
            skip_localization_for_classification=self.skip_localization_for_classification,
            classification_audio_source=self.classification_audio_source,
            min_localization_confidence=self.min_localization_confidence,
            cluster_aware_localization=self.cluster_aware_localization,
            beamformer_type=self.beamformer_type,
            beamformed_classification_min_sensor_count=self.beamformed_classification_min_sensor_count,
            beamformed_classification_confidence_margin=self.beamformed_classification_confidence_margin,
            mvdr_diagonal_loading=self.mvdr_diagonal_loading,
            classifier_diagonal_loading_scale=self.classifier_diagonal_loading_scale,
            pre_classification_highpass_hz=self.pre_classification_highpass_hz,
            pre_classification_lowpass_hz=self.pre_classification_lowpass_hz,
            gcc_phat_interp_factor=self.gcc_phat_interp_factor,
            localization_buffer_wait_max_seconds=self.localization_buffer_wait_max_seconds,
            # --- coverage race fix ---
            localization_coverage_wait_all_streaming_nodes_enabled=self.localization_coverage_wait_all_streaming_nodes_enabled,
            localization_coverage_stall_budget_seconds=self.localization_coverage_stall_budget_seconds,
            localization_coverage_total_cap_seconds=self.localization_coverage_total_cap_seconds,
            # --- end coverage race fix ---
            localization_pair_min_covered_fraction=self.localization_pair_min_covered_fraction,
            localization_pair_coverage_gap_dilation_seconds=self.localization_pair_coverage_gap_dilation_seconds,
        )

    def tracking_config(self) -> TrackingConfig:
        return TrackingConfig(
            association_distance_m=self.association_distance_m,
            association_max_gate_m=self.association_max_gate_m,
            association_chi2_gate=self.association_chi2_gate,
            association_gate_scales_with_covariance_enabled=self.association_gate_scales_with_covariance_enabled,
            track_stale_seconds=self.track_stale_seconds,
            tracking_filter=self.tracking_filter,
            kalman_process_noise=self.kalman_process_noise,
            kalman_measurement_noise=self.kalman_measurement_noise,
            kalman_initial_position_variance=self.kalman_initial_position_variance,
            kalman_initial_velocity_variance=self.kalman_initial_velocity_variance,
            linear_position_alpha=self.linear_position_alpha,
            linear_velocity_alpha=self.linear_velocity_alpha,
            tqi_weight_confidence=self.tqi_weight_confidence,
            tqi_weight_corroboration=self.tqi_weight_corroboration,
            tqi_weight_recency=self.tqi_weight_recency,
            tqi_weight_sensor=self.tqi_weight_sensor,
            track_drop_multiplier=self.track_drop_multiplier,
            track_reap_multiplier=self.track_reap_multiplier,
            track_stale_seconds_wildlife=self.track_stale_seconds_wildlife,
            track_stale_seconds_vehicle=self.track_stale_seconds_vehicle,
            track_stale_seconds_human=self.track_stale_seconds_human,
            track_stale_seconds_security=self.track_stale_seconds_security,
            kalman_process_noise_wildlife=self.kalman_process_noise_wildlife,
            kalman_process_noise_vehicle=self.kalman_process_noise_vehicle,
            kalman_process_noise_human=self.kalman_process_noise_human,
            kalman_process_noise_security=self.kalman_process_noise_security,
            kalman_max_coast_process_seconds=self.kalman_max_coast_process_seconds,
            kalman_coast_velocity_half_life_seconds=self.kalman_coast_velocity_half_life_seconds,
            association_category_gate_enabled=self.association_category_gate_enabled,
            association_fingerprint_weight=self.association_fingerprint_weight,
            track_fingerprint_alpha=self.track_fingerprint_alpha,
            track_fingerprint_top_k=self.track_fingerprint_top_k,
            dormant_reacquire_enabled=self.dormant_reacquire_enabled,
            dormant_ttl_seconds=self.dormant_ttl_seconds,
            dormant_reacquire_radius_m=self.dormant_reacquire_radius_m,
            dormant_fingerprint_min_similarity=self.dormant_fingerprint_min_similarity,
            dormant_confidence_half_life_seconds=self.dormant_confidence_half_life_seconds,
            dormant_max_records=self.dormant_max_records,
            # --- Field Mode W2-tracker ---
            tracking_mode_by_category=dict(self.tracking_mode_by_category),
            association_fix_pair_gate_enabled=self.association_fix_pair_gate_enabled,
            association_fix_pair_gate_by_category={
                category: dict(fields) for category, fields in self.association_fix_pair_gate_by_category.items()
            },
            tracking_perched_position_diffusion_m2_per_second=self.tracking_perched_position_diffusion_m2_per_second,
            tracking_perched_relocation_snap_distance_m=self.tracking_perched_relocation_snap_distance_m,
            tracking_perched_relocation_gate_max_m=self.tracking_perched_relocation_gate_max_m,
            tracking_perched_relocation_min_silence_seconds=self.tracking_perched_relocation_min_silence_seconds,
            tracking_perched_relocation_ghost_seconds=self.tracking_perched_relocation_ghost_seconds,
            tracking_species_log_odds_enabled=self.tracking_species_log_odds_enabled,
            tracking_species_log_odds_label_categories=self.tracking_species_log_odds_label_categories,
            tracking_species_log_odds_prior_probability=self.tracking_species_log_odds_prior_probability,
            tracking_species_log_odds_per_update_cap=self.tracking_species_log_odds_per_update_cap,
            tracking_species_log_odds_total_cap=self.tracking_species_log_odds_total_cap,
            tracking_species_log_odds_evidence_top_k=self.tracking_species_log_odds_evidence_top_k,
            # --- Field Mode W3-birdnet-cutover --- follows the BirdNET model version.
            tracking_species_display_min_belief=self.birdnet_threshold_set().species_display_min_belief,
            # --- end Field Mode W3-birdnet-cutover ---
            tracking_species_belief_exposed_top_n=self.tracking_species_belief_exposed_top_n,
            tracking_partial_constraint_binding_enabled=self.tracking_partial_constraint_binding_enabled,
            tracking_partial_binding_window_seconds=self.tracking_partial_binding_window_seconds,
            tracking_partial_binding_bearing_sigma_deg=self.tracking_partial_binding_bearing_sigma_deg,
            tracking_partial_binding_hyperbola_sigma_m=self.tracking_partial_binding_hyperbola_sigma_m,
            tracking_partial_binding_snr_level_margin_db=self.tracking_partial_binding_snr_level_margin_db,
            tracking_partial_binding_max_normalized_residual=self.tracking_partial_binding_max_normalized_residual,
            tracking_partial_binding_species_top_k=self.tracking_partial_binding_species_top_k,
            tracking_partial_binding_soft_update_gain=self.tracking_partial_binding_soft_update_gain,
            tracking_partial_binding_ambiguity_score_ratio=self.tracking_partial_binding_ambiguity_score_ratio,
            # --- end Field Mode W2-tracker ---
            # --- Field Mode S-fixes tracking ---
            tracking_species_association_gate_enabled=self.tracking_species_association_gate_enabled,
            tracking_species_association_confident_probability=self.tracking_species_association_confident_probability,
            tracking_species_association_detection_claim_probability=(
                self.tracking_species_association_detection_claim_probability
            ),
            tracking_perched_concurrent_perch_guard_enabled=self.tracking_perched_concurrent_perch_guard_enabled,
            tracking_perched_concurrent_activity_seconds=self.tracking_perched_concurrent_activity_seconds,
            # --- end Field Mode S-fixes tracking ---
            **fast_target_tracking_defaults.fast_target_tracking_config_kwargs(self),  # use-case plan 0B
        )

    def ble_tracking_config(self) -> TrackingConfig:
        """Tracking config for the dedicated BLE TrackManager.

        Mirrors ``tracking_config`` but with looser association gating so coarse,
        jittery RSSI positions don't spawn a churn of short-lived tracks.
        """
        cfg = self.tracking_config()
        cfg.association_distance_m = self.ble_track_association_distance_m
        cfg.association_max_gate_m = self.ble_track_max_gate_m
        return cfg

    def classifier_config(self) -> ClassifierConfig:
        return ClassifierConfig(
            stage_timeout_seconds=self.classifier_stage_timeout_seconds,
            yamnet_min_confidence=self.yamnet_min_confidence,
            yamnet_input_target_rms=self.yamnet_input_target_rms,
            yamnet_max_input_gain=self.yamnet_max_input_gain,
            birdnet_trigger_min_confidence=self.birdnet_trigger_min_confidence,
            birdnet_geo_min_confidence=self.birdnet_geo_min_confidence,
            heuristic_ambient_rms_threshold=self.heuristic_ambient_rms_threshold,
            heuristic_impulse_crest_threshold=self.heuristic_impulse_crest_threshold,
            heuristic_impulse_bandwidth_threshold_hz=self.heuristic_impulse_bandwidth_threshold_hz,
            heuristic_bird_centroid_min_hz=self.heuristic_bird_centroid_min_hz,
            heuristic_bird_zcr_min=self.heuristic_bird_zcr_min,
            heuristic_speech_centroid_min_hz=self.heuristic_speech_centroid_min_hz,
            heuristic_speech_centroid_max_hz=self.heuristic_speech_centroid_max_hz,
            heuristic_speech_zcr_min=self.heuristic_speech_zcr_min,
            heuristic_speech_zcr_max=self.heuristic_speech_zcr_max,
            heuristic_speech_flatness_max=self.heuristic_speech_flatness_max,
            heuristic_machine_centroid_max_hz=self.heuristic_machine_centroid_max_hz,
            heuristic_machine_flatness_max=self.heuristic_machine_flatness_max,
            heuristic_unknown_min_score=self.heuristic_unknown_min_score,
            heuristic_unknown_score=self.heuristic_unknown_score,
        )

    # ── BirdNET+ V3.0 (Field Mode W1-birdnet-v3) ──
    def birdnet_v3_config(self) -> BirdNETV3Config:
        species_list = str(self.birdnet_v3_species_list_path or "").strip()
        return BirdNETV3Config(
            model_path=Path(self.birdnet_v3_model_path),
            labels_path=Path(self.birdnet_v3_labels_path),
            species_list_path=Path(species_list) if species_list else None,
            min_window_seconds=self.birdnet_v3_min_window_seconds,
            max_window_seconds=self.birdnet_v3_max_window_seconds,
            window_overlap_seconds=self.birdnet_v3_window_overlap_seconds,
            max_nonfinite_sample_fraction=self.birdnet_v3_max_nonfinite_sample_fraction,
            pad_noise_floor_percentile=self.birdnet_v3_pad_noise_floor_percentile,
            num_threads=self.birdnet_v3_num_threads,
        )
    # ── end BirdNET+ V3.0 ──

    # --- Field Mode W2-onset-srp ---
    def detector_family_policy_set(self):
        """Every detector family's resolved policy (core/detector_family_config.py)."""
        return detector_family_defaults.detector_family_policy_set_from_settings(self)

    def omni_scan_noise_floor_gate_config(self):
        """Plan 2E omni-scan relative gate (core/omni_scan_noise_floor_gate.py)."""
        return faint_continuous_defaults.omni_scan_noise_floor_gate_config_from_settings(self)

    def bearing_fusion_timing_config(self):
        """Plan 2F corroboration/emission timing (core/bearing_fusion_timing.py)."""
        return faint_continuous_defaults.bearing_fusion_timing_config_from_settings(self)

    def onset_srp_clustering_config(self) -> OnsetSrpClusteringConfig:
        return OnsetSrpClusteringConfig(
            enabled=self.localization_onset_clustering_enabled,
            analysis_pre_trigger_seconds=self.onset_analysis_pre_trigger_seconds,
            analysis_post_trigger_seconds=self.onset_analysis_post_trigger_seconds,
            buffer_wait_max_seconds=self.onset_buffer_wait_max_seconds,
            subband_count=self.onset_subband_count,
            hop_seconds=self.onset_hop_seconds,
            band_min_hz=self.onset_band_min_hz,
            band_max_hz=self.onset_band_max_hz,
            flux_threshold_mad_multiplier=self.onset_flux_threshold_mad_multiplier,
            min_separation_seconds=self.onset_min_separation_seconds,
            max_onsets_per_window=self.onset_max_onsets_per_window,
            frame_seconds=self.onset_frame_seconds,
            frame_pre_roll_seconds=self.onset_frame_pre_roll_seconds,
            active_band_snr_db=self.onset_active_band_snr_db,
            narrowband_bandwidth_hz=self.onset_narrowband_bandwidth_hz,
            srp_azimuth_step_deg=self.onset_srp_azimuth_step_deg,
            srp_elevation_step_deg=self.onset_srp_elevation_step_deg,
            srp_grid_min_range_m=self.onset_srp_grid_min_range_m,
            srp_grid_max_range_m=self.onset_srp_grid_max_range_m,
            srp_grid_ring_count=self.onset_srp_grid_ring_count,
            srp_peaks_per_frame=self.onset_srp_peaks_per_frame,
            srp_peak_min_relative_height=self.onset_srp_peak_min_relative_height,
            cluster_radius_m=self.onset_cluster_radius_m,
            cluster_range_fraction=self.onset_cluster_range_fraction,
            cluster_angle_deg=self.onset_cluster_angle_deg,
            cluster_min_weight_fraction=self.onset_cluster_min_weight_fraction,
            cluster_max_count=self.onset_cluster_max_count,
            echo_min_lag_seconds=self.onset_echo_min_lag_seconds,
            echo_max_lag_seconds=self.onset_echo_max_lag_seconds,
            echo_min_independent_fraction=self.onset_echo_min_independent_fraction,
            level_consistency_margin_db=self.onset_level_consistency_margin_db,
            persistence_min_independent_onsets=self.onset_persistence_min_independent_onsets,
            dedupe_ttl_seconds=self.onset_dedupe_ttl_seconds,
            # --- Field Mode S-fixes onset ---
            frame_max_intra_node_weight_share=self.onset_frame_max_intra_node_weight_share,
            srp_node_grid_ring_count=self.onset_srp_node_grid_ring_count,
            srp_node_grid_min_range_m=self.onset_srp_node_grid_min_range_m,
            srp_node_grid_max_range_m=self.onset_srp_node_grid_max_range_m,
            srp_node_grid_azimuth_step_deg=self.onset_srp_node_grid_azimuth_step_deg,
            srp_node_grid_elevation_step_deg=self.onset_srp_node_grid_elevation_step_deg,
            ground_prior_enabled=self.onset_ground_prior_enabled,
            node_height_above_ground_m=self.onset_node_height_above_ground_m,
            source_max_height_above_ground_m=self.onset_source_max_height_above_ground_m,
            planar_layout_max_flatness_ratio=self.onset_planar_layout_max_flatness_ratio,
            height_mirror_min_score_ratio=self.onset_height_mirror_min_score_ratio,
            range_profile_enabled=self.onset_range_profile_enabled,
            range_profile_min_range_m=self.onset_range_profile_min_range_m,
            range_profile_max_range_m=self.onset_range_profile_max_range_m,
            range_profile_sample_count=self.onset_range_profile_sample_count,
            range_profile_cone_half_angle_deg=self.onset_range_profile_cone_half_angle_deg,
            range_profile_cone_step_deg=self.onset_range_profile_cone_step_deg,
            range_profile_support_ratio=self.onset_range_profile_support_ratio,
            range_observable_max_interval_ratio=self.onset_range_observable_max_interval_ratio,
            range_observable_interval_floor_aperture_fraction=self.onset_range_observable_interval_floor_aperture_fraction,
            near_node_level_tolerance_db=self.onset_near_node_level_tolerance_db,
            same_source_max_tdoa_difference_seconds=self.onset_same_source_max_tdoa_difference_seconds,
            compact_array_max_aperture_m=self.onset_compact_array_max_aperture_m,
            # --- end Field Mode S-fixes onset ---
        )
    # --- end Field Mode W2-onset-srp ---
    # --- Field Mode W3-birdnet-cutover ---
    def birdnet_threshold_set(self):
        """Thresholds of the live BirdNET model version (``BirdNETThresholdSet``)."""
        from minimappr.classifiers.birdnet_threshold_set import birdnet_threshold_set_for  # noqa: PLC0415

        return birdnet_threshold_set_for(self)
    # --- end Field Mode W3-birdnet-cutover ---

    # --- Field Mode W3-attribution ---
    def onset_cluster_attribution_config(self) -> OnsetClusterAttributionConfig:
        return OnsetClusterAttributionConfig(
            enabled=self.onset_attribution_enabled,
            audible_snr_db=self.onset_attribution_audible_snr_db,
            dominance_margin_db=self.onset_attribution_dominance_margin_db,
            spreading_tolerance_db=self.onset_attribution_spreading_tolerance_db,
            loco_enabled=self.onset_attribution_loco_enabled,
            loco_max_reruns_per_window=self.onset_attribution_loco_max_reruns_per_window,
            loco_min_confidence=self.onset_attribution_loco_min_confidence,
            loco_label_margin=self.onset_attribution_loco_label_margin,
            loco_collapse_ratio=self.onset_attribution_loco_collapse_ratio,
            loco_stft_frame_seconds=self.onset_attribution_loco_stft_frame_seconds,
            loco_noise_floor_percentile=self.onset_attribution_loco_noise_floor_percentile,
            loco_mask_active_snr_db=self.onset_attribution_loco_mask_active_snr_db,
            loco_mask_release_seconds=self.onset_attribution_loco_mask_release_seconds,
            loco_mask_max_seconds=self.onset_attribution_loco_mask_max_seconds,
            loco_mask_band_padding_hz=self.onset_attribution_loco_mask_band_padding_hz,
            promote_band_distinct_tentative=self.onset_attribution_promote_band_distinct_tentative,
            mask_pre_roll_seconds=self.onset_frame_pre_roll_seconds,
        )

    def relative_trigger_config(self) -> RelativeTriggerConfig:
        return RelativeTriggerConfig(
            enabled=self.trigger_noise_floor_relative_enabled,
            snr_db=self.trigger_noise_floor_relative_snr_db,
            rise_seconds=self.trigger_noise_floor_rise_seconds,
            fall_seconds=self.trigger_noise_floor_fall_seconds,
            warmup_seconds=self.trigger_noise_floor_warmup_seconds,
            minimum_rms=self.trigger_noise_floor_minimum_rms,
            fluctuation_multiplier=self.trigger_noise_floor_fluctuation_multiplier,
            median_channel_level=self.trigger_noise_floor_median_channel_level_enabled,
        )
    # --- end Field Mode W3-attribution ---

    def audio_outage_recorder_config(self):
        from minimappr.core.audio_loss_tracker import AudioLossTrackerConfig
        from minimappr.core.audio_outage_recorder import AudioOutageRecorderConfig

        return AudioOutageRecorderConfig(
            tracker=AudioLossTrackerConfig(
                outage_min_seconds=self.ingest_outage_min_seconds,
                late_audio_window_seconds=self.ingest_outage_late_audio_window_seconds,
            ),
            records_per_node_per_day=self.ingest_outage_records_per_node_per_day,
        )

    def storage_config(self) -> StorageConfig:
        return StorageConfig(
            db_path=self.db_path,
            snippet_dir=self.snippet_dir,
            training_dataset_dir=self.training_dataset_dir,
            snippet_retention_seconds=self.snippet_retention_seconds,
            retention_policy_path=self.retention_policy_path,
            retention_ephemeral_seconds=self.retention_ephemeral_seconds,
            retention_short_seconds=self.retention_short_seconds,
            retention_long_seconds=self.retention_long_seconds,
            retention_experiment_seconds=self.retention_experiment_seconds,
            retention_bit_reports_seconds=self.retention_bit_reports_seconds,
            retention_pings_seconds=self.retention_pings_seconds,
            retention_track_updates_seconds=self.retention_track_updates_seconds,
            retention_alerts_seconds=self.retention_alerts_seconds,
            retention_environment_seconds=self.retention_environment_seconds,
            retention_dropped_tracks_seconds=self.retention_dropped_tracks_seconds,
            large_artifact_dir=self.large_artifact_dir,
        )

    def storage_limits(self) -> StorageLimits:
        return StorageLimits(
            detection_list_changes_kept=self.detection_list_changes_kept,
            sqlite_journal_size_limit_bytes=self.sqlite_journal_size_limit_bytes,
            analytics_read_connections=self.analytics_read_connections,
            analytics_light_request_calls=self.analytics_light_request_calls,
            calls_named_in_a_page_cursor=self.calls_named_in_a_page_cursor,
        )

    # --- Field Mode W3-entity ---
    def entity_reporting_config(self) -> EntityReportingConfig:
        return entity_reporting_config_from_settings(self)
    # --- end Field Mode W3-entity ---

    def object_recording_config(self) -> ObjectRecordingConfig:  # recording objects contract (C1)
        return object_recording_config_from_settings(self)

    def source_trajectory_config(self) -> SourceTrajectoryConfig:  # source trajectory contract (C2)
        return source_trajectory_config_from_settings(self)

    def speech_config(self) -> SpeechConfig:  # speech contract (C3)
        return speech_config_from_settings(self)

    def evidence_clip_config(self) -> evidence_clip_defaults.EvidenceClipConfig:
        return evidence_clip_defaults.evidence_clip_config_from_settings(self)

    def fusion_config(self) -> FusionConfig:
        return FusionConfig(
            worker_count=self.fusion_worker_count,
            event_queue_size=self.fusion_event_queue_size,
            localization_queue_size=self.fusion_localization_queue_size,
            classification_queue_size=self.fusion_classification_queue_size,
            rules_queue_size=self.fusion_rules_queue_size,
            birdnet_chunked_dispatch_enabled=self.birdnet_chunked_dispatch_enabled,
            birdnet_chunk_overlap_seconds=self.birdnet_chunk_overlap_seconds,
            birdnet_chunk_max_retries_per_chunk=self.birdnet_chunk_max_retries_per_chunk,
            birdnet_chunk_min_retry_progress_seconds=self.birdnet_chunk_min_retry_progress_seconds,
            birdnet_chunk_retry_on_classifier_error=self.birdnet_chunk_retry_on_classifier_error,
            drop_on_backpressure=self.drop_on_backpressure,
            backpressure_drop_policy=self.fusion_backpressure_drop_policy,
            offline_replay_mode=self.fusion_offline_replay_mode,
            sensor_energy_threshold_multiplier=self.sensor_energy_threshold_multiplier,
            fallback_localization_confidence=self.fallback_localization_confidence,
            reporting_window_seconds=self.reporting_window_seconds,
            omni_suppression_scope=self.omni_suppression_scope,
            omni_suppression_max_distance_m=self.omni_suppression_max_distance_m,
            taxonomy_refresh_interval_seconds=self.taxonomy_refresh_interval_seconds,
            retention_permanent_labels=self.retention_permanent_labels,
            retention_long_security_confidence=self.retention_long_security_confidence,
            classification_audio_source=self.classification_audio_source,
            min_localization_confidence=self.min_localization_confidence,
            report_window_localized_emission_cap=self.fusion_report_window_localized_emission_cap,
        )

    def ingest_sidecar_startup_config(self) -> IngestSidecarStartupConfig:
        return IngestSidecarStartupConfig(
            ready_timeout_seconds=self.ingest_sidecar_ready_timeout_seconds,
            ready_poll_interval_seconds=self.ingest_sidecar_ready_poll_interval_seconds,
            healthcheck_timeout_seconds=self.ingest_sidecar_healthcheck_timeout_seconds,
        )

    def ingest_sidecar_process_config(self) -> IngestSidecarProcessConfig:
        return IngestSidecarProcessConfig(
            binary_path=self.ingest_sidecar_binary_path,
            spool_dir=self.ingest_spool_dir,
            consumer_name=self.ingest_consumer_name,
            ingest_port=self.ingest_port,
            sidecar_port=self.ingest_sidecar_port,
            storage_mode=self.ingest_storage_mode,
            total_journal_budget_bytes=self.ingest_sidecar_total_journal_budget_bytes,
            admission_reserve_bytes=self.ingest_sidecar_admission_reserve_bytes,
            allow_non_tmpfs_journal=bool(self.ingest_sidecar_allow_non_tmpfs_journal),
            memory_only_live_path=self.ingest_sidecar_memory_only_live_path,
        )

    @property
    def localization_max_tau_s(self) -> float:
        return self.localization_max_tau_seconds

    @localization_max_tau_s.setter
    def localization_max_tau_s(self, value: float) -> None:
        self.localization_max_tau_seconds = value

    @property
    def classification_stage_timeout_seconds(self) -> float:
        return self.classifier_stage_timeout_seconds

    @classification_stage_timeout_seconds.setter
    def classification_stage_timeout_seconds(self, value: float) -> None:
        self.classifier_stage_timeout_seconds = value

    @property
    def fusion_drop_on_backpressure(self) -> bool:
        return self.drop_on_backpressure

    @fusion_drop_on_backpressure.setter
    def fusion_drop_on_backpressure(self, value: bool) -> None:
        self.drop_on_backpressure = value

    def rules_config(self) -> RulesConfig:
        return RulesConfig(
            rules_config_path=self.rules_config_path,
            taxonomy_config_path=self.taxonomy_config_path,
        )

    def federation_config(self) -> FederationConfig:
        token = self.federation_auth_token.strip()
        return FederationConfig(
            enabled=self.federation_enabled and bool(self.federation_peers),
            server_id=self.federation_server_id,
            peers=self.federation_peers,
            publish_interval_seconds=self.federation_publish_interval_seconds,
            heartbeat_interval_seconds=self.federation_heartbeat_interval_seconds,
            link_timeout_seconds=self.federation_link_timeout_seconds,
            request_timeout_seconds=self.federation_request_timeout_seconds,
            track_ttl_seconds=self.federation_track_ttl_seconds,
            deconflict_mahalanobis_gate=self.federation_deconflict_mahalanobis_gate,
            tqi_hysteresis=self.federation_tqi_hysteresis,
            deconflict_use_3d=self.federation_deconflict_use_3d,
            auth_token=token or None,
        )

    def hass_config(self) -> "HassBridgeConfig":
        from minimappr import __version__
        from minimappr.core.hass.bridge import HassBridgeConfig

        host = self.hass_mqtt_host.strip()
        return HassBridgeConfig(
            # Mirrors federation_config(): "enabled" means the flag is set AND the
            # subsystem has what it needs to actually do anything.
            enabled=self.hass_enabled and bool(host),
            mqtt_host=host,
            mqtt_port=self.hass_mqtt_port,
            mqtt_username=self.hass_mqtt_username,
            mqtt_password=self.hass_mqtt_password,
            mqtt_client_id=self.hass_mqtt_client_id,
            mqtt_keepalive_seconds=self.hass_mqtt_keepalive_seconds,
            mqtt_tls_enabled=self.hass_mqtt_tls_enabled,
            mqtt_tls_insecure=self.hass_mqtt_tls_insecure,
            discovery_prefix=self.hass_discovery_prefix,
            base_topic=self.hass_base_topic,
            device_id=self.hass_device_id,
            device_name=self.hass_device_name,
            publish_interval_seconds=self.hass_publish_interval_seconds,
            publish_min_interval_seconds=self.hass_publish_min_interval_seconds,
            reconcile_interval_seconds=self.hass_reconcile_interval_seconds,
            queue_size=self.hass_queue_size,
            reconnect_backoff_initial_seconds=self.hass_reconnect_backoff_initial_seconds,
            reconnect_backoff_max_seconds=self.hass_reconnect_backoff_max_seconds,
            detection_off_delay_seconds=self.hass_detection_off_delay_seconds,
            # Use-case plan 3D: drones move to 'aerial' with the flag; keep them on HASS.
            detection_classes=hass_detection_classes_with_aerial(
                tuple(self.hass_detection_classes), aerial_category_enabled=self.tracking_aerial_category_enabled
            ),
            track_slot_count=self.hass_track_slot_count,
            zone_spl_window_seconds=self.hass_zone_spl_window_seconds,
            discovery_ledger_path=self.hass_discovery_ledger_path,
            publish_zone_occupancy=self.hass_publish_zone_occupancy,
            publish_zone_spl=self.hass_publish_zone_spl,
            publish_detection_classes=self.hass_publish_detection_classes,
            publish_node_status=self.hass_publish_node_status,
            publish_system_health=self.hass_publish_system_health,
            publish_events=self.hass_publish_events,
            publish_track_slots=self.hass_publish_track_slots,
            version=__version__,
        )

    def effector_manager_config(self) -> EffectorManagerConfig:
        from minimappr.core.effectors.automatic_aim import AutomaticAimConfig
        from minimappr.core.effectors.follow_session import FollowConfig
        from minimappr.core.effectors.registry import EffectorManagerConfig

        return EffectorManagerConfig(
            snapshot_dir=self.effector_snapshot_dir,
            min_slew_interval_seconds=self.effector_min_slew_interval_seconds,
            status_poll_interval_seconds=self.effector_status_poll_interval_seconds,
            slew_dwell_seconds=self.effector_slew_dwell_seconds,
            manual_hold_seconds=self.effector_manual_hold_seconds,
            automatic_aim=AutomaticAimConfig(
                max_target_age_seconds=self.effector_aim_max_target_age_seconds,
                bearing_only_max_node_distance_m=self.effector_aim_bearing_only_max_node_distance_m,
            ),
            follow=FollowConfig(
                reaim_interval_seconds=self.effector_follow_reaim_interval_seconds,
                time_limit_seconds=self.effector_follow_time_limit_seconds,
                minimum_turn_degrees=self.effector_follow_minimum_turn_degrees,
            ),
        )
