"""Per-key range and enum rules for ``PATCH /api/v1/config``.

Each rule sees one already-coerced value and returns ``(error, value)``; enum
keys also normalise the value (case, aliases). Finiteness is checked before
these rules run (see ``config_patch_validation``), so the one-sided bounds here
never have to reject NaN/Infinity themselves. Cross-field and merged-view checks
live in ``config_patch_validation``.
"""

from __future__ import annotations

import math

from minimappr.core.hass.topics import is_valid_topic_level
from minimappr.core.retention_limits import retention_limit_error
from minimappr.core.track_association_gate_floor import category_gate_floor_config_from_mapping

LOCALIZATION_ALGORITHMS = {"gcc_phat", "srp_phat", "music", "esprit"}
LOCALIZATION_STRATEGIES = {"fixed", "geometry_aware", "cascade"}
BEAMFORMER_TYPES = {
    "delay_and_sum",
    "das",
    "freq_domain_das",
    "band_split_das",
    "band_split",
    "superdirective",
    "gevd",
}
CLASSIFICATION_AUDIO_SOURCES = {"beamformed", "omni", "nearest_node_omni"}
TRACKING_FILTERS = {"linear", "kalman"}
COORDINATE_MODES = {"flat", "geodetic"}
# Each is a task started at boot, so a slip of the keyboard would stop the next start.
MAX_FUSION_WORKER_COUNT = 64
# The settings page and MQTT clients hold these in 32 bits.
LARGEST_WHOLE_SETTING = 2**32 - 1
WHOLE_SETTINGS_FROM_ONE = {
    "hass_mqtt_keepalive_seconds",
    "hass_queue_size",
    "hass_detection_off_delay_seconds",
}
HASS_TOPIC_LEVEL_KEYS = {"hass_discovery_prefix", "hass_base_topic", "hass_device_id"}


def config_patch_field_error(key: str, value: object) -> tuple[str | None, object]:
    """Return ``(error message or None, normalised value)`` for one patched key."""
    too_long = retention_limit_error(key, value)
    if too_long is not None:
        return too_long, value
    if key == "trigger_rms" and value <= 0.0:  # type: ignore[operator]
        return "trigger_rms: must be > 0", value
    elif key == "trigger_cooldown_seconds" and value < 0.0:  # type: ignore[operator]
        return "trigger_cooldown_seconds: must be >= 0", value
    elif key == "localization_window_seconds" and value <= 0.0:  # type: ignore[operator]
        return "localization_window_seconds: must be > 0", value
    elif key == "audio_highpass_hz" and value < 0.0:  # type: ignore[operator]
        return "audio_highpass_hz: must be >= 0", value
    elif key == "audio_lowpass_hz" and value < 0.0:  # type: ignore[operator]
        return "audio_lowpass_hz: must be >= 0", value
    elif key == "yamnet_min_confidence" and not (0.0 <= value <= 1.0):  # type: ignore[operator]
        return "yamnet_min_confidence: must be in [0, 1]", value
    elif key == "detection_min_confidence" and not (0.0 <= value <= 1.0):  # type: ignore[operator]
        return "detection_min_confidence: must be in [0, 1]", value
    elif key == "yamnet_max_input_gain" and not (
        math.isfinite(value) and value > 0.0  # type: ignore[arg-type,operator]
    ):
        return "yamnet_max_input_gain: must be finite and > 0", value
    elif key == "classification_texture_gate_contrast_db" and not (
        math.isfinite(value) and value >= 0.0  # type: ignore[arg-type,operator]
    ):
        return "classification_texture_gate_contrast_db: must be finite and >= 0", value
    elif key == "classification_texture_gate_flatness_min" and not (0.0 <= value <= 1.0):  # type: ignore[operator]
        return "classification_texture_gate_flatness_min: must be in [0, 1]", value
    elif key == "classification_texture_gate_confidence_factor" and not (0.0 <= value <= 1.0):  # type: ignore[operator]
        return "classification_texture_gate_confidence_factor: must be in [0, 1]", value
    elif key == "classification_priority_track_radius_m" and value <= 0.0:  # type: ignore[operator]
        return "classification_priority_track_radius_m: must be > 0", value
    elif key == "classification_priority_track_cache_seconds" and value < 0.0:  # type: ignore[operator]
        return "classification_priority_track_cache_seconds: must be >= 0", value
    elif key == "classification_priority_buckets" and value < 1:  # type: ignore[operator]
        return "classification_priority_buckets: must be >= 1", value
    elif key.startswith("classification_priority_") and key.endswith("_weight") and not (
        math.isfinite(value) and value >= 0.0  # type: ignore[arg-type,operator]
    ):
        return f"{key}: must be finite and >= 0", value
    elif key in {"cop_detections_max_items", "cop_tracks_max_items"} and value < 1:  # type: ignore[operator]
        return f"{key}: must be >= 1", value
    elif key in {"cop_detections_max_age_seconds", "cop_tracks_max_age_seconds"} and value <= 0.0:  # type: ignore[operator]
        return f"{key}: must be > 0", value
    elif key == "fusion_worker_count" and not (1 <= value <= MAX_FUSION_WORKER_COUNT):  # type: ignore[operator]
        return f"fusion_worker_count: must be in [1, {MAX_FUSION_WORKER_COUNT}]", value
    elif key == "fusion_classification_queue_size" and value < 1:  # type: ignore[operator]
        return "fusion_classification_queue_size: must be >= 1", value
    elif key == "fusion_report_window_localized_emission_cap" and value < 0:  # type: ignore[operator]
        return "fusion_report_window_localized_emission_cap: must be >= 0 (0 disables)", value
    elif key == "birdnet_pool_size" and value < 1:  # type: ignore[operator]
        return "birdnet_pool_size: must be >= 1", value
    elif key == "birdnet_batch_max_size" and value < 1:  # type: ignore[operator]
        return "birdnet_batch_max_size: must be >= 1", value
    elif key == "birdnet_batch_max_wait_seconds" and not (
        math.isfinite(value) and value >= 0.0  # type: ignore[arg-type,operator]
    ):
        return "birdnet_batch_max_wait_seconds: must be finite and >= 0", value
    elif key == "omni_scan_shortest_clip_seconds" and not (
        math.isfinite(value) and value >= 0.0  # type: ignore[arg-type,operator]
    ):
        return "omni_scan_shortest_clip_seconds: must be finite and >= 0", value
    elif key == "localization_cross_node_relative_energy_floor" and not (
        0.0 <= value <= 1.0  # type: ignore[operator]
    ):
        return "localization_cross_node_relative_energy_floor: must be in [0, 1]", value
    elif key == "classification_window_seconds" and value <= 0.0:  # type: ignore[operator]
        return "classification_window_seconds: must be > 0", value
    elif key == "fusion_backpressure_drop_policy":
        v = str(value).strip().lower()
        if v not in {"oldest", "newest"}:
            return "fusion_backpressure_drop_policy: must be one of ['newest', 'oldest']", value
        else:
            return None, v
    elif key == "localization_algorithm" and value not in LOCALIZATION_ALGORITHMS:
        return f"localization_algorithm: must be one of {sorted(LOCALIZATION_ALGORITHMS)}", value
    elif key == "localization_strategy" and value not in LOCALIZATION_STRATEGIES:
        return f"localization_strategy: must be one of {sorted(LOCALIZATION_STRATEGIES)}", value
    elif key == "beamformer_type":
        v = str(value).strip().lower()
        if v == "das":
            v = "delay_and_sum"
        if v not in BEAMFORMER_TYPES:
            return f"beamformer_type: must be one of {sorted(BEAMFORMER_TYPES)}", value
        else:
            return None, v
    elif key == "classification_audio_source":
        v = str(value).strip().lower()
        if v not in CLASSIFICATION_AUDIO_SOURCES:
            return f"classification_audio_source: must be one of {sorted(CLASSIFICATION_AUDIO_SOURCES)}", value
        else:
            return None, v
    elif key == "min_localization_confidence" and not (0.0 <= value <= 1.0):  # type: ignore[operator]
        return "min_localization_confidence: must be in [0, 1]", value
    elif key == "localization_min_reportable_confidence" and not (
        0.0 <= value <= 1.0  # type: ignore[operator]
    ):
        return "localization_min_reportable_confidence: must be in [0, 1]", value
    elif key == "localization_max_reportable_gdop" and value < 0.0:  # type: ignore[operator]
        return "localization_max_reportable_gdop: must be >= 0 (0 disables the gate)", value
    elif key in {"birdnet_trigger_min_confidence", "birdnet_geo_min_confidence"} and not (
        0.0 <= value <= 1.0  # type: ignore[operator]
    ):
        return f"{key}: must be in [0, 1]", value
    elif key in {
        "drone_head_min_confidence",
        "drone_head_min_frame_fraction",
        "drone_head_ambient_margin",
        "drone_head_min_mean_confidence",
        "stt_trigger_min_confidence",
    } and not (
        0.0 <= value <= 1.0  # type: ignore[operator]
    ):
        return f"{key}: must be in [0, 1]", value
    elif key in {
        "transcript_retention_seconds",
        "omni_scan_interval_seconds",
        "omni_scan_window_seconds",
    } and value <= 0.0:  # type: ignore[operator]
        return f"{key}: must be > 0", value
    elif key in {
        "retention_yamnet_audio_seconds",
        "retention_birdnet_audio_seconds",
        "retention_drone_audio_seconds",
        "retention_alert_audio_seconds",
        "retention_detection_metadata_seconds",
        "retention_effector_snapshot_seconds",
    } and value <= 0:
        return f"{key}: must be > 0", value
    elif key in {
        "localization_band_min_hz",
        "localization_band_max_hz",
        "localization_cross_node_band_max_hz",
    } and value < 0.0:  # type: ignore[operator]
        return f"{key}: must be >= 0", value
    elif key in {
        "localization_cross_node_phat_beta",
        "localization_intra_array_phat_beta",
    } and not 0.0 < value <= 1.0:  # type: ignore[operator]
        return f"{key}: must be in (0, 1]", value
    elif key in {
        "localization_cross_node_window_taper_fraction",
        "localization_intra_array_window_taper_fraction",
    } and not 0.0 <= value <= 1.0:  # type: ignore[operator]
        return f"{key}: must be in [0, 1]", value
    elif key == "localization_pair_min_covered_fraction" and not 0.0 <= value <= 1.0:  # type: ignore[operator]
        return f"{key}: must be in [0, 1]", value
    elif key == "localization_pair_coverage_gap_dilation_seconds" and value < 0.0:  # type: ignore[operator]
        return f"{key}: must be >= 0", value
    elif key == "tracking_filter" and value not in TRACKING_FILTERS:
        return f"tracking_filter: must be one of {sorted(TRACKING_FILTERS)}", value
    elif key == "association_distance_m" and value <= 0.0:  # type: ignore[operator]
        return "association_distance_m: must be > 0", value
    elif key == "association_max_gate_m" and value <= 0.0:  # type: ignore[operator]
        return "association_max_gate_m: must be > 0", value
    elif key == "association_chi2_gate" and value <= 0.0:  # type: ignore[operator]
        return "association_chi2_gate: must be > 0", value
    elif key == "kalman_process_noise" and value < 0.0:  # type: ignore[operator]
        return "kalman_process_noise: must be >= 0", value
    elif key == "kalman_measurement_noise" and value <= 0.0:  # type: ignore[operator]
        return "kalman_measurement_noise: must be > 0", value
    elif key == "track_stale_seconds" and value <= 0.0:  # type: ignore[operator]
        return "track_stale_seconds: must be > 0", value
    # Per-category lifecycle / process noise: 0.0 is meaningful (inherit the
    # base value), so these are >= 0 rather than > 0.
    elif key in {
        "track_stale_seconds_wildlife",
        "track_stale_seconds_vehicle",
        "track_stale_seconds_human",
        "track_stale_seconds_security",
        "kalman_process_noise_wildlife",
        "kalman_process_noise_vehicle",
        "kalman_process_noise_human",
        "kalman_process_noise_security",
        "kalman_max_coast_process_seconds",
        "kalman_coast_velocity_half_life_seconds",
        "association_fingerprint_weight",
        "dormant_reacquire_radius_m",
        "dormant_confidence_half_life_seconds",
    } and value < 0.0:  # type: ignore[operator]
        return f"{key}: must be >= 0", value
    elif key == "track_fingerprint_alpha" and not (0.0 <= value <= 1.0):  # type: ignore[operator]
        return "track_fingerprint_alpha: must be in [0, 1]", value
    elif key == "dormant_fingerprint_min_similarity" and not (0.0 <= value <= 1.0):  # type: ignore[operator]
        return "dormant_fingerprint_min_similarity: must be in [0, 1]", value
    elif key in {"track_fingerprint_top_k", "dormant_max_records"} and value < 1:  # type: ignore[operator]
        return f"{key}: must be >= 1", value
    elif key == "dormant_ttl_seconds" and value <= 0.0:  # type: ignore[operator]
        return "dormant_ttl_seconds: must be > 0", value
    elif key == "localization_node_bearing_strength" and value < 0.0:  # type: ignore[operator]
        return "localization_node_bearing_strength: must be >= 0", value
    elif key == "multi_node_bearing_window_seconds" and value <= 0.0:  # type: ignore[operator]
        return "multi_node_bearing_window_seconds: must be > 0", value
    elif key == "multi_node_bearing_min_separation_deg" and not (0.0 <= value <= 90.0):  # type: ignore[operator]
        return "multi_node_bearing_min_separation_deg: must be in [0, 90]", value
    elif key == "multi_node_bearing_ttl_seconds" and value <= 0.0:  # type: ignore[operator]
        return "multi_node_bearing_ttl_seconds: must be > 0", value
    elif key == "multi_node_bearing_max_condition" and value <= 0.0:  # type: ignore[operator]
        return "multi_node_bearing_max_condition: must be > 0", value
    elif key in {"multi_node_bearing_max_miss_sigma", "multi_node_bearing_min_lateral_std_m"} and value <= 0.0:  # type: ignore[operator]
        return f"{key}: must be > 0", value
    elif key == "coordinate_mode":
        v = str(value).strip().lower()
        if v not in COORDINATE_MODES:
            return f"coordinate_mode: must be one of {sorted(COORDINATE_MODES)}", value
        else:
            return None, v
    elif key == "hass_mqtt_port" and (value < 1 or value > 65535):  # type: ignore[operator]
        return "hass_mqtt_port: must be in [1, 65535]", value
    elif key in WHOLE_SETTINGS_FROM_ONE and not (1 <= value <= LARGEST_WHOLE_SETTING):  # type: ignore[operator]
        return f"{key}: must be in [1, {LARGEST_WHOLE_SETTING}]", value
    elif key == "hass_publish_interval_seconds" and value < 1.0:  # type: ignore[operator]
        # Each cycle recomputes zone occupancy (O(zones x tracks) point-in-polygon).
        return "hass_publish_interval_seconds: must be >= 1.0", value
    elif key == "hass_publish_min_interval_seconds" and value < 0.0:  # type: ignore[operator]
        return "hass_publish_min_interval_seconds: must be >= 0", value
    elif key == "hass_reconcile_interval_seconds" and value <= 0.0:  # type: ignore[operator]
        return "hass_reconcile_interval_seconds: must be > 0", value
    elif key == "hass_reconnect_backoff_initial_seconds" and value <= 0.0:  # type: ignore[operator]
        return "hass_reconnect_backoff_initial_seconds: must be > 0", value
    elif key == "hass_reconnect_backoff_max_seconds" and value <= 0.0:  # type: ignore[operator]
        return "hass_reconnect_backoff_max_seconds: must be > 0", value
    elif key == "hass_track_slot_count" and (value < 0 or value > 64):  # type: ignore[operator]
        return "hass_track_slot_count: must be in [0, 64]", value
    elif key == "hass_zone_spl_window_seconds" and value <= 0.0:  # type: ignore[operator]
        return "hass_zone_spl_window_seconds: must be > 0", value
    elif key == "association_fix_pair_gate_by_category":
        # Same parse the associator applies at startup: exact field set, numbers,
        # positive values, no unknown/empty category. ``{}`` is valid (nothing gated).
        try:
            category_gate_floor_config_from_mapping(enabled=True, gates_by_category=value)  # type: ignore[arg-type]
        except ValueError as exc:
            return str(exc), value
    elif key in HASS_TOPIC_LEVEL_KEYS and not is_valid_topic_level(str(value)):
        return f"{key}: must be a single non-empty topic level (no +, #, or /)", value
    return None, value
