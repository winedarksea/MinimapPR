"""Stage-grouped projection of the flat ``GET /api/v1/config`` surface.

``GET /api/v1/config/structured`` is an additive, read-only regrouping of the
existing flat config into the same stage vocabulary the pipeline DAG uses
(ingest / preprocess / gates / localization / beamform / classification /
tracking / fusion / rules_alerts) plus non-stage groups (storage_retention,
federation, system). The flat GET/PATCH ``/api/v1/config`` is unchanged.

``PipelineParam.config_key`` and structured ``entries[].key`` share the flat
top-level key namespace, so DAG deep links resolve to ``/settings/config#{id}``.

Every flat config key MUST live in exactly one group or in ``UNGROUPED_KEYS``,
and every ``Settings`` field MUST be placed in exactly one group (by flat key,
via a composite flat key, or in ``config_group_settings_fields``);
``tests/test_config_structured.py`` enforces both, so new Settings keys cannot
be added without a group.
"""

from __future__ import annotations

from ..models import PipelineStageKind
from .config_group_settings_fields import (
    COMPOSITE_FLAT_KEY_SETTINGS_FIELDS,
    SETTINGS_FIELDS_NOT_IN_FLAT_CONFIG_BY_GROUP,
)
from .recording_objects_settings_registry import RECORDING_OBJECTS_CONFIG_GROUPS

# (group_id, title, stage_kind | None, keys) — group_id matches DAG column ids
# where a stage exists, so `/settings/config#{group_id}` anchors line up.
CONFIG_STAGE_GROUPS: tuple[tuple[str, str, PipelineStageKind | None, tuple[str, ...]], ...] = (
    (
        "ingest",
        "Ingest",
        PipelineStageKind.SOURCE,
        (
            "ingest_backend",
            "ingest_base_url",
            "ingest_host",
            "ingest_port",
            "process_role",
            "node_override_sync_interval_seconds",
            # --- use-case Wave 4 --- raw frame encoding, reported node position (MMB3 0x0080)
            "raw_audio_frame_pcm24le_enabled",
            "reported_position_fix_enabled",
            "position_fix_gps_uere_m",
            "position_fix_stationary_std_floor_m",
            "position_fix_kde_admission_max_sigma_m",
        ),
    ),
    (
        "preprocess",
        "Preprocess",
        PipelineStageKind.PREPROCESS,
        ("preprocess_enabled", "audio_highpass_hz", "audio_lowpass_hz"),
    ),
    (
        "gates",
        "Gates",
        PipelineStageKind.GATE,
        (
            "trigger_rms",
            # --- Field Mode W3-attribution --- noise-floor-relative trigger
            "trigger_noise_floor_relative_enabled",
            "trigger_noise_floor_relative_snr_db",
            "trigger_noise_floor_rise_seconds",
            "trigger_noise_floor_fall_seconds",
            "trigger_noise_floor_warmup_seconds",
            "trigger_noise_floor_minimum_rms",
            "trigger_noise_floor_fluctuation_multiplier",
            "trigger_noise_floor_median_channel_level_enabled",
            "trigger_cross_channel_similarity_enabled",
            "trigger_short_block_excess_enabled",
            "trigger_short_block_seconds",
            # --- end Field Mode W3-attribution ---
            "trigger_cooldown_seconds",
            "omni_scan_enabled",
            "omni_scan_interval_seconds",
            "omni_scan_window_seconds",
            "omni_scan_min_rms",
            "omni_scan_shortest_clip_seconds",
            "omni_scan_clearest_channel_gate_enabled",
            # --- use-case Wave 2 (plan 2E) --- omni scan relative gate
            "omni_scan_noise_floor_relative_enabled",
            "omni_scan_relative_db",
            "dsp_stream_inactivity_evict_seconds",
            # --- localization overhaul --- Rust sidecar trigger
            "localization_trigger_noise_floor_relative_enabled",
            "localization_trigger_noise_floor_relative_db",
            "localization_trigger_short_block_excess_enabled",
            "localization_trigger_short_block_seconds",
            "localization_trigger_median_channel_level_enabled",
            "localization_trigger_cross_channel_similarity_enabled",
            # --- use-case plan 0A --- detector families (core/detector_family_settings.py)
            "localization_detector_family_policies",
            "localization_impulse_family_enabled",
            "localization_sustained_narrowband_family_enabled",
            "localization_continuous_source_cadence_enabled",
        ),
    ),
    (
        "localization",
        "Localization",
        PipelineStageKind.LOCALIZATION,
        (
            "localization_algorithm",
            "localization_strategy",
            "localization_window_seconds",
            "localization_max_tau_s",
            "localization_max_tau_seconds",
            "localization_band_min_hz",
            "localization_band_max_hz",
            "localization_intra_array_window_taper_fraction",
            "localization_intra_array_phat_beta",
            "localization_polarity_check_decisive_lobe_ratio",
            "localization_polarity_check_min_decisive_pairs",
            "localization_polarity_check_inverted_fraction",
            "localization_cross_node_band_max_hz",
            "localization_cross_node_window_taper_fraction",
            "localization_cross_node_phat_beta",
            # --- cross-node lag search clock margin (core/pair_search_window.py) ---
            "localization_cross_node_clock_margin_sigma",
            "localization_cross_node_clock_margin_max_seconds",
            "localization_srp_grid_resolution_m",
            "localization_search_padding_m",
            "localization_search_height_above_sensors_m",
            "localization_music_azimuth_step_deg",
            "localization_music_elevation_step_deg",
            "localization_subspace_freq_min_hz",
            "localization_subspace_freq_max_hz",
            "localization_refine_confidence_threshold",
            "localization_min_reportable_confidence",
            "localization_max_reportable_gdop",
            "min_sensors_for_2d",
            "min_sensors_for_3d",
            # per-channel solve participation (core/sensor_participation_settings.py)
            "localization_sensor_own_floor_gate_enabled",
            "localization_sensor_event_snr_db",
            "localization_sensor_noise_fluctuation_multiplier",
            "localization_sensor_event_block_seconds",
            "localization_sensor_event_anchor_radius_blocks",
            "localization_sensor_noise_floor_rise_seconds",
            "localization_sensor_noise_floor_fall_seconds",
            "localization_sensor_noise_floor_warmup_seconds",
            "localization_sensor_noise_floor_minimum_rms",
            "localization_sensor_clipping_full_scale_fraction",
            "localization_sensor_clipping_sample_fraction",
            # three-point-node height-constrained solve (core/height_constrained_localization_settings.py)
            "localization_height_constrained_enabled",
            "localization_height_constrained_source_z_min_m",
            "localization_height_constrained_source_z_max_m",
            "localization_height_constrained_max_radial_std_fraction",
            "localization_height_constrained_max_bearing_std_deg",
            "min_localization_confidence",
            "omni_audio_bearing_min_localization_confidence",  # localization overhaul
            "skip_localization_for_classification",
            "coordinate_mode",
            "localization_node_bearing_strength",
            # compact-array collapse guard (core/far_field_model_selection.py)
            "localization_curvature_evidence_timing_floor_seconds",
            "localization_compact_array_minimum_near_field_range_apertures",
            "localization_network_curvature_guard_enabled",  # plan 2.5
            # hard-coded geometry constants made configurable (TODO 2.2)
            "localization_cone_radial_std_floor_m",
            "localization_tdoa_outlier_scale_seconds",
            "localization_sound_speed_uncertainty_fraction",
            "localization_assumed_sound_speed_uncertainty_fraction",
            "localization_phase_slope_max_tau_seconds",
            "multi_node_bearing_fusion_enabled",
            "localization_bearing_cone_far_field_envelope_enabled",
            "multi_node_bearing_window_seconds",
            "multi_node_bearing_min_separation_deg",
            "multi_node_bearing_ttl_seconds",
            "multi_node_bearing_max_condition",
            "multi_node_bearing_max_miss_sigma",
            "multi_node_bearing_min_lateral_std_m",
            # --- use-case Wave 2 (plan 2F) --- propagation-scaled corroboration
            "multi_node_bearing_propagation_margin_seconds",
            "multi_node_bearing_maximum_propagation_window_seconds",
            "multi_node_bearing_assumed_source_speed_std_mps",
            "multi_node_bearing_maximum_emission_spread_seconds",
            "localization_cross_node_admission_enabled",
            "localization_cross_node_relative_energy_floor",
            # --- coverage race fix ---
            "localization_coverage_wait_all_streaming_nodes_enabled",
            "localization_coverage_stall_budget_seconds",
            "localization_coverage_total_cap_seconds",
            # --- per-pair window coverage (core/localization_pair_coverage.py) ---
            "localization_pair_min_covered_fraction",
            "localization_pair_coverage_gap_dilation_seconds",
            # --- geometry-derived event span (core/localization_event_timing.py) ---
            "localization_coverage_delivery_margin_seconds",
            "localization_event_span_clock_margin_sigma",
            "localization_event_span_max_cross_node_lag_seconds",
            "localization_coverage_max_pending_per_buffer",
            "localization_recent_event_solve_ledger_max_entries",  # use-case plan 0A
            # --- Field Mode W2-onset-srp ---
            "localization_onset_clustering_enabled",
            "onset_analysis_pre_trigger_seconds",
            "onset_analysis_post_trigger_seconds",
            "onset_buffer_wait_max_seconds",
            "onset_subband_count",
            "onset_hop_seconds",
            "onset_band_min_hz",
            "onset_band_max_hz",
            "onset_flux_threshold_mad_multiplier",
            "onset_min_separation_seconds",
            "onset_max_onsets_per_window",
            "onset_frame_seconds",
            "onset_frame_pre_roll_seconds",
            "onset_active_band_snr_db",
            "onset_narrowband_bandwidth_hz",
            "onset_srp_azimuth_step_deg",
            "onset_srp_elevation_step_deg",
            "onset_srp_grid_min_range_m",
            "onset_srp_grid_max_range_m",
            "onset_srp_grid_ring_count",
            "onset_srp_peaks_per_frame",
            "onset_srp_peak_min_relative_height",
            "onset_cluster_radius_m",
            "onset_cluster_range_fraction",
            "onset_cluster_angle_deg",
            "onset_cluster_min_weight_fraction",
            "onset_cluster_max_count",
            "onset_echo_min_lag_seconds",
            "onset_echo_max_lag_seconds",
            "onset_echo_min_independent_fraction",
            "onset_level_consistency_margin_db",
            "onset_persistence_min_independent_onsets",
            "onset_dedupe_ttl_seconds",
            # --- Field Mode S-fixes onset ---
            "onset_frame_max_intra_node_weight_share",
            "onset_srp_node_grid_ring_count",
            "onset_srp_node_grid_min_range_m",
            "onset_srp_node_grid_max_range_m",
            "onset_srp_node_grid_azimuth_step_deg",
            "onset_srp_node_grid_elevation_step_deg",
            "onset_ground_prior_enabled",
            "onset_node_height_above_ground_m",
            "onset_source_max_height_above_ground_m",
            "onset_planar_layout_max_flatness_ratio",
            "onset_height_mirror_min_score_ratio",
            "onset_range_profile_enabled",
            "onset_range_profile_min_range_m",
            "onset_range_profile_max_range_m",
            "onset_range_profile_sample_count",
            "onset_range_profile_cone_half_angle_deg",
            "onset_range_profile_cone_step_deg",
            "onset_range_profile_support_ratio",
            "onset_range_observable_max_interval_ratio",
            "onset_range_observable_interval_floor_aperture_fraction",
            "onset_near_node_level_tolerance_db",
            "onset_same_source_max_tdoa_difference_seconds",
            "onset_compact_array_max_aperture_m",
            "localization_collinear_mirror_max_aspect_ratio",
            # --- end Field Mode S-fixes onset ---
            # --- end Field Mode W2-onset-srp ---
            # --- Field Mode W3-attribution ---
            "onset_attribution_enabled",
            "onset_attribution_audible_snr_db",
            "onset_attribution_dominance_margin_db",
            "onset_attribution_spreading_tolerance_db",
            "onset_attribution_loco_enabled",
            "onset_attribution_loco_max_reruns_per_window",
            "onset_attribution_loco_min_confidence",
            "onset_attribution_loco_label_margin",
            "onset_attribution_loco_collapse_ratio",
            "onset_attribution_loco_stft_frame_seconds",
            "onset_attribution_loco_noise_floor_percentile",
            "onset_attribution_loco_mask_active_snr_db",
            "onset_attribution_loco_mask_release_seconds",
            "onset_attribution_loco_mask_max_seconds",
            "onset_attribution_loco_mask_band_padding_hz",
            "onset_attribution_promote_band_distinct_tentative",
            "onset_window_label_reconciliation_enabled",
            "onset_window_label_reconciliation_timeout_seconds",
            "onset_sibling_report_max_per_analysis_window",
            # --- end Field Mode W3-attribution ---
            # --- localization overhaul --- solve geometry, pair admission, clock evidence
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
            "localization_clock_pair_weighting_enabled",  # C3
            "localization_timeline_step_reanchor_enabled",
            "localization_timestamp_step_confirm_frames",
            "localization_late_frame_reanchor_stale_seconds",
            "localization_timeline_drift_slew_fraction",
            "localization_timeline_rate_fit_enabled",  # plan 4F
            "localization_clock_measured_residual_uncertainty_enabled",  # plan 4G
            "localization_solver_floor_relative_db",
            "localization_sensor_registry_stale_seconds",
            "sidecar_geometry_push_estimate_move_threshold_m",
            "sidecar_geometry_reconcile_interval_seconds",
        ),
    ),
    (
        "beamform",
        "Beamform",
        PipelineStageKind.BEAMFORM,
        (
            "beamformer_type",
            "beamformed_classification_min_sensor_count",
            "beamformed_classification_confidence_margin",
            "mvdr_diagonal_loading",
            "classifier_render_high_band_reference_mic_enabled",
            "classifier_render_f32le_enabled",  # plan 4E
        ),
    ),
    (
        "classification",
        "Classification",
        PipelineStageKind.CLASSIFIER,
        (
            "classification_audio_source",
            "classification_window_seconds",
            "classifier_routing_config_path",
            "classifier_stage_timeout_seconds",
            "classification_stage_timeout_seconds",
            "birdnet_enabled",
            "birdnet_chunked_dispatch_enabled",
            "birdnet_trigger_min_confidence",
            "birdnet_geo_min_confidence",
            "birdnet_pool_size",
            "birdnet_session_overlap_seconds",
            "birdnet_batch_max_wait_seconds",
            "birdnet_batch_max_size",
            "birdnet_direct_inference",
            "birdnet_direct_num_threads",
            # ── BirdNET+ V3.0 (Field Mode W1-birdnet-v3) ──
            "birdnet_model_version",
            "birdnet_v3_model_path",
            "birdnet_v3_labels_path",
            "birdnet_v3_species_list_path",
            "birdnet_v3_min_window_seconds",
            "birdnet_v3_max_window_seconds",
            "birdnet_v3_window_overlap_seconds",
            "birdnet_v3_max_nonfinite_sample_fraction",
            "birdnet_v3_pad_noise_floor_percentile",
            "birdnet_v3_num_threads",
            # ── end BirdNET+ V3.0 ──
            "drone_head_enabled",
            "drone_head_model_path",
            "drone_head_min_confidence",
            "drone_head_min_frame_fraction",
            "drone_head_ambient_margin",
            "drone_head_min_mean_confidence",
            "drone_head_min_winning_frame_count",  # use-case plan 3E
            "stt_enabled",
            "stt_model_id",
            "stt_model_cache_dir",
            "stt_trigger_min_confidence",
            "yamnet_min_confidence",
            "yamnet_input_target_rms",
            "yamnet_max_input_gain",
            "classification_texture_gate_enabled",
            "classification_texture_gate_contrast_db",
            "classification_texture_gate_flatness_min",
            "classification_texture_gate_confidence_factor",
            "classification_priority_enabled",
            "classification_priority_track_radius_m",
            "classification_priority_track_cache_seconds",
            "classification_priority_buckets",
            "classification_priority_track_weight",
            "classification_priority_confidence_weight",
            "classification_priority_tier_weight",
            "classification_priority_signal_weight",
            "classification_priority_corroboration_weight",
            "detection_min_confidence",
            "taxonomy_config_path",
            "point_network_clip_classification_enabled",  # localization overhaul
            # --- use-case plan 0A --- event clips + score pooling
            "classifier_event_clip_enabled",
            "classifier_event_clip_seconds",
            "classifier_event_clip_pre_onset_seconds",
            "classifier_event_clip_min_interval_seconds",
            "classifier_score_pooling",
            # --- use-case plan 3E --- continuous-source clips
            "classifier_continuous_clip_enabled",
            "classifier_continuous_clip_min_interval_seconds",
        ),
    ),
    (
        "tracking",
        "Tracking",
        PipelineStageKind.TRACKING,
        (
            "tracking_filter",
            "association_distance_m",
            "association_max_gate_m",
            "association_chi2_gate",
            "association_gate_scales_with_covariance_enabled",
            "kalman_process_noise",
            "kalman_measurement_noise",
            "track_stale_seconds",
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
            "association_category_gate_enabled",
            "association_fingerprint_weight",
            "track_fingerprint_alpha",
            "track_fingerprint_top_k",
            "dormant_reacquire_enabled",
            "dormant_ttl_seconds",
            "dormant_reacquire_radius_m",
            "dormant_fingerprint_min_similarity",
            "dormant_confidence_half_life_seconds",
            "dormant_max_records",
            # --- Field Mode W2-tracker ---
            "tracking_perched_position_diffusion_m2_per_second",
            "tracking_perched_relocation_snap_distance_m",
            "tracking_perched_relocation_gate_max_m",
            "tracking_perched_relocation_min_silence_seconds",
            "tracking_perched_relocation_ghost_seconds",
            "tracking_species_log_odds_enabled",
            "tracking_species_log_odds_label_categories",
            "tracking_species_log_odds_prior_probability",
            "tracking_species_log_odds_per_update_cap",
            "tracking_species_log_odds_total_cap",
            "tracking_species_log_odds_evidence_top_k",
            "tracking_species_display_min_belief",
            "tracking_species_belief_exposed_top_n",
            "tracking_partial_constraint_binding_enabled",
            "tracking_partial_binding_window_seconds",
            "tracking_partial_binding_bearing_sigma_deg",
            "tracking_partial_binding_hyperbola_sigma_m",
            "tracking_partial_binding_snr_level_margin_db",
            "tracking_partial_binding_max_normalized_residual",
            "tracking_partial_binding_species_top_k",
            "tracking_partial_binding_soft_update_gain",
            "tracking_partial_binding_ambiguity_score_ratio",
            "birdnet_two_threshold_enabled",
            "birdnet_localize_to_track_min_confidence",
            # --- end Field Mode W2-tracker ---
            # --- Field Mode S-fixes tracking ---
            "tracking_species_association_gate_enabled",
            "tracking_species_association_confident_probability",
            "tracking_species_association_detection_claim_probability",
            "tracking_perched_concurrent_perch_guard_enabled",
            "tracking_perched_concurrent_activity_seconds",
            # --- end Field Mode S-fixes tracking ---
            # --- Field Mode W3-birdnet-cutover ---
            "birdnet_v3_trigger_min_confidence",
            "birdnet_v3_localize_to_track_min_confidence",
            "birdnet_v3_species_display_min_belief",
            "birdnet_v3_label_migration_enabled",
            "birdnet_two_threshold_require_tracker_companions",
            # --- end Field Mode W3-birdnet-cutover ---
            # --- localization overhaul --- one position observation per solve
            "tracking_mode_by_category",
            "association_fix_pair_gate_enabled",
            "association_fix_pair_gate_by_category",
            "position_observation_queue_max_items",
            "position_observation_unclassified_track_policy",
            "position_observation_solve_ledger_max_entries",
            "position_observation_solve_id_memory_max_entries",
            "position_observation_held_fix_max_wait_seconds",
            "position_observation_event_solve_hold_enabled",
            # --- use-case plan 0B --- fast-target tracking + live track
            # publishing (core/fast_target_tracking_settings.py)
            "tracking_two_point_velocity_initialization_enabled",
            "tracking_aerial_category_enabled",
            "track_stale_seconds_aerial",
            "kalman_process_noise_aerial",
            "tracking_speed_aware_association_gate_enabled",
            "tracking_speed_aware_association_gate_scale",
            "live_track_publishing_enabled",
            "live_track_provisional_tracks_visible_enabled",
            # use-case Wave 3: publisher tuning + two-point birth-pairing bounds
            "tracking_two_point_velocity_initialization_max_birth_speed_mps",
            "tracking_two_point_velocity_initialization_max_pairing_seconds",
            "live_track_publish_min_interval_seconds",
            "live_track_stale_after_seconds",
            "live_track_removal_sweep_interval_seconds",
            "live_track_publish_queue_max_items",
        ),
    ),
    (
        "fusion",
        "Fusion Pipeline",
        None,
        (
            "fusion_worker_count",
            "fusion_event_queue_size",
            "fusion_localization_queue_size",
            "fusion_classification_queue_size",
            "fusion_rules_queue_size",
            "drop_on_backpressure",
            "fusion_drop_on_backpressure",
            "fusion_backpressure_drop_policy",
            "fusion_report_window_localized_emission_cap",
            "fusion_offline_replay_mode",
            "localized_handoff_duplicate_merge_max_separation_m",  # localization overhaul
            # what the status calls stopped (core/detection_progress_settings.py)
            "detection_health_quiet_seconds",
            "detection_health_stall_seconds",
            "detection_health_failure_window_max_items",
            "detection_health_failure_share",
            "detection_health_failure_end_share",
            "detection_health_failure_run_items",
            "detection_health_failure_min_items",
            "detection_health_failure_sparse_seconds",
        ),
    ),
    # --- Field Mode W3-entity ---
    (
        "bird_entities",
        "Bird Entities",
        None,
        (
            "entity_reporting_enabled",
            "entity_reporting_label_categories",
            "entity_absorption_window_seconds",
            "entity_absorption_max_fix_distance_m",
            "entity_absorption_max_node_distance_m",
            "entity_absorption_max_bearing_difference_deg",
            "entity_pinpointed_max_horizontal_uncertainty_m",
            "entity_spatial_state_hold_seconds",
            "entity_expiry_seconds",
            "entity_bearing_default_half_width_deg",
            "entity_bearing_min_half_width_deg",
            "entity_bearing_max_half_width_deg",
            "entity_uncertainty_sigma_multiplier",
            "entity_notification_grace_seconds",
            "entity_maintenance_interval_seconds",
            "entity_max_tracked_entities",
            # --- Field Mode S-fixes tracking ---
            "entity_absorption_min_species_belief",
            "entity_absorption_covariance_gate_enabled",
            "entity_absorption_chi2_gate",
            "entity_absorption_min_fix_distance_m",
            "entity_concurrent_fix_window_seconds",
            "entity_bearing_evidence_absorption_enabled",
            "entity_canonical_row_fused_position_enabled",
            # --- end Field Mode S-fixes tracking ---
        ),
    ),
    # --- end Field Mode W3-entity ---
    # Recording objects / trajectories / speech contract groups (one entry per contract).
    *RECORDING_OBJECTS_CONFIG_GROUPS,
    (
        "rules_alerts",
        "Rules & Alerts",
        PipelineStageKind.RULES,
        ("rules_config_path",),
    ),
    (
        "storage_retention",
        "Storage & Retention",
        None,
        (
            "snippet_retention_seconds",
            "retention",
            "retention_yamnet_audio_seconds",
            "retention_birdnet_audio_seconds",
            "retention_drone_audio_seconds",
            "retention_alert_audio_seconds",
            "retention_detection_metadata_seconds",
            "retention_effector_snapshot_seconds",
            "retention_alert_actions_seconds",
            "retention_policy_path",
            "transcript_retention_seconds",
            "capture_final_tracks_settle_seconds",
        ),
    ),
    (
        "federation",
        "Federation",
        None,
        ("federation",),
    ),
    (
        # The "hass" block moved here out of rules_alerts once the MQTT bridge
        # became real: it is an integration in its own right, not a rules knob,
        # and this group id lines up with the /settings/integrations page.
        "integrations",
        "Integrations",
        None,
        ("hass",),
    ),
    (
        "system",
        "System & Site",
        None,
        (
            "cop",
            "default_temperature_c",
            "default_humidity",
            "shared_sound_speed_enabled",  # plan 4J
            "environment_reading_max_age_seconds",
            "node_degraded_after_seconds",
            "node_offline_after_seconds",
            "site_origin",
        ),
    ),
)

# Read-only meta keys that carry no editable value (backend probe lists, override
# bookkeeping). Explicitly allowlisted so the coverage test stays exhaustive.
UNGROUPED_KEYS: frozenset[str] = frozenset(
    {
        "classifier_backends_available",
        "persisted_override_keys",
    }
)

# Union of every flat key that belongs to a stage group. Used by the pipeline
# graph builder to decide whether a `config_key` is deep-linkable.
GROUPED_CONFIG_KEYS: frozenset[str] = frozenset(
    key for (_id, _title, _stage, keys) in CONFIG_STAGE_GROUPS for key in keys
)

EXPOSED_CONFIG_KEYS: frozenset[str] = GROUPED_CONFIG_KEYS | UNGROUPED_KEYS


def settings_field_group_placements(settings_field_names) -> dict[str, list[str]]:
    """Map each Settings field name to every group id that claims it.

    A field is claimed by a group when it is one of the group's flat keys, is
    built into one of the group's composite flat keys, or is listed for that
    group in ``SETTINGS_FIELDS_NOT_IN_FLAT_CONFIG_BY_GROUP``. A correct registry
    yields exactly one group per field; the coverage test asserts that.
    """
    placements: dict[str, list[str]] = {name: [] for name in settings_field_names}
    for group_id, _title, _stage, keys in CONFIG_STAGE_GROUPS:
        for key in keys:
            if key in placements:
                placements[key].append(group_id)
            for field_name in COMPOSITE_FLAT_KEY_SETTINGS_FIELDS.get(key, ()):
                if field_name in placements:
                    placements[field_name].append(group_id)
    for group_id, field_names in SETTINGS_FIELDS_NOT_IN_FLAT_CONFIG_BY_GROUP.items():
        for field_name in field_names:
            if field_name in placements:
                placements[field_name].append(group_id)
    return placements


def group_flat_config(flat: dict) -> dict:
    """Regroup a flat ``get_config`` dict into stage groups + ungrouped.

    Returns ``{groups: [...], ungrouped: {...}, persisted_override_keys: [...]}``.
    Unknown keys (not in any group and not in UNGROUPED_KEYS) fall into
    ``ungrouped`` so the projection never silently drops a key.
    """
    groups_out = []
    consumed: set[str] = set()
    for group_id, title, stage, keys in CONFIG_STAGE_GROUPS:
        entries = []
        for key in keys:
            if key in flat:
                entries.append({"key": key, "value": flat[key]})
                consumed.add(key)
        groups_out.append(
            {
                "id": group_id,
                "title": title,
                "stage": stage.value if stage is not None else None,
                "entries": entries,
            }
        )
    ungrouped = {
        key: value
        for key, value in flat.items()
        if key not in consumed
    }
    return {
        "groups": groups_out,
        "ungrouped": ungrouped,
        "persisted_override_keys": flat.get("persisted_override_keys", []),
    }
