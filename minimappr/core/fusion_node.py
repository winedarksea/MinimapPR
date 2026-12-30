"""Fusion node runtime for staged ingest/localization/classification/rules.

FusionNode is a thin coordinator that delegates to focused subsystem
components:

- ``IngestProcessor`` — PCM decode, preprocessing, buffer insertion,
  observation persistence, and trigger evaluation.
- ``ClassificationOrchestrator`` — omni vs. beamformed classification path
  selection, label resolution, and confidence comparison.
- ``DetectionAssembler`` — builds ``DetectionEvent``, writes snippets,
  persists detections and pings.
- ``RetentionPolicy`` — retention tier determination.

FusionNode owns the pipeline queues, worker lifecycle, and stage routing.
"""

from __future__ import annotations

import asyncio
import inspect
import itertools
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import aiosqlite
import numpy as np

from minimappr.api.rust_dsp_manifests import LocalizedClassifierRenderRequest
from minimappr.classifiers.base import AudioClassifier
from minimappr.classifiers.clip_kind_routing import classifier_clip_kind_scope
from minimappr.classifiers.score_pooling import product_score_pooling_override
from minimappr.classifiers.birdnet_two_threshold import detection_is_below_display_threshold
from minimappr.config import Settings
from minimappr.core.sensor_polarity import SensorPolarityMonitor, polarity_check_config_from_settings
from minimappr.core.assembly import DetectionAssembler
from minimappr.core.assembly_track_resolution import label_observed_solve_track_without_report
from minimappr.core.multi_node_bearing_fusion import (
    LATERAL_VARIANCE_FLOOR_M2 as BEARING_LATERAL_VARIANCE_FLOOR_M2,
    BearingFusionResult,
    BearingFusionStore,
    BearingObservation,
)
from minimappr.core.bearing_emission_alignment import fuse_bearings_emission_aligned
from minimappr.core.bearing_fusion_partial_constraints import (
    BearingFusionPartialConstraintConfig,
    partial_constraints_from_bearing_fusion,
)
from minimappr.core.bearing_fusion_track_velocity import track_velocity_on_cone
from minimappr.core.audio_buffer import AudioCoverageStats, MultiSensorBuffer, coverage_stats_for_mask
from minimappr.core.audio_outage_recorder import AudioOutageRecorder
from minimappr.core.event_loop_stall_monitor import EventLoopStallMonitor
from minimappr.core.beamforming import create_beamformer
from minimappr.core.classification_chunking import ClassificationChunkingPolicy
from minimappr.core.classification import ClassificationOrchestrator, ClassifiedResult
from minimappr.core.classification_empty_outcome import resolve_classification_without_detections
from minimappr.core.classification_priority import (
    PriorityStageQueue,
    PriorityWeights,
    priority_key,
    score_significance,
)
from minimappr.core.detection_progress import DetectionProgressTracker
from minimappr.core.detection_progress_settings import detection_progress_limits_from_settings
from minimappr.core.degradation import CapabilityDegradationModel
from minimappr.core.environment import StaticEnvironmentProvider
from minimappr.core.geo import LocalCoordinateFrame
# Stage carriers are re-exported: callers and tests import them from this module.
from minimappr.core.height_constrained_ingest import height_constrained_ingest_applies, solve_three_point_nodes_ingest
from minimappr.core.fusion_stage_carriers import (  # noqa: F401
    DetectionProduct,
    EventCandidate,
    LocalizationBranch,
    LocalizedCandidate,
)
from minimappr.core.cluster_registry import ClusterRegistry
from minimappr.core.cross_node_timing_trust import restrict_cross_node_excluded_sensor_ids
from minimappr.core.birdnet_label_categories import correct_persisted_birdnet_species_label_categories
from minimappr.core.onset_srp_localization_stage import LOCALIZATION_METHOD_NAME as ONSET_SRP_LOCALIZATION_METHOD
from minimappr.core.onset_srp_localization_stage import OnsetSrpLocalizationStage
from minimappr.core.onset_survey_classification import count_survey_classification_labels
from minimappr.core.sensor_span_coverage_wait import SensorStreamActivityTracker, await_sensor_span_coverage
from minimappr.core.onset_cluster_attribution_stage import OnsetClusterAttributor  # Field Mode W3-attribution
from minimappr.core.onset_window_label_reconciliation import OnsetWindowLabelReconciler, WindowSibling
from minimappr.core.ingest_relative_trigger import NoiseFloorRelativeTrigger  # Field Mode W3-attribution
from minimappr.core.localization_sensor_participation import (
    finalize_solve_sensor_selection,
    select_participating_sensors,
    triggering_node_sensor_ids,
)
from minimappr.core.sensor_level_tracker import SensorLevelTracker
from minimappr.core.sensor_participation_settings import sensor_participation_config_from_settings
from minimappr.core.sound_speed_uncertainty import solve_sound_speed_uncertainty_fraction
from minimappr.core.ingest_same_event_gate import same_event_gate_from_settings
from minimappr.core.ingest_same_sound_gate import SameSoundTriggerGate
from minimappr.core.ingest_detector_family_adapters import build_python_ingest_detector_family_dispatcher
from minimappr.core.ingest_node_state_reset import NodeTriggerStateResetTracker
from minimappr.core.python_ingest_continuous_classifier_clip import (
    PythonIngestContinuousClassifierClips,
    python_direct_classifier_clip_kind,
)
from minimappr.core.python_ingest_detector_family_solve import (
    candidate_is_continuous_source_cadence,
    family_classification_features,
    family_classification_score_pooling_request,
    family_classifier_clip_span,
    family_node_local_window_seconds,
    family_solve_reads_every_covered_sensor,
    family_solve_window,
)
from minimappr.core.python_ingest_event_span import (
    broadband_window_holding_last_arrival,
    python_ingest_event_timing,
    required_coverage_deadline_seconds,
    solve_temperature_conditions,
)
from minimappr.core.node_registry_solve_snapshot import (
    READ_NODE_POSITION_STD_FROM_REGISTRY,
    ReadNodePositionStdFromRegistry,
)
from minimappr.core.ingest import EnvironmentUpdater, IngestProcessor
from minimappr.core.live_ingest_state import LiveIngestState
from minimappr.core.localized_render_handoff import LocalizedRenderHandoff
from minimappr.core.localized_render_handoff_hooks import (
    SOLVE_ORIGIN_PYTHON_INGEST,
    build_localization_seam_collaborators,
)
from minimappr.core.position_observation import position_observation_solve_id
from minimappr.core.point_network_call_classification import PointNetworkCallClassifier
from minimappr.core.point_network_call_requests import classify_python_ingest_call, register_python_ingest_call
from minimappr.core.python_ingest_solve_exclusions import (
    SolveSensorExclusionLedger,
    counts_by_reason,
    python_ingest_excluded_sensor_features,
)
from minimappr.core.position_observation_pipeline import classified_solve_resolver
from minimappr.core.speech_pipeline_factory import build_speech_pipeline  # speech contract (C3)
from minimappr.core.localization import LocalizationError
from minimappr.core.localization_pair_coverage import coverage_admitted_sensor_ids, sensor_pair_coverage_for_solve
from minimappr.core.localization_window_highpass_skip import (
    IngestChainEpochs,
    ingest_highpassed_node_ids,
    node_id_from_sensor_id,
    sole_window_highpass_order,
)
from minimappr.core.localization_uncertainty import (
    clamp_covariance_eigenvalues_range_proportional,
    range_observability_from_covariance,
)
from minimappr.core.node_registry import BAKED_HEADING_NOT_REPORTED, NodeRegistry
from minimappr.core.pair_timing_uncertainty import ClockUncertaintyPolicy
from minimappr.core.reported_position_fix import ReportedPositionFixPolicy
from minimappr.core.pipeline_drop_summary import ORDINARY_DROP_REASONS, PipelineDropSummary
from minimappr.core.omni_scan_new_audio import OmniScanNewAudioTracker
from minimappr.core.pipeline_realtime import DetectionDelaySource, PipelineRealtimeTracker
from minimappr.core.bearing_cone_radial_envelope import covariance_with_radial_std_at_least
from minimappr.core.range_projection import (
    LEGACY_PRIOR_PROJECTED,
    RANGE_ASYMPTOTIC,
    RANGE_BEARING_PROJECTED,
    RANGE_BOUNDARY,
    RANGE_REFINED,
    UNOBSERVABLE_RANGE_MODES,
    apply_unobservable_range_haircut,
    normalize_range_mode,
)
from minimappr.core.preprocessing import (
    NodePreprocessorFactory,
    create_classification_preprocessor,
    create_localization_preprocessor,
)
from minimappr.core.report_window_sibling_cluster_policy import (
    ReportWindowSiblingClusterPolicyConfig,
    sibling_report_window_bounds_from_features,
)
from minimappr.core.reporting_fusion import ReportingFusionPolicy
from minimappr.core.time_bound_label_fanout import python_direct_time_bound_classification
from minimappr.core.detector_family_settings import python_direct_score_pooling_request
from minimappr.core.absorbed_call_rules import AbsorbedCallRuleQueue
from minimappr.core.alert_evidence import EVIDENCE_PAYLOAD_KEY, AlertEvidenceRecorder
from minimappr.core.coyote_candidate_recorder import CoyoteCandidateRecorder
from minimappr.core.heard_call_evidence import HeardCallEvidence
from minimappr.core.entity_reporting_coordinator import build_entity_reporting_coordinator  # Field Mode W3-entity
from minimappr.core.retention import RetentionPolicy
# --- Field Mode W3-birdnet-cutover ---
from minimappr.classifiers.birdnet_threshold_set import warn_on_two_threshold_without_companions
from minimappr.classifiers.birdnet_v3_label_migration import (
    birdnet_v3_rule_transform,
    migrate_permanent_labels_for_birdnet_v3,
    migrate_taxonomy_for_birdnet_v3,
)
# --- end Field Mode W3-birdnet-cutover ---
from minimappr.core.rule_action_handlers import NoSenderRuleActionHandler
from minimappr.core.rules import ConfigRuleEngine, LoggingRuleActionHandler, WebsocketRuleActionHandler
from minimappr.core.taxonomy import RuntimeTaxonomyProvider
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.interfaces import (
    ActionDescriptor,
    Beamformer,
    EnvironmentProvider,
    Localizer,
    RuleActionHandler,
    RuleEngine,
    StorageBackend,
    TaxonomyProvider,
)
from minimappr.models import (
    AlertStatus,
    DetectionEvent,
    EnvironmentSampleIn,
    GeoPoint,
    IngestFrameRequest,
    IngestFrameResponse,
    NodeSpec,
    RetentionTier,
    TimeQuality,
    TrackState,
    TranscriptRecord,
    spatial_display_mode_for_detection,
)
from minimappr.utils.audio import rms


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FusionMetrics:
    ingest_requests: int = 0
    frames_accepted: int = 0
    frames_rejected: int = 0
    frames_zero_padded_degraded: int = 0
    # Selected sensors whose *localization* window was degraded by zero fill
    # (frames_zero_padded_degraded counts classification windows), the sensors
    # left out of a solve for it, and the pairs that coverage dropped /
    # down-weighted (core/localization_pair_coverage.py).
    localization_frames_zero_padded_degraded: int = 0
    localization_sensors_coverage_excluded_count: int = 0
    localization_pairs_coverage_excluded_count: int = 0
    localization_pairs_coverage_downweighted_count: int = 0
    frame_sequence_gaps: int = 0
    triggers_enqueued: int = 0
    triggers_dropped_queue_full: int = 0
    localization_stage_in: int = 0
    localization_stage_out: int = 0
    localization_failures: int = 0
    classification_stage_in: int = 0
    classification_stage_out: int = 0
    classification_failures: int = 0
    rules_stage_in: int = 0
    rules_stage_out: int = 0
    rules_failures: int = 0
    detections_emitted: int = 0
    detections_suppressed_by_zone: int = 0
    stage_drops_backpressure: int = 0
    beamforming_failures: int = 0
    environment_samples_ingested: int = 0
    environment_samples_persisted: int = 0
    localization_fallback_count: int = 0
    localization_tier_full_3d_count: int = 0
    localization_tier_2d_count: int = 0
    localization_config_bypassed_count: int = 0
    localization_band_aliased_count: int = 0
    localization_prior_projected_count: int = 0
    localization_range_asymptotic_count: int = 0
    localization_range_boundary_count: int = 0
    localization_single_node_python_solved_count: int = 0
    localization_single_node_python_fallback_count: int = 0
    # Three point nodes (height-constrained solve): a placed fix or bearing,
    # a heard outcome (stays at its node), and input refused for a missing or
    # inconsistent error statement. Both ingest paths count here.
    localization_height_constrained_solved_count: int = 0
    localization_height_constrained_heard_count: int = 0
    localization_height_constrained_input_rejected_count: int = 0
    localization_solver_unconverged_count: int = 0
    localization_covariance_missing_count: int = 0
    localization_range_observability_low_count: int = 0
    localization_covariance_range_capped_count: int = 0
    localization_amplitude_prior_used_count: int = 0
    localization_amplitude_prior_clamped_count: int = 0
    track_multi_node_association_count: int = 0
    tracks_multi_node_active: int = 0
    track_dormant_reacquired_count: int = 0
    localization_bearing_fusion_attempt_count: int = 0
    localization_bearing_fusion_fused_count: int = 0
    localization_bearing_fusion_degenerate_count: int = 0
    localization_bearing_fusion_stale_count: int = 0
    localization_bearing_fusion_disagreement_count: int = 0
    last_bearing_fusion_contributor_count: int = 0
    # Wired from PairMeasurementStats via the localization result (Phase 5).
    # (`candidates_coalesced` / `cross_node_wait_timeout` were removed: they
    # described a coalescing/wait stage that was never implemented — no writer
    # existed, so they read 0 forever and masqueraded as runtime signals.)
    localization_cross_node_pairs_measured_count: int = 0
    last_cross_node_pair_count: int = 0
    # Cross-node TDOA pairs refused because a sensor's node clock is
    # FREE_RUNNING and skewed past trust (core/cross_node_timing_trust.py),
    # from the solve paths and the onset-SRP stage.
    localization_cross_node_pairs_untrusted_clock_excluded_count: int = 0
    localization_cross_node_pairs_residual_gated_excluded_count: int = 0
    # Inverted-mic check (core/sensor_polarity.py): decisive positive-lobe
    # intra-array pairs, those whose correlation peaked negative, and the
    # sensors whose pairs mostly do.
    localization_polarity_decisive_pair_count: int = 0
    localization_polarity_inverted_pair_count: int = 0
    sensors_suspected_inverted_polarity: list[str] = field(default_factory=list)
    # Other-node sensors admitted past the top-N energy selection (Phase 5
    # cross-node admission; 0 unless localization_cross_node_admission_enabled).
    localization_cross_node_admitted_sensor_count: int = 0
    # Solve channels kept only because they stood over their own noise floor
    # (the array-wide trigger_rms bar dropped them; core/localization_sensor_participation.py).
    localization_sensor_own_floor_admitted_count: int = 0
    # Solve channels dropped for clipping while a sibling on their node was not.
    localization_sensor_clipping_excluded_count: int = 0
    localization_rejected_out_of_range_count: int = 0
    # Solves demoted to omni by the quality gate because their geometry could not
    # support a point fix (see _localization_quality_is_reportable).
    localization_rejected_low_quality_count: int = 0
    # Omni-audio Rust renders whose srp_phat solve passed the gates and kept its
    # position (core/handoff_spatial_status.py); counted per render.
    omni_audio_render_bearing_carried_count: int = 0
    # Omni-audio Rust renders with a qualified srp_phat solve left omni at the
    # node because the solve confidence was below
    # omni_audio_bearing_min_localization_confidence; counted per render.
    omni_audio_render_bearing_below_confidence_floor_count: int = 0
    # Continuous omni-scan results discarded before reporting because the node
    # has no registered sensors any more (unplaced nodes are counted by the
    # scanner itself: omni_scanner.scans_skipped_node_position_missing).
    omni_scan_dropped_no_sensors_count: int = 0
    # 2D-tier solves whose falsely-tight vertical variance had to be widened.
    localization_vertical_variance_floored_count: int = 0
    localization_stage_total_time_ms: float = 0.0
    localization_stage_max_time_ms: float = 0.0
    # Classification-lane twins of the localization timings above. Added after
    # the 2026-08-01 live-box review: the lane was 16 minutes behind realtime
    # and there was no per-item cost metric to prove where the time went.
    classification_stage_total_time_ms: float = 0.0
    classification_stage_max_time_ms: float = 0.0
    # Ingest-to-DSP-result latency, split into queue wait vs. compute time so
    # "slow because of load" and "slow because of compute" are distinguishable.
    # Mirrors the Rust sidecar's `IngestDiagnostics` (`diagnostics.rs`) —
    # field names/semantics are kept parallel for the
    # `/api/v1/diagnostics/summary` side-by-side comparison.
    ingest_queue_wait_total_ms: float = 0.0
    ingest_queue_wait_max_ms: float = 0.0
    ingest_queue_wait_count: int = 0
    ingest_processing_total_ms: float = 0.0
    ingest_processing_max_ms: float = 0.0
    ingest_processing_count: int = 0
    stage_timeout_count: int = 0
    last_localization_algorithm: str = "gcc_phat"
    last_attempted_algorithm: str = "gcc_phat"
    beamform_renders: int = 0
    beamform_failures: int = 0
    birdnet_chunk_dispatches_suppressed: int = 0
    # Localized candidates skipped BEFORE the beamform render because their
    # (node, reporting window) already emitted the configured cap of localized
    # detections (report_window_localized_emission_cap; 0 = gate off).
    classification_pregate_skipped_count: int = 0
    # Silent-drop visibility: each pipeline stage may return without emitting a
    # downstream item (e.g. localization buffer miss, classifier suppression).
    # These dicts make the previously-invisible drops countable per reason.
    localization_drops_by_reason: dict[str, int] = field(default_factory=dict)
    # --- coverage race fix --- why each window-coverage wait returned (see sensor_span_coverage_wait).
    localization_coverage_wait_stop_reasons: dict[str, int] = field(default_factory=dict)
    localization_coverage_wait_max_ms: float = 0.0
    classification_drops_by_reason: dict[str, int] = field(default_factory=dict)
    rules_drops_by_reason: dict[str, int] = field(default_factory=dict)
    # Plan 1E: labels the low-priority survey classifications named (onset_survey_classification).
    survey_classification_label_counts: dict[str, int] = field(default_factory=dict)
    # Worker exception visibility: unexpected exceptions caught by each worker loop.
    # Keyed by exception class name so persistent bugs surface without drowning logs.
    localization_exceptions_by_type: dict[str, int] = field(default_factory=dict)
    classification_exceptions_by_type: dict[str, int] = field(default_factory=dict)
    rules_exceptions_by_type: dict[str, int] = field(default_factory=dict)
    # Wall-clock timestamps used to derive "active drought" — triggers firing
    # while detections stall. Both default to 0 so status() can detect "never".
    last_detection_emission_ns: int = 0
    last_trigger_enqueue_ns: int = 0
    # --- P5 one observation per solve (core/position_observation_pipeline.py) ---
    position_observations_received: int = 0
    position_observations_not_tracker_eligible: int = 0
    position_observations_duplicate_solve: int = 0
    position_observations_dropped_queue_full: int = 0
    position_observations_applied: int = 0
    position_observations_track_not_started: int = 0
    position_observations_deferred_ambiguous: int = 0
    position_observations_apply_failed: int = 0
    position_observation_labels_attached: int = 0
    position_observation_classified_updates: int = 0
    position_observation_provisional_tracks_retracted: int = 0
    # Rust event-only solves the handoff gates turned omni: never observed, so never a track
    # (position_observation_* above stay at 0 for them).
    position_observation_event_solves_not_localized: int = 0
    # --- P7 point-network clip classification (core/point_network_call_classification.py) ---
    point_network_clip_classified_count: int = 0
    point_network_clip_unavailable_count: int = 0
    point_network_clip_species_uncertain_count: int = 0
    point_network_request_unresolved_sensor_count: int = 0
    # --- P8 sensors left out of Python-ingest solves, once per solve
    # (core/python_ingest_solve_exclusions.py), synced in status(): totals and the recent window ---
    localization_excluded_sensor_counts_by_reason: dict[str, int] = field(default_factory=dict)
    localization_excluded_sensor_counts_by_sensor: dict[str, dict[str, int]] = field(default_factory=dict)
    localization_excluded_sensor_recent_counts_by_reason: dict[str, int] = field(default_factory=dict)
    localization_excluded_sensor_recent_counts_by_sensor: dict[str, dict[str, int]] = field(default_factory=dict)
    localization_excluded_sensor_recent_window_seconds: float = 0.0
    # Hold rule: fixes held for their classification, and how each was resolved.
    position_observations_held_for_label: int = 0
    position_observations_held_applied_with_label: int = 0
    position_observations_held_applied_geometry_only: int = 0
    position_observations_held_dropped: int = 0
    # --- Field Mode W2-onset-srp ---
    onset_clustering_window_count: int = 0
    onset_clustering_accepted_cluster_count: int = 0
    onset_clustering_tentative_cluster_count: int = 0
    onset_clustering_echo_cluster_count: int = 0
    # Lost-packet coverage per onset frame (core/onset_frame_coverage.py): frames with
    # no admissible reference sensor, and pair curves weighted by joint coverage.
    onset_clustering_frames_coverage_excluded_count: int = 0
    onset_clustering_pairs_coverage_downweighted_count: int = 0
    # --- end Field Mode W2-onset-srp ---
    # --- Field Mode W3-attribution ---
    onset_attribution_window_count: int = 0
    onset_attribution_single_cluster_count: int = 0
    onset_attribution_snr_gradient_settled_count: int = 0
    onset_attribution_loco_settled_count: int = 0
    onset_attribution_unlabelled_count: int = 0
    onset_attribution_loco_rerun_count: int = 0
    onset_attribution_loco_rerun_cap_hit_count: int = 0
    onset_attribution_loco_rerun_total_ms: float = 0.0
    onset_attribution_loco_rerun_max_ms: float = 0.0
    onset_attribution_promoted_tentative_count: int = 0
    # --- end Field Mode W3-attribution ---
    # --- closeout B2: window label reconciliation ---
    onset_window_reconciled_count: int = 0
    onset_window_reconciliation_timeout_count: int = 0
    onset_window_reconciliation_dropped_label_count: int = 0
    onset_window_reconciliation_late_sibling_count: int = 0
    # --- end closeout B2 ---


def _build_snippet_max_age_resolver(settings):
    """Resolve snippet lifetime from the same policy the cleanup pass uses.

    Loaded once at construction; a retention_policy.json edit takes effect for
    newly written snippets after a restart, while the cleanup pass — which
    reloads on every run — governs actual deletion either way.  Falls back to
    ``None`` (per-classifier defaults in DetectionAssembler) if the policy file
    is malformed, so a bad edit cannot stop detections from being written.
    """

    from minimappr.cleanup_service import load_cleanup_policy

    try:
        policy = load_cleanup_policy(settings)
    except (OSError, ValueError) as exc:  # pragma: no cover - defensive
        logger.warning("retention policy load failed, using classifier defaults: %s", exc)
        return None
    if policy.ignored_keys:
        logger.warning("retention policy: unknown keys are ignored: %s", ", ".join(policy.ignored_keys))

    def _resolve(context: dict) -> int | None:
        return policy.resolve_for_context(context).snippet_max_age_seconds

    return _resolve


# ---------------------------------------------------------------------------
# FusionNode — thin coordinator
# ---------------------------------------------------------------------------


class FusionNode:
    """Pipeline coordinator delegating to focused subsystem components.

    Public API (unchanged from pre-decomposition):
      - ``start()`` / ``stop()`` — lifecycle
      - ``ingest(request)`` — frame ingestion entry point
      - ``status()`` — operational status dict
      - ``housekeeping_tick(now_ns)`` — periodic maintenance
    """

    def __init__(
        self,
        settings: Settings,
        registry: NodeRegistry,
        buffer: MultiSensorBuffer,
        localizer: Localizer,
        classifier: AudioClassifier,
        tracker: TrackManager,
        storage: StorageBackend,
        live_callback,
        coordinate_frame: LocalCoordinateFrame,
        zone_matcher: ZoneMatcher,
        *,
        cluster_registry: ClusterRegistry | None = None,
        taxonomy_provider: TaxonomyProvider | None = None,
        rules_engine: RuleEngine | None = None,
        action_handlers: dict[str, RuleActionHandler] | None = None,
        environment_provider: EnvironmentProvider | None = None,
        preprocessor_factory: NodePreprocessorFactory | None = None,
        degradation_model: CapabilityDegradationModel | None = None,
        beamformer: Beamformer | None = None,
    ) -> None:
        self.settings = settings
        self.classifier_config = settings.classifier_config()
        self.localization_config = settings.localization_config()
        self.fusion_config = settings.fusion_config()
        self.registry = registry
        self.cluster_registry = cluster_registry
        self.buffer = buffer
        self.localizer = localizer
        # Lazy per-localizer-instance cache for _localizer_signature_parameters();
        # avoids inspect.signature() reflection on the per-candidate hot path.
        self._localizer_signature_cache: tuple[Any, Any, Any] | None = None
        self.classifier = classifier
        self.tracker = tracker
        self.storage = storage
        self.live_callback = live_callback
        self.coordinate_frame = coordinate_frame
        self.zone_matcher = zone_matcher
        # Use-case plan 3D: drone/aircraft labels file under 'aerial' only with the flag.
        self.taxonomy_provider = taxonomy_provider or RuntimeTaxonomyProvider.from_config_file(
            settings.taxonomy_config_path, aerial_category_enabled=settings.tracking_aerial_category_enabled
        )
        # --- Field Mode W3-birdnet-cutover --- v2.4-keyed config keeps
        # matching under V3 (in-memory migration; no-op under v2.4).
        self.rules_engine = rules_engine or ConfigRuleEngine(
            settings.rules_config_path, rule_transform=birdnet_v3_rule_transform(settings)
        )
        migrate_taxonomy_for_birdnet_v3(self.taxonomy_provider, settings)
        warn_on_two_threshold_without_companions(settings)
        # --- end Field Mode W3-birdnet-cutover ---
        self.environment_provider = environment_provider or StaticEnvironmentProvider(
            temperature_c=settings.default_temperature_c,
            humidity_fraction=settings.default_humidity,
        )
        self.preprocessor_factory = preprocessor_factory or NodePreprocessorFactory(settings)
        self.degradation_model = degradation_model or CapabilityDegradationModel(
            min_sensors_for_3d=settings.min_sensors_for_3d,
            min_sensors_for_2d=settings.min_sensors_for_2d,
        )
        self.beamformer = beamformer or self._create_beamformer()
        self.classification_preprocessor = create_classification_preprocessor(self.localization_config)
        self.localization_preprocessor = create_localization_preprocessor(self.localization_config)
        self._ingest_chain_epochs = IngestChainEpochs()
        # Plan 3E: rate-limited continuous-source clips on cadence solves (off by default).
        self._continuous_classifier_clips = PythonIngestContinuousClassifierClips.from_settings(settings)
        # --- coverage race fix --- remembers per-sensor buffer progress across coverage waits.
        self._sensor_stream_activity = SensorStreamActivityTracker()
        # --- Field Mode W2-onset-srp ---
        onset_config = settings.onset_srp_clustering_config()
        # Field Mode W3-attribution: the stage attaches attribution evidence when its flag is on.
        attribution_config = settings.onset_cluster_attribution_config()
        sibling_report_policy_config = ReportWindowSiblingClusterPolicyConfig(
            max_reported_siblings_per_analysis_window=settings.onset_sibling_report_max_per_analysis_window
        )
        self._onset_srp_stage = (
            OnsetSrpLocalizationStage(onset_config, attribution_config, sibling_report_policy_config)
            if onset_config.enabled
            else None
        )
        # --- end Field Mode W2-onset-srp ---
        self.retention_policy = RetentionPolicy(
            # --- Field Mode W3-birdnet-cutover ---
            permanent_labels=set(
                migrate_permanent_labels_for_birdnet_v3(self.fusion_config.retention_permanent_labels, settings)
            ),
            # --- end Field Mode W3-birdnet-cutover ---
            security_long_confidence=self.fusion_config.retention_long_security_confidence,
        )
        self.reporting_policy = ReportingFusionPolicy(
            storage=storage,
            reporting_window_seconds=self.fusion_config.reporting_window_seconds,
            omni_suppression_scope=self.fusion_config.omni_suppression_scope,
            omni_suppression_max_distance_m=self.fusion_config.omni_suppression_max_distance_m,
            taxonomy_provider=self.taxonomy_provider,
        )
        # --- Field Mode W3-entity --- None unless entity_reporting_enabled.
        self.entity_reporting = build_entity_reporting_coordinator(
            settings=settings,
            storage=storage,
            node_registry=registry,
            tracker=tracker,
            live_callback=live_callback,
            coordinate_frame_getter=lambda: self.coordinate_frame,
            fire_rules=self._evaluate_and_dispatch_rules,
            taxonomy_provider=self.taxonomy_provider,
            suppressed_by_zone=self._suppressed_by_loaded_zones,
        )
        self.absorbed_call_rules = (
            AbsorbedCallRuleQueue(
                self, entity_reporting=self.entity_reporting, max_queued_calls=self.fusion_config.rules_queue_size
            )
            if self.entity_reporting is not None
            else None
        )
        # --- end Field Mode W3-entity ---
        self.alert_evidence = AlertEvidenceRecorder(self)
        self.coyote_candidates = CoyoteCandidateRecorder(self)
        self._action_handlers = action_handlers or {
            "cop": WebsocketRuleActionHandler(live_callback),
            "log": LoggingRuleActionHandler(),
        }
        self._action_without_sender = NoSenderRuleActionHandler()
        self._live_ingest_state = LiveIngestState(
            retransmit_in_flight_wait_seconds=settings.ingest_retransmit_in_flight_wait_seconds,
        )
        # Per-channel noise floor + clipping, fed at ingest, read by the solve's
        # participation gate. None (gate off): the array-wide bar only.
        sensor_participation_config = sensor_participation_config_from_settings(settings)
        self._sensor_level_tracker = (
            SensorLevelTracker(sensor_participation_config)
            if sensor_participation_config.own_floor_gate_enabled
            else None
        )

        # -- extracted subsystem components ------------------------------------
        # One same-event gate for the broadband trigger and every family (plan 2C).
        same_event_gate = same_event_gate_from_settings(settings)
        impulse_family_enabled = bool(settings.localization_impulse_family_enabled)
        self._audio_outage_recorder = AudioOutageRecorder(storage, settings.audio_outage_recorder_config())
        self._ingest_processor = IngestProcessor(
            localization_config=self.localization_config,
            fusion_config=self.fusion_config,
            registry=registry,
            preprocessor_factory=self.preprocessor_factory,
            buffer=buffer,
            storage=storage,
            coordinate_frame=coordinate_frame,
            live_ingest_state=self._live_ingest_state,
            environment_updater=EnvironmentUpdater(self.environment_provider),
            persist_observations_on_ingest=bool(settings.persist_observations_on_ingest),
            node_position_kalman_q=settings.node_position_kalman_q,
            node_position_kalman_q_stationary=settings.node_position_kalman_q_stationary,
            node_position_kalman_r=settings.node_position_kalman_r,
            node_position_kalman_init_p=settings.node_position_kalman_init_p,
            node_position_gps_gate_m=settings.node_position_gps_gate_m,
            node_position_kde_bandwidth_m=settings.node_position_kde_bandwidth_m,
            node_position_kde_reservoir_capacity=settings.node_position_kde_reservoir_capacity,
            node_position_kde_warmup_fixes=settings.node_position_kde_warmup_fixes,
            node_position_kde_recompute_seconds=settings.node_position_kde_recompute_seconds,
            node_position_kde_checkpoint_seconds=settings.node_position_kde_checkpoint_seconds,
            node_position_kde_acceptance_radius_m=settings.node_position_kde_acceptance_radius_m,
            node_position_kde_rejection_streak_reset=settings.node_position_kde_rejection_streak_reset,
            node_position_kde_sample_interval_seconds=settings.node_position_kde_sample_interval_seconds,
            node_position_kde_sample_count_cap=settings.node_position_kde_sample_count_cap,
            pending_bit_report_limit=settings.ingest_pending_bit_report_limit,
            audio_outage_recorder=self._audio_outage_recorder,
            gps_2d_altitude_mode=getattr(settings, "gps_2d_altitude_mode", "site_origin"),
            # Field Mode W3-attribution: noise-floor-relative trigger (None = absolute gate only).
            # The impulse family (plan 2A) needs its short-block sub-decision even
            # with the broadband relative trigger off.
            relative_trigger=(
                NoiseFloorRelativeTrigger(settings.relative_trigger_config())
                if settings.trigger_noise_floor_relative_enabled or impulse_family_enabled
                else None
            ),
            relative_trigger_short_block_seconds=(
                settings.trigger_short_block_seconds
                if settings.trigger_short_block_excess_enabled or impulse_family_enabled
                else None
            ),
            relative_trigger_opens_broadband=bool(settings.trigger_noise_floor_relative_enabled),
            short_block_opens_broadband=bool(settings.trigger_short_block_excess_enabled),
            same_event_gate=same_event_gate,
            detector_family_dispatcher=build_python_ingest_detector_family_dispatcher(settings, same_event_gate),
            node_trigger_state_reset=NodeTriggerStateResetTracker(settings.dsp_stream_inactivity_evict_seconds),
            # Plan 4G / 4I (core/front_end_fidelity_settings.py), both default off.
            measured_timeline_residual_widens_timing=bool(
                settings.localization_clock_measured_residual_uncertainty_enabled
            ),
            timeline_residual_gate_excludes_cross_node_pairs=not settings.localization_clock_pair_weighting_enabled,
            reported_position_fix_policy=ReportedPositionFixPolicy.from_settings(settings),
            sensor_level_tracker=self._sensor_level_tracker,
            same_sound_gate=(
                SameSoundTriggerGate(solve_window_seconds=settings.localization_window_seconds)
                if settings.trigger_cross_channel_similarity_enabled
                else None
            ),
        )
        self._classification_orchestrator = ClassificationOrchestrator(
            classifier=classifier,
            storage=storage,
            taxonomy_provider=self.taxonomy_provider,
            environment_provider=self.environment_provider,
            beamformer=self.beamformer,
            classification_preprocessor=self.classification_preprocessor,
            beamformed_classification_min_sensor_count=settings.beamformed_classification_min_sensor_count,
            beamformed_classification_confidence_margin=settings.beamformed_classification_confidence_margin,
            stage_timeout_seconds=self.classifier_config.stage_timeout_seconds,
            on_beamform_error=self._record_beamform_failure,
            texture_gate_enabled=settings.classification_texture_gate_enabled,
            texture_gate_contrast_db=settings.classification_texture_gate_contrast_db,
            texture_gate_flatness_min=settings.classification_texture_gate_flatness_min,
            texture_gate_confidence_factor=settings.classification_texture_gate_confidence_factor,
            # The detection still persists — this is a flag counter, not a drop.
            # It counts what demotion would suppress while the gate runs in
            # annotate-only mode (confidence_factor = 1.0).
            on_texture_gate_demotion=lambda: self._record_silent_drop(
                stage="classification",
                reason="texture_gate_flagged",
            ),
            score_pooling_request=python_direct_score_pooling_request(settings),
        )
        # --- Field Mode W3-attribution ---
        self._onset_attributor = (
            OnsetClusterAttributor(attribution_config, self._classification_orchestrator, lambda: self._metrics)
            if attribution_config.enabled and self._onset_srp_stage is not None
            else None
        )
        # Closeout B2: reconciles labels across a window's attributed siblings.
        self._window_label_reconciler = (
            OnsetWindowLabelReconciler(
                timeout_seconds=settings.onset_window_label_reconciliation_timeout_seconds,
                emit_released_window=self._emit_released_reconciliation_window,
            )
            if self._onset_attributor is not None and settings.onset_window_label_reconciliation_enabled
            else None
        )
        # --- end Field Mode W3-attribution ---
        self._detection_assembler = DetectionAssembler(
            storage=storage,
            coordinate_frame=coordinate_frame,
            zone_matcher=zone_matcher,
            registry=registry,
            preprocessor_factory=self.preprocessor_factory,
            retention_policy=self.retention_policy,
            snippet_dir=settings.snippet_dir,
            snippet_retention_seconds=settings.snippet_retention_seconds,
            classifier_audio_retention_seconds={
                "yamnet": settings.retention_yamnet_audio_seconds,
                "birdnet": settings.retention_birdnet_audio_seconds,
                "drone_head": settings.retention_drone_audio_seconds,
            },
            snippet_max_age_resolver=_build_snippet_max_age_resolver(settings),
            event_stale_seconds=settings.event_stale_seconds,
            coyote_candidate_min_score=lambda: settings.coyote_candidate_min_score,
            non_event_animal_min_score=lambda: settings.non_event_animal_min_score,
        )

        self._candidate_counter = itertools.count(1)
        self._taxonomy_refresh_ns = 0
        self._per_node_frame_metrics: dict[str, dict[str, int]] = {}
        # Pre-render report-window gate state: localized insert/upgrade emissions
        # per (source_node_id, report_window_start_ns). Consulted by
        # _should_skip_saturated_report_window before the beamform render;
        # pruned opportunistically so it stays ~a few windows × node count.
        # In-memory only: a restart forgets open windows, worst case costing one
        # redundant render per window — the storage-level dedupe still holds.
        self._localized_window_emissions: dict[tuple[str | None, int], int] = {}

        self._localization_queue: asyncio.Queue[EventCandidate | None] = asyncio.Queue(
            maxsize=max(1, self.fusion_config.localization_queue_size)
        )
        # The classification lane is the pipeline's bottleneck and routinely runs
        # oversubscribed, so *which* queued item runs next materially changes what
        # the system detects. Ordering by significance keeps continuing evidence
        # for live tracks and strong, well-localized events ahead of isolated
        # low-confidence blips; recency still orders items of similar merit.
        self._classification_priority_weights = PriorityWeights(
            track_affinity=settings.classification_priority_track_weight,
            localization_confidence=settings.classification_priority_confidence_weight,
            capability_tier=settings.classification_priority_tier_weight,
            signal_excess=settings.classification_priority_signal_weight,
            corroboration=settings.classification_priority_corroboration_weight,
        )
        self._classification_priority_enabled = settings.classification_priority_enabled
        self._classification_priority_track_radius_m = settings.classification_priority_track_radius_m
        self._classification_priority_buckets = settings.classification_priority_buckets
        self._classification_priority_track_cache_seconds = (
            settings.classification_priority_track_cache_seconds
        )
        self._classification_queue: asyncio.Queue[LocalizedCandidate | None]
        if self._classification_priority_enabled:
            self._classification_queue = PriorityStageQueue(
                maxsize=max(1, self.fusion_config.classification_queue_size),
                key=self._classification_priority_key,
            )
        else:
            self._classification_queue = asyncio.Queue(
                maxsize=max(1, self.fusion_config.classification_queue_size)
            )
        # Cached active-track positions for the track-affinity term, refreshed on
        # a TTL so scoring never contends on the TrackManager lock per enqueue.
        self._priority_track_positions_m: list[tuple[float, float, float]] = []
        self._priority_track_positions_refreshed_s: float = 0.0
        self._rules_queue: asyncio.Queue[DetectionProduct | None] = asyncio.Queue(
            maxsize=max(1, self.fusion_config.rules_queue_size)
        )

        self._localization_workers: list[asyncio.Task] = []
        self._classification_workers: list[asyncio.Task] = []
        self._rules_workers: list[asyncio.Task] = []
        self._metrics = FusionMetrics()
        self._sensor_polarity_monitor = SensorPolarityMonitor(polarity_check_config_from_settings(self.settings))
        self._solve_sensor_exclusions = SolveSensorExclusionLedger()
        # Phase 4: windowed multi-node bearing triangulation store (server-side,
        # feature-flagged off by default). Bounded + TTL-pruned.
        self._bearing_fusion_store = BearingFusionStore(
            max_entries=256,
            ttl_seconds=self.settings.multi_node_bearing_ttl_seconds,
            # Plan 2F: corroboration window scaled by node spacing, emission alignment.
            timing_config=self.settings.bearing_fusion_timing_config(),
        )
        self._realtime_tracker = PipelineRealtimeTracker(
            ("localization", "classification", "rules")
        )
        self._detection_progress = DetectionProgressTracker(
            ("localization", "classification", "rules"), detection_progress_limits_from_settings(settings)
        )
        self._classification_chunking_policy = self._build_classification_chunking_policy()
        self._backpressure_warning_last_logged_s: dict[str, float] = {}
        self._backpressure_warning_interval_seconds = 5.0
        self._drop_warning_last_logged_s: dict[tuple[str, str], float] = {}
        self._drop_warning_interval_seconds = 10.0
        self._ordinary_drop_summary = PipelineDropSummary(settings.pipeline_drop_summary_interval_seconds)
        self._degraded_audio_warning_last_logged_s: dict[str, float] = {}
        self._degraded_audio_warning_interval_seconds = 10.0
        self._last_error: str | None = None
        self._started = False
        self._stopping = False
        # Per-node firmware transport baselines support edge-triggered degraded
        # CBIT reports and a bounded, explicit recovery report.
        self._last_firmware_runner_counters: dict[str, tuple[int, int]] = {}
        self._firmware_transport_degraded_since_ns: dict[str, int] = {}
        self._firmware_transport_recovery_ns = int(
            settings.node_degraded_after_seconds * 1_000_000_000
        )
        # Continuous omni scanner (Phase 4) — constructed lazily in start() so the
        # omni_continuous classifier (models) is only built when enabled.
        self._omni_scanner: Any = None
        self._omni_scanner_rebind_task: asyncio.Task | None = None
        self._omni_scanner_wanted = False
        self._omni_scan_new_audio_tracker = OmniScanNewAudioTracker()
        # Speech pipeline (C3 contract): the factory owns construction; disabled -> no-op object.
        self.speech_pipeline = build_speech_pipeline(self)
        # Localization-overhaul seams (no-ops until later milestones plug in);
        # built by a factory so those milestones never edit this module.
        self._localization_seam_collaborators = build_localization_seam_collaborators(self)
        self._point_network_call_classifier = PointNetworkCallClassifier(self)
        self._localized_render_handoff = LocalizedRenderHandoff(self, self._localization_seam_collaborators)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        if self._started:
            return

        self._stopping = False
        await self._ingest_processor.hydrate_position_estimator_states()
        await self._audio_outage_recorder.start()
        corrected_label_names = await correct_persisted_birdnet_species_label_categories(
            self.storage, self.taxonomy_provider
        )
        if corrected_label_names:
            logger.info(
                "re-filed %d BirdNET species labels as wildlife (name-heuristic categories persisted "
                "before the S-gate fix): %s",
                len(corrected_label_names),
                ", ".join(corrected_label_names[:20]),
            )
        await self._refresh_taxonomy(force=True)
        worker_count = max(1, self.fusion_config.worker_count)
        self._localization_workers = [
            asyncio.create_task(self._localization_worker_loop(index), name=f"fusion-localize-{index}")
            for index in range(worker_count)
        ]
        self._classification_workers = [
            asyncio.create_task(self._classification_worker_loop(index), name=f"fusion-classify-{index}")
            for index in range(worker_count)
        ]
        self._rules_workers = [
            asyncio.create_task(self._rules_worker_loop(index), name=f"fusion-rules-{index}")
            for index in range(1)
        ]
        await self._start_omni_scanner()
        if self.entity_reporting is not None:  # Field Mode W3-entity
            await self.entity_reporting.start()
            self.absorbed_call_rules.start()
        await self.speech_pipeline.start()  # speech contract (C3)
        self._started = True

    async def _start_omni_scanner(self) -> None:
        if not self.settings.omni_scan_enabled or self._omni_scanner is not None:
            return
        # Wanted even if this attempt fails, so a later origin rebind retries.
        self._omni_scanner_wanted = True
        classifier = None
        try:
            from minimappr.core.omni_scan_classifier_binding import build_omni_scan_classifier
            from minimappr.core.omni_scanner import ContinuousOmniScanner

            # Shares members with the runtime classifier and reads the site
            # origin from the live frame, so a re-anchor rebuild is current.
            classifier = build_omni_scan_classifier(
                self.settings,
                runtime_classifier=self.classifier,
                site_origin=getattr(self.coordinate_frame, "origin", None),
            )
            self._omni_scanner = ContinuousOmniScanner(
                settings=self.settings,
                classifier=classifier,
                registry=self.registry,
                buffer=self.buffer,
                sink=self.ingest_continuous_scan_result,
                high_band_reference_mic_enabled=self.settings.classifier_render_high_band_reference_mic_enabled,
                noise_floor_gate_config=self.settings.omni_scan_noise_floor_gate_config(),
                new_audio_tracker=self._omni_scan_new_audio_tracker,
            )
            await self._omni_scanner.start()
        except Exception:  # noqa: BLE001 — scanner is best-effort, must not block startup
            logger.exception("Failed to start continuous omni scanner; continuing without it.")
            self._omni_scanner = None
            if classifier is not None:
                # Only the members the scanner built itself; borrowed ones stay live.
                try:
                    classifier.close()
                except Exception:  # noqa: BLE001
                    logger.warning("Omni scanner classifier close failed after start failure", exc_info=True)

    @property
    def accepted_frame_count(self) -> int:
        return self._ingest_processor.accepted_frame_count

    def node_position_estimator_diagnostics(self, node_id: str) -> dict[str, Any]:
        return self._ingest_processor.position_estimator_diagnostics(node_id)

    async def reset_node_position_estimator(self, node_id: str) -> None:
        await self._ingest_processor.reset_position_estimator(node_id)

    async def forget_deleted_node(self, node_id: str) -> None:
        """Another process deleted the node's row (split mode; core/node_override_storage_sync.py)."""
        sensor_ids = [descriptor.sensor_id for descriptor in await self.registry.sensors_for_node(node_id)]
        await self.registry.delete_node(node_id)
        await self._ingest_processor.forget_deleted_node(node_id, sensor_ids)

    def rebind_runtime_dependencies(self, *, classifier: AudioClassifier, coordinate_frame: LocalCoordinateFrame) -> None:
        self.classifier = classifier
        self.coordinate_frame = coordinate_frame
        self._ingest_processor.replace_coordinate_frame(coordinate_frame)
        self._classification_orchestrator.replace_classifier(classifier)
        self._detection_assembler.replace_coordinate_frame(coordinate_frame)
        if self._omni_scanner_wanted and not self._stopping:
            # The scanner's BirdNET geo filter and borrowed members follow the
            # new origin/classifier; restart it rather than leave both stale.
            # Keyed on "wanted", not on a live instance, so a scanner whose last
            # (re)start failed is retried here instead of staying off for good.
            self._omni_scanner_rebind_task = asyncio.create_task(
                self._restart_omni_scanner(self._omni_scanner_rebind_task), name="omni-scanner-rebind"
            )

    async def _restart_omni_scanner(self, previous_rebind_task: asyncio.Task | None) -> None:
        if previous_rebind_task is not None and not previous_rebind_task.done():
            # Serialise rebinds: two overlapping restarts would start two scanners.
            await asyncio.gather(previous_rebind_task, return_exceptions=True)
        scanner, self._omni_scanner = self._omni_scanner, None
        if scanner is not None:
            await scanner.stop()
        if not self._stopping:
            await self._start_omni_scanner()

    def set_site_origin_anchor(self, anchor) -> None:
        """Arm/disarm GPS-based site-origin anchoring on the ingest path."""
        self._ingest_processor.set_site_origin_anchor(anchor)

    def reproject_position_estimators(self, previous_frame: LocalCoordinateFrame) -> None:
        """Carry node position estimator state across a site-origin change."""
        self._ingest_processor.reproject_position_estimators(previous_frame)

    def set_action_handler(self, destination: str, handler: RuleActionHandler) -> None:
        """Register (or replace) a rule-action handler for a destination.

        Used to wire optional subsystems (e.g. effectors) that may not exist
        yet at FusionNode construction time.
        """
        self._action_handlers[destination] = handler

    async def stop(self) -> None:
        if not self._started:
            return

        self._stopping = True
        self._started = False
        # Bound shutdown wait time so lifespan teardown cannot hang indefinitely
        # if in-flight work stalls inside an external backend.
        join_timeout_s = 5.0
        try:
            await self._stop_pipeline_stages(join_timeout_s)
        finally:
            # Also when the caller's own time limit cancels the stages above:
            # calls still held in the grace window would be lost alerts.
            if self.entity_reporting is not None:  # Field Mode W3-entity
                await self._stop_entity_reporting(join_timeout_s)
            self._ordinary_drop_summary.log_now()
            # Last: every stage above can still raise an alert.
            await self.alert_evidence.clips.drain(join_timeout_s)
            self._stopping = False

    async def _stop_entity_reporting(self, join_timeout_s: float) -> None:
        try:
            await self.absorbed_call_rules.stop(drain_timeout_seconds=join_timeout_s)
        except asyncio.TimeoutError:
            self._last_error = "Timeout waiting for absorbed calls to reach the alert rules during shutdown"
        finally:
            try:
                await asyncio.wait_for(self.entity_reporting.stop(), timeout=join_timeout_s)
            except asyncio.TimeoutError:
                self._last_error = "Timeout waiting for held calls to reach the alert rules during shutdown"

    async def _stop_pipeline_stages(self, join_timeout_s: float) -> None:
        if self._omni_scanner is not None:
            try:
                await self._omni_scanner.stop()
            finally:
                self._omni_scanner = None

        try:
            # aclose awaits the VAD scanner stop (releases buffer pins) and the cancelled workers.
            await asyncio.wait_for(self.speech_pipeline.aclose(), timeout=join_timeout_s)
        except asyncio.TimeoutError:
            self._last_error = "Timeout waiting for the speech pipeline to close during shutdown"

        try:
            await asyncio.wait_for(self._localization_queue.join(), timeout=join_timeout_s)
            await asyncio.wait_for(self._classification_queue.join(), timeout=join_timeout_s)
            await asyncio.wait_for(self.release_pending_window_reconciliation(), timeout=join_timeout_s)
            await asyncio.wait_for(self._rules_queue.join(), timeout=join_timeout_s)
            if (position_observations := self._position_observations()) is not None:
                await asyncio.wait_for(position_observations.drain(), timeout=join_timeout_s)
        except asyncio.TimeoutError:
            self._last_error = "Timeout waiting for pipeline queues to drain during shutdown"
        finally:
            if (position_observations := self._position_observations()) is not None:
                position_observations.close()

        try:
            for _ in self._localization_workers:
                await asyncio.wait_for(self._localization_queue.put(None), timeout=join_timeout_s)
            for _ in self._classification_workers:
                await asyncio.wait_for(self._classification_queue.put(None), timeout=join_timeout_s)
            for _ in self._rules_workers:
                await asyncio.wait_for(self._rules_queue.put(None), timeout=join_timeout_s)
        except asyncio.TimeoutError:
            self._last_error = "Timeout enqueueing worker shutdown sentinels"

        workers = [
            *self._localization_workers,
            *self._classification_workers,
            *self._rules_workers,
        ]
        if workers:
            try:
                await asyncio.wait_for(asyncio.gather(*workers, return_exceptions=True), timeout=join_timeout_s)
            except asyncio.TimeoutError:
                for task in workers:
                    task.cancel()
                try:
                    await asyncio.wait_for(asyncio.gather(*workers, return_exceptions=True), timeout=join_timeout_s)
                except asyncio.TimeoutError:
                    # If workers still do not acknowledge cancellation, continue shutdown.
                    self._last_error = (
                        "Timed out waiting for worker tasks during shutdown; "
                        "proceeded after cancellation"
                    )
                else:
                    self._last_error = "Timeout waiting for worker tasks during shutdown; cancelled remaining workers"

        self._localization_workers.clear()
        self._classification_workers.clear()
        self._rules_workers.clear()
        if not await self._ingest_processor.drain_background_writes(join_timeout_s):
            self._last_error = "Timeout saving pending node metadata during shutdown"
        # After the node rows, which the records reference.
        if not await self._audio_outage_recorder.stop(join_timeout_s):
            self._last_error = "Timeout saving audio loss records during shutdown"

    # ------------------------------------------------------------------
    # Ingest — delegates to IngestProcessor
    # ------------------------------------------------------------------

    async def ingest(
        self, request: IngestFrameRequest, *, clock_trust_receipt_ns: int | None = None
    ) -> IngestFrameResponse:
        """``clock_trust_receipt_ns``: a replayed frame's recorded receipt time
        (``IngestProcessor.process_frame``); None = received now."""
        return await self._ingest_request(
            request, decoded_audio=None, clock_trust_receipt_ns=clock_trust_receipt_ns
        )

    async def ingest_decoded(
        self, request: IngestFrameRequest, decoded_audio: np.ndarray, *, decoded_full_scale: float = 1.0
    ) -> IngestFrameResponse:
        """``decoded_full_scale``: what a full-scale sample decodes to (binary
        ``AudioSampleFormat.decoded_full_scale``; 1 for legacy pcm16)."""
        return await self._ingest_request(
            request, decoded_audio=decoded_audio, decoded_full_scale=decoded_full_scale
        )

    async def refresh_live_node(
        self,
        node: NodeSpec,
        *,
        last_seen_ns: int | None = None,
    ) -> NodeSpec:
        """Refresh runtime liveness and persist only a changed registration.

        Same registration rewrite as the frame path (operator position policy,
        0x0080 section, placement authority), so a heartbeat cannot re-place a
        node the frame path left unplaced.
        """
        normalized_node, position_geo, reported_position_fix = (
            await self._ingest_processor.prepare_node_registration(node)
        )
        effective_last_seen_ns = time.time_ns() if last_seen_ns is None else last_seen_ns
        # JSON heartbeats normally lack the 0x0080 section; keep the frame path's baked heading then.
        await self.registry.upsert(
            normalized_node,
            effective_last_seen_ns,
            baked_heading_deg=(
                BAKED_HEADING_NOT_REPORTED
                if reported_position_fix is None
                else reported_position_fix.baked_heading_deg
            ),
        )
        await self._persist_node_registration_if_changed(
            normalized_node,
            last_seen_ns=effective_last_seen_ns,
            position_geo=position_geo,
        )
        return normalized_node

    async def record_live_audio_summary(self, *, node_id: str, summary: dict[str, Any]) -> None:
        await self._live_ingest_state.record_audio_summary(node_id=node_id, summary=summary)

    async def live_audio_summary(self, node_id: str) -> dict[str, Any] | None:
        return await self._live_ingest_state.audio_summary(node_id)

    async def ingest_environment_sample(self, *, node_id: str, sample: EnvironmentSampleIn) -> bool:
        """Update live environment state and persist its bounded history."""
        if not sample.has_any_measurement():
            return False
        timestamp_ns = sample.timestamp_ns or time.time_ns()
        metadata = {"source": sample.source, **sample.metadata} if sample.source else dict(sample.metadata)
        ingest_fn = getattr(self.environment_provider, "ingest_sample", None)
        if callable(ingest_fn):
            ingest_fn(
                node_id=node_id,
                timestamp_ns=timestamp_ns,
                temperature_c=sample.temperature_c,
                humidity_fraction=sample.humidity_fraction,
                pressure_pa=sample.pressure_pa,
                wind_speed_mps=sample.wind_speed_mps,
                wind_dir_deg=sample.wind_dir_deg,
                solar_lux=sample.solar_lux,
                location_m=None,
                metadata=metadata,
            )
        if not await self._live_ingest_state.should_persist_environment_sample(
            node_id=node_id,
            timestamp_ns=timestamp_ns,
        ):
            return False
        await self.storage.insert_environment(
            node_id=node_id,
            timestamp_ns=timestamp_ns,
            temperature_c=sample.temperature_c,
            pressure_pa=sample.pressure_pa,
            humidity_fraction=sample.humidity_fraction,
            wind_speed_mps=sample.wind_speed_mps,
            wind_dir_deg=sample.wind_dir_deg,
            solar_lux=sample.solar_lux,
            metadata=metadata,
        )
        return True

    async def _persist_node_registration_if_changed(
        self,
        node: NodeSpec,
        *,
        last_seen_ns: int,
        position_geo: GeoPoint | None,
    ) -> None:
        if not await self._live_ingest_state.should_persist_node_row(node, now_ns=last_seen_ns):
            return
        await self.storage.upsert_node(
            spec=node,
            last_seen_ns=last_seen_ns,
            position_geo=position_geo,
        )

    async def ingest_localized_render(self, payload: LocalizedClassifierRenderRequest) -> None:
        """Ingest one Rust classifier render; see ``LocalizedRenderHandoff``."""
        await self._localized_render_handoff.ingest(payload)

    async def observe_event_localization(self, payload: LocalizedClassifierRenderRequest) -> None:
        """P5: an event-only Rust solve; position only (see ``LocalizedRenderHandoff``)."""
        await self._localized_render_handoff.observe_event_solve(payload)

    async def ingest_continuous_scan_result(self, scan) -> None:
        """Sink for :class:`ContinuousOmniScanner`.

        Adopts the pre-computed ``omni_continuous`` classification authoritatively
        and routes it through the standard omni reporting-branch assembly so the
        site-wide omni dedupe (reporting_fusion) suppresses duplicates of a
        concurrently trigger-driven detection automatically.
        """
        if self._stopping:
            return
        # The scanner only hands over placed nodes (it counts unplaced ones).
        node = scan.node

        sensor_descriptors = await self.registry.sensors_for_node(node.id)
        if not sensor_descriptors:
            self._metrics.omni_scan_dropped_no_sensors_count += 1
            return
        selected_positions = {
            descriptor.sensor_id: descriptor.position_m for descriptor in sensor_descriptors
        }
        selected_sensor_ids = [descriptor.sensor_id for descriptor in sensor_descriptors]
        reference_sensor = (
            scan.sensor_id if scan.sensor_id in selected_positions else selected_sensor_ids[0]
        )
        audio = np.asarray(scan.audio, dtype=np.float32)
        node_position_m = tuple(float(value) for value in node.position_m)

        candidate = EventCandidate(
            id=f"omni-scan-{node.id}-{scan.end_time_ns}",
            source_node_id=node.id,
            event_time_ns=scan.end_time_ns,
            sample_rate_hz=scan.sample_rate_hz,
            # source_type identifies the physical upstream producer.  A
            # continuous scan is still raw sensor audio; its scan provenance
            # is retained below in classification features instead of
            # inventing a value outside the persisted DetectionEvent contract.
            source_type="raw_sensor",
            time_quality=self.registry.latest_clock_quality.get(node.id) or TimeQuality.FREE_RUNNING,
            source_observation_ids=[],
        )
        localization_branch = LocalizationBranch(
            localization_position_m=node_position_m,
            localization_confidence=self.fusion_config.fallback_localization_confidence,
            localization_gdop=float("inf"),
            localization_position_covariance_m2=None,
            localization_range_observability=None,
            localization_residual_rms_seconds=None,
            localization_range_projection_mode=None,
            reference_sensor=reference_sensor,
            reference_signal=audio,
            classification_reference_signal=audio,
            tdoa_s={},
            localization_method="omni_continuous_scan",
            capability_tier="classification_only",
        )
        product = LocalizedCandidate(
            candidate=candidate,
            localization_branch=localization_branch,
            selected_sensor_ids=selected_sensor_ids,
            selected_windows={},
            selected_positions=selected_positions,
            classification_selected_windows={},
            omni_reference_sensor=reference_sensor,
            omni_reference_signal=audio,
            omni_position_m=node_position_m,
            omni_classification_reference_signal=audio,
            localization_audio_quality={},
            classification_audio_quality={},
            classification_audio_quality_source="omni_continuous_scan",
            environment={},
            extra_classification_features={"omni_scan_rms": float(scan.rms)},
        )
        classified = await self._classification_orchestrator.adopt_authoritative_classification(
            classification=scan.classification,
            event_time_ns=scan.end_time_ns,
            classification_signal=audio,
            sample_rate_hz=scan.sample_rate_hz,
            classification_path="omni_continuous",
        )
        classified.classification.features["omni_continuous_scan"] = True
        # Classification stays on the zero-filled scan audio; the snippet gets the concealed copy.
        classified.listening_signal = scan.listening_audio
        await self._maybe_trigger_speech_capture(
            node_id=node.id,
            sensor_id=reference_sensor,
            event_time_ns=scan.end_time_ns,
            scores=classified.classification.scores,
        )
        detection_product = await self._assemble_reporting_branch(
            product=product,
            classified=classified,
            reporting_modality="omni",
            localization_position_m=node_position_m,
            localization_confidence=self.fusion_config.fallback_localization_confidence,
            localization_gdop=float("inf"),
            localization_position_covariance_m2=None,
            localization_range_observability=None,
            localization_residual_rms_seconds=None,
            localization_range_projection_mode=None,
            reference_sensor=reference_sensor,
            reference_signal=audio,
            tdoa_s={},
            capability_tier="classification_only",
            localization_method="omni_continuous_scan",
        )
        if detection_product is None:
            return
        detection_product.delay_source = DetectionDelaySource.OMNI_SCAN
        await self._process_rules_and_delivery(detection_product)

    async def _ingest_request(
        self,
        request: IngestFrameRequest,
        *,
        decoded_audio: np.ndarray | None,
        decoded_full_scale: float = 1.0,
        clock_trust_receipt_ns: int | None = None,
    ) -> IngestFrameResponse:
        if self._stopping:
            raise ValueError("Fusion node is stopping")
        self._metrics.ingest_requests += 1
        try:
            result = await self._ingest_processor.process_frame(
                request,
                storage_batch_ctx=self._storage_batch,
                decoded_audio=decoded_audio,
                decoded_full_scale=decoded_full_scale,
                clock_trust_receipt_ns=clock_trust_receipt_ns,
            )
        except ValueError:
            self._metrics.frames_rejected += 1
            raise

        self._record_ingest_result_metrics(request, result)
        await self._queue_trigger_candidate(request, result)

        return result.response

    # ------------------------------------------------------------------
    # Status & housekeeping
    # ------------------------------------------------------------------

    def absorbed_call_queue_depth_and_max(self) -> tuple[int, int]:
        absorbed = self.absorbed_call_rules
        return (absorbed.queued_call_count, absorbed.max_queued_calls) if absorbed is not None else (0, 0)

    async def status(self) -> dict[str, Any]:
        absorbed_call_rules_depth, absorbed_call_rules_max = self.absorbed_call_queue_depth_and_max()
        nodes = await self.registry.list_nodes()
        realtime = self._realtime_tracker.snapshot(now_ns=time.time_ns())
        buffer_state = await self.buffer.snapshot_state()
        self._sync_solve_sensor_exclusion_metrics()
        health = self._compute_health_snapshot()
        # Phase 3: cross-node track fusion telemetry (counter + live gauge).
        if hasattr(self.tracker, "multi_node_association_count"):
            self._metrics.track_multi_node_association_count = (
                self.tracker.multi_node_association_count()
            )
        if hasattr(self.tracker, "multi_node_active_count"):
            self._metrics.tracks_multi_node_active = self.tracker.multi_node_active_count()
        # Dormant reacquisition: how often a dropped identity was revived rather
        # than fragmenting into a fresh track id.
        if hasattr(self.tracker, "dormant_reacquired_count"):
            self._metrics.track_dormant_reacquired_count = (
                self.tracker.dormant_reacquired_count()
            )
        return {
            "started": self._started,
            "queue": {
                "localization_depth": self._localization_queue.qsize(),
                "classification_depth": self._classification_queue.qsize(),
                "rules_depth": self._rules_queue.qsize(),
                "localization_max": self._localization_queue.maxsize,
                "classification_max": self._classification_queue.maxsize,
                "rules_max": self._rules_queue.maxsize,
                "absorbed_call_rules_depth": absorbed_call_rules_depth,
                "absorbed_call_rules_max": absorbed_call_rules_max,
            },
            "alert_evidence": self.alert_evidence.snapshot(),
            "coyote_candidates": self.coyote_candidates.snapshot(),
            "workers": {
                "configured": max(1, self.fusion_config.worker_count),
                "localization_running": sum(1 for task in self._localization_workers if not task.done()),
                "classification_running": sum(1 for task in self._classification_workers if not task.done()),
                "rules_running": sum(1 for task in self._rules_workers if not task.done()),
            },
            "last_trigger_ns": self._ingest_processor.last_trigger_ns,
            "trigger_funnel": self._ingest_processor.trigger_funnel_snapshot(),
            "ingest_metadata_writer": self._ingest_processor.metadata_writer_snapshot(),
            "audio_outage_recorder": self._audio_outage_recorder.snapshot(),
            "last_error": self._last_error,
            "registered_nodes": len(nodes),
            "metrics": asdict(self._metrics),
            "realtime": realtime,
            "offline_replay_mode": self.fusion_config.offline_replay_mode,
            "drop_on_backpressure": self.fusion_config.drop_on_backpressure,
            "backpressure_drop_policy": self.fusion_config.backpressure_drop_policy,
            "buffer_state": buffer_state,
            "health": health,
            "omni_scanner": self._omni_scanner.stats() if self._omni_scanner is not None else {"enabled": bool(self.settings.omni_scan_enabled), "running": False},
        }

    def _sync_solve_sensor_exclusion_metrics(self) -> None:
        ledger, metrics = self._solve_sensor_exclusions, self._metrics
        metrics.localization_excluded_sensor_counts_by_sensor = ledger.counts_by_sensor()
        metrics.localization_excluded_sensor_counts_by_reason = counts_by_reason(ledger.counts_by_sensor())
        recent_by_sensor = ledger.recent_counts_by_sensor()
        metrics.localization_excluded_sensor_recent_counts_by_sensor = recent_by_sensor
        metrics.localization_excluded_sensor_recent_counts_by_reason = counts_by_reason(recent_by_sensor)
        metrics.localization_excluded_sensor_recent_window_seconds = ledger.recent_window_seconds

    def set_event_loop_stall_monitor(self, monitor: EventLoopStallMonitor) -> None:
        """Lets outage records say whether this server was stalled at the time."""
        self._audio_outage_recorder.set_event_loop_stall_monitor(monitor)

    def queue_bit_report(self, report: dict[str, Any]) -> None:
        """Save a BIT report raised on the audio path without waiting for storage."""
        self._ingest_processor.queue_bit_report(report)

    def observe_firmware_runner_stats(
        self,
        node_id: str,
        timing_diagnostics: dict,
    ) -> dict | None:
        """Return edge-triggered degraded and recovered firmware transport states."""
        overflows = int(timing_diagnostics.get("runner_queue_overflows") or 0)
        dropped = int(timing_diagnostics.get("runner_frames_dropped") or 0)
        now_ns = time.monotonic_ns()
        last = self._last_firmware_runner_counters.get(node_id)
        self._last_firmware_runner_counters[node_id] = (overflows, dropped)
        if last is None:
            return None
        overflow_delta = max(0, overflows - last[0])
        dropped_delta = max(0, dropped - last[1])
        if overflow_delta > 0 or dropped_delta > 0:
            self._firmware_transport_degraded_since_ns[node_id] = now_ns
            return {
                "state": "degraded",
                "new_queue_overflows": overflow_delta,
                "new_frames_dropped": dropped_delta,
                "total_queue_overflows": overflows,
                "total_frames_dropped": dropped,
            }
        degraded_since_ns = self._firmware_transport_degraded_since_ns.get(node_id)
        if degraded_since_ns is not None and now_ns - degraded_since_ns >= self._firmware_transport_recovery_ns:
            del self._firmware_transport_degraded_since_ns[node_id]
            return {
                "state": "recovered",
                "total_queue_overflows": overflows,
                "total_frames_dropped": dropped,
            }
        return None

    def _compute_health_snapshot(self) -> dict[str, Any]:
        """Whether detection runs, is quiet or has stopped (core/detection_progress.py)."""
        workers_by_stage = {
            "localization": self._localization_workers,
            "classification": self._classification_workers,
            "rules": self._rules_workers,
        }
        health = self._detection_progress.health(
            now_ns=time.monotonic_ns(),
            running_worker_count_by_stage={
                stage_name: sum(1 for worker in workers if not worker.done())
                for stage_name, workers in workers_by_stage.items()
            }
            if self._started
            else {},
        )
        has_examined_a_sound = health["seconds_since_last_examined_sound"] is not None
        last_trigger_ns = self._metrics.last_trigger_enqueue_ns
        return {
            **health,
            "seconds_since_last_trigger": (time.time_ns() - last_trigger_ns) / 1e9 if last_trigger_ns else None,
            # The Rust sidecar examines sounds itself, so "none yet" is not known here.
            "has_examined_a_sound": has_examined_a_sound or (None if self.settings.ingest_backend == "rust" else False),
        }

    def node_frame_metrics(self) -> dict[str, dict[str, int]]:
        """Return a snapshot of per-node frame ingest counts."""
        return dict(self._per_node_frame_metrics)

    def apply_node_audio_override(self, node_id: str, override: dict | None) -> None:
        """Apply or clear a runtime per-node DSP override on the preprocessor factory."""
        self._ingest_processor._preprocessor_factory.set_node_override(node_id, override)

    async def housekeeping_tick(self, now_ns: int) -> None:
        self._ordinary_drop_summary.log_if_due()
        await self.zone_matcher.refresh_if_due(now_ns=now_ns)
        await self._refresh_taxonomy(now_ns=now_ns)
        tracks = await self.tracker.snapshot(now_ns=now_ns)
        for track in tracks:
            track.position_geo = self.coordinate_frame.local_to_geo(track.position_m)
            await self.storage.upsert_track(track)

    # ------------------------------------------------------------------
    # Worker loops — unchanged pipeline stage routing
    # ------------------------------------------------------------------

    async def _localization_worker_loop(self, worker_id: int) -> None:
        del worker_id
        timeout_s = self.classifier_config.stage_timeout_seconds
        while True:
            candidate = await self._localization_queue.get()
            if candidate is None:
                self._localization_queue.task_done()
                return
            if candidate.enqueued_ns:
                queue_wait_ms = max(0.0, (time.time_ns() - candidate.enqueued_ns) / 1_000_000.0)
                self._metrics.ingest_queue_wait_total_ms += queue_wait_ms
                self._metrics.ingest_queue_wait_max_ms = max(
                    self._metrics.ingest_queue_wait_max_ms,
                    queue_wait_ms,
                )
                self._metrics.ingest_queue_wait_count += 1
            self._mark_stage_item_started(stage_name="localization", item_id=candidate.id)
            self._metrics.localization_stage_in += 1
            try:
                localization_started_ns = time.perf_counter_ns()
                product = await asyncio.wait_for(
                    self._localize_candidate(candidate),
                    timeout=timeout_s,
                )
                elapsed_ms = (time.perf_counter_ns() - localization_started_ns) / 1_000_000.0
                self._metrics.localization_stage_total_time_ms += elapsed_ms
                self._metrics.localization_stage_max_time_ms = max(
                    self._metrics.localization_stage_max_time_ms,
                    elapsed_ms,
                )
                self._metrics.ingest_processing_total_ms += elapsed_ms
                self._metrics.ingest_processing_max_ms = max(
                    self._metrics.ingest_processing_max_ms,
                    elapsed_ms,
                )
                self._metrics.ingest_processing_count += 1
                products = product if isinstance(product, list) else [product]
                for product in products:
                    if product is None:
                        continue
                    await self._localization_seam_collaborators.position_observation_sink.observe_localized_solve(
                        localized_product=product,
                        reporting_modality="localized" if product.localization_branch is not None else "omni",
                        solve_origin=SOLVE_ORIGIN_PYTHON_INGEST,
                    )
                    if candidate_is_continuous_source_cadence(product.candidate):
                        # Plan 2D: a cadence fix updates tracks only; plan 3E: a
                        # rate-limited one also classifies a short trailing clip.
                        clip_span = self._continuous_classifier_clips.admit(product)
                        if clip_span is None:
                            await self._release_held_position_without_classification(product)
                            continue
                        try:
                            product = await self._continuous_classifier_clips.clip_product(
                                product,
                                clip_span,
                                buffer=self.buffer,
                                await_window_coverage=self._await_window_coverage,
                                coverage_wait_seconds=self.localization_config.localization_buffer_wait_max_seconds,
                            )
                        except Exception:
                            await self._release_held_position_without_classification(product)
                            raise
                    enqueued = False
                    try:
                        # P7: remembered before classification so an earlier point-network clip can see it.
                        await register_python_ingest_call(self, product)
                        if self._classification_priority_enabled:
                            product.classification_significance = (
                                0.0
                                if product.classification_low_priority_survey
                                else await self._score_classification_significance(product)
                            )
                        enqueued = await self._enqueue_stage(self._classification_queue, product)
                    finally:
                        if enqueued:
                            self._metrics.localization_stage_out += 1
                        else:
                            # Never reaches classification (dropped, or registration failed).
                            await self._release_held_position_without_classification(product)
            except asyncio.TimeoutError:
                self._metrics.stage_timeout_count += 1
                self._detection_progress.note_failure(stage_name="localization", item_id=candidate.id)
                self._last_error = f"Localization stage timed out after {timeout_s:.3f}s"
                logger.warning(
                    "Localization stage timed out",
                    extra={
                        "candidate_id": candidate.id,
                        "source_node_id": candidate.source_node_id,
                        "timeout_seconds": timeout_s,
                    },
                )
            except Exception as exc:  # pragma: no cover - resilience path
                self._detection_progress.note_failure(stage_name="localization", item_id=candidate.id)
                self._metrics.localization_failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._record_worker_exception(stage="localization", exc=exc, candidate_id=candidate.id)
            finally:
                self._mark_stage_item_finished(stage_name="localization", item_id=candidate.id)
                self._localization_queue.task_done()

    async def _classification_worker_loop(self, worker_id: int) -> None:
        del worker_id
        timeout_s = self.classifier_config.stage_timeout_seconds
        while True:
            product = await self._classification_queue.get()
            if product is None:
                self._classification_queue.task_done()
                return
            self._mark_stage_item_started(
                stage_name="classification",
                item_id=product.candidate.id,
            )
            self._metrics.classification_stage_in += 1
            try:
                if self._should_suppress_chunked_classification(product):
                    self._metrics.birdnet_chunk_dispatches_suppressed += 1
                    self._withdraw_from_window_reconciliation(product)
                    self._record_silent_drop(
                        stage="classification",
                        reason="chunk_suppressed",
                        candidate_id=product.candidate.id,
                        event_time_ns=product.candidate.event_time_ns,
                        source_node_id=product.candidate.source_node_id,
                    )
                    continue
                if self._should_skip_saturated_report_window(product):
                    self._metrics.classification_pregate_skipped_count += 1
                    self._withdraw_from_window_reconciliation(product)
                    self._record_silent_drop(
                        stage="classification",
                        reason="report_window_saturated",
                        candidate_id=product.candidate.id,
                        event_time_ns=product.candidate.event_time_ns,
                        source_node_id=product.candidate.source_node_id,
                    )
                    continue
                if product.deferred_classification is not None:
                    await self._run_deferred_classification(product, timeout_s)
                    continue
                classification_started_ns = time.perf_counter_ns()
                detection_products = await asyncio.wait_for(
                    self._classify_and_assemble(product),
                    timeout=timeout_s,
                )
                classification_elapsed_ms = (
                    time.perf_counter_ns() - classification_started_ns
                ) / 1_000_000.0
                self._metrics.classification_stage_total_time_ms += classification_elapsed_ms
                self._metrics.classification_stage_max_time_ms = max(
                    self._metrics.classification_stage_max_time_ms,
                    classification_elapsed_ms,
                )
                if product.held_for_window_label_reconciliation:
                    # Parked for its window (closeout B2): a sibling or the timeout emits it.
                    continue
                classification_failed = self._detection_products_had_backend_failure(detection_products)
                self._record_chunk_dispatch_outcome(
                    product=product,
                    detection_products=detection_products,
                    classification_failed=classification_failed,
                )
                if classification_failed:
                    self._metrics.classification_failures += 1
                    self._record_silent_drop(
                        stage="classification",
                        reason="backend_failure",
                        candidate_id=product.candidate.id,
                        event_time_ns=product.candidate.event_time_ns,
                        source_node_id=product.candidate.source_node_id,
                    )
                elif not detection_products:
                    await resolve_classification_without_detections(self, product)
                else:
                    for detection_product in detection_products:
                        if await self._enqueue_stage(self._rules_queue, detection_product):
                            self._metrics.classification_stage_out += 1
            except asyncio.TimeoutError:
                self._withdraw_from_window_reconciliation(product)
                self._record_chunk_dispatch_outcome(
                    product=product,
                    detection_products=[],
                    classification_failed=True,
                )
                self._metrics.stage_timeout_count += 1
                self._detection_progress.note_failure(stage_name="classification", item_id=product.candidate.id)
                self._last_error = f"Classification stage timed out after {timeout_s:.3f}s"
                logger.warning(
                    "Classification stage timed out",
                    extra={
                        "candidate_id": product.candidate.id,
                        "source_node_id": product.candidate.source_node_id,
                        "timeout_seconds": timeout_s,
                    },
                )
            except Exception as exc:
                self._withdraw_from_window_reconciliation(product)
                self._record_chunk_dispatch_outcome(
                    product=product,
                    detection_products=[],
                    classification_failed=True,
                )
                self._detection_progress.note_failure(stage_name="classification", item_id=product.candidate.id)
                self._metrics.classification_failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._record_worker_exception(stage="classification", exc=exc, candidate_id=product.candidate.id)
            finally:
                if not product.held_for_window_label_reconciliation:
                    # A held fix its classification never resolved (suppressed, failed, timed out).
                    await self._release_held_position_without_classification(product)
                self._mark_stage_item_finished(
                    stage_name="classification",
                    item_id=product.candidate.id,
                )
                self._classification_queue.task_done()

    async def _run_deferred_classification(self, product: LocalizedCandidate, timeout_s: float) -> None:
        """A product whose classification a collaborator queued (a point-network
        render's P7 clip, ``localized_render_reporting``): it classifies and
        assembles; this worker times it, records the chunk outcome and delivers.
        Unlike a Python-ingest product, an empty result is not "found nothing":
        the render merged into an earlier reporter's (which labelled its track)
        or was not assembled, exactly as an inline render."""
        classification_started_ns = time.perf_counter_ns()
        detection_products = await asyncio.wait_for(product.deferred_classification(), timeout=timeout_s)
        classification_elapsed_ms = (time.perf_counter_ns() - classification_started_ns) / 1_000_000.0
        self._metrics.classification_stage_total_time_ms += classification_elapsed_ms
        self._metrics.classification_stage_max_time_ms = max(
            self._metrics.classification_stage_max_time_ms, classification_elapsed_ms
        )
        classification_failed = self._detection_products_had_backend_failure(detection_products)
        self._record_chunk_dispatch_outcome(
            product=product, detection_products=detection_products, classification_failed=classification_failed
        )
        if classification_failed:
            self._metrics.classification_failures += 1
            self._detection_progress.note_failure(stage_name="classification", item_id=product.candidate.id)
        for detection_product in detection_products:
            if await self._enqueue_stage(self._rules_queue, detection_product):
                self._metrics.classification_stage_out += 1

    def _mark_stage_item_started(self, *, stage_name: str, item_id: str) -> None:
        self._realtime_tracker.mark_started(stage_name=stage_name, item_id=item_id)
        self._detection_progress.item_started(stage_name=stage_name, item_id=item_id, now_ns=time.monotonic_ns())

    def _mark_stage_item_finished(self, *, stage_name: str, item_id: str) -> None:
        self._realtime_tracker.mark_finished(stage_name=stage_name, item_id=item_id)
        self._detection_progress.item_finished(stage_name=stage_name, item_id=item_id, now_ns=time.monotonic_ns())

    async def _rules_worker_loop(self, worker_id: int) -> None:
        del worker_id
        while True:
            product = await self._rules_queue.get()
            if product is None:
                self._rules_queue.task_done()
                return
            self._mark_stage_item_started(
                stage_name="rules",
                item_id=product.pipeline_item_id,
            )
            self._metrics.rules_stage_in += 1
            try:
                await self._process_rules_and_delivery(product)
                self._metrics.rules_stage_out += 1
            except Exception as exc:  # pragma: no cover - resilience path
                self._detection_progress.note_failure(stage_name="rules", item_id=product.pipeline_item_id)
                self._metrics.rules_failures += 1
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._record_worker_exception(stage="rules", exc=exc)
            finally:
                self._mark_stage_item_finished(
                    stage_name="rules",
                    item_id=product.pipeline_item_id,
                )
                self._rules_queue.task_done()

    # ------------------------------------------------------------------
    # Localization stage — sensor selection, environment, localizer call
    # ------------------------------------------------------------------

    async def _await_window_coverage(
        self,
        *,
        sensor_ids: list[str],
        center_time_ns: int,
        window_seconds: float,
        timeout_s: float,
        total_cap_seconds: float | None = None,
        poll_interval_s: float = 0.005,
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Yield until the sensor buffers cover [center ± window/2].

        ready = at least min(len(sensor_ids), min_sensors_for_2d) sensors covered
        within `timeout_s`. With the coverage race fix on, the wait then also
        holds for every other still-streaming node (stall budget + total cap),
        so a fast tetra no longer wins the race and excludes later nodes.
        ``total_cap_seconds`` is the candidate's geometry-derived cap
        (core/python_ingest_event_span.py); None = the node-local cap (the
        explicit override, else the delivery margin).
        """
        cfg = self.localization_config
        half_window_ns = int(window_seconds / 2 * 1_000_000_000)
        min_needed = max(1, min(len(sensor_ids), int(cfg.min_sensors_for_2d)))
        wait_for_all = bool(cfg.localization_coverage_wait_all_streaming_nodes_enabled)
        if total_cap_seconds is None:
            explicit_cap_seconds = float(cfg.localization_coverage_total_cap_seconds)
            total_cap_seconds = (
                explicit_cap_seconds
                if explicit_cap_seconds > 0.0
                else float(self.settings.localization_coverage_delivery_margin_seconds)
            )
        result = await await_sensor_span_coverage(
            buffer=self.buffer,
            sensor_ids=sensor_ids,
            span_start_ns=center_time_ns - half_window_ns,
            span_end_ns=center_time_ns + half_window_ns,
            # Stall budget 0 = return as soon as min_needed are covered (pre-fix behaviour).
            stall_budget_seconds=cfg.localization_coverage_stall_budget_seconds if wait_for_all else 0.0,
            total_cap_seconds=max(timeout_s, total_cap_seconds if wait_for_all else 0.0),
            poll_interval_seconds=poll_interval_s,
            activity_tracker=self._sensor_stream_activity,
            required_covered_count=min_needed,
            required_coverage_deadline_seconds=timeout_s,
        )
        reasons = self._metrics.localization_coverage_wait_stop_reasons
        reasons[result.stop_reason] = reasons.get(result.stop_reason, 0) + 1
        self._metrics.localization_coverage_wait_max_ms = max(
            self._metrics.localization_coverage_wait_max_ms, result.waited_seconds * 1000.0
        )
        return len(result.covered_sensor_ids) >= min_needed, result.snapshot

    def _localizer_signature_parameters(self):
        """Cached ``inspect.signature`` parameters for the bound localizer.

        Returns ``(localize_parameters, localize_2d_parameters)`` where the second
        element is ``None`` when the localizer has no ``localize_2d``. Reflection
        runs once per localizer instance instead of per candidate; the cache is
        keyed on object identity so a swapped localizer can never serve a stale
        signature.
        """
        localizer = self.localizer
        cached = self._localizer_signature_cache
        if cached is not None and cached[0] is localizer:
            return cached[1], cached[2]
        localize_parameters = inspect.signature(localizer.localize).parameters
        localize_2d_parameters = (
            inspect.signature(localizer.localize_2d).parameters
            if hasattr(localizer, "localize_2d")
            else None
        )
        self._localizer_signature_cache = (localizer, localize_parameters, localize_2d_parameters)
        return localize_parameters, localize_2d_parameters

    def _condition_localization_windows(
        self,
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        *,
        ingest_highpassed_node_ids: frozenset[str] | set[str] = frozenset(),
    ) -> dict[str, np.ndarray]:
        if self.localization_preprocessor is None:
            return sensor_windows
        # Each sensor window is isolated audio: the stateless path keeps any
        # sensor from inheriting another's (or an older window's) filter memory.
        return {
            sensor_id: (
                window
                if node_id_from_sensor_id(sensor_id) in ingest_highpassed_node_ids
                else self.localization_preprocessor.process_window(window, sample_rate_hz)
            )
            for sensor_id, window in sensor_windows.items()
        }

    async def _ingest_highpassed_localization_node_ids(
        self, sensor_ids: list[str], window_start_ns: int
    ) -> set[str]:
        if (
            self.localization_preprocessor is None
            or not self.localization_config.localization_skip_window_highpass_when_ingest_highpassed
        ):
            return set()
        window_highpass_order = sole_window_highpass_order(self.localization_preprocessor)
        if window_highpass_order is None:
            return set()
        sensor_ids_by_node: dict[str, list[str]] = {}
        for sensor_id in sensor_ids:
            sensor_ids_by_node.setdefault(node_id_from_sensor_id(sensor_id), []).append(sensor_id)
        return await ingest_highpassed_node_ids(
            self.preprocessor_factory,
            self._ingest_chain_epochs,
            self.buffer,
            sensor_ids_by_node,
            window_start_ns=window_start_ns,
            band_min_hz=self.localization_config.localization_band_min_hz,
            window_highpass_order=window_highpass_order,
        )

    async def _localize_candidate(
        self, candidate: EventCandidate
    ) -> LocalizedCandidate | list[LocalizedCandidate] | None:
        # --- Field Mode W2-onset-srp --- one product per accepted onset cluster.
        if self._onset_srp_stage is not None:
            return await self._onset_srp_stage.localize_candidate(self, candidate)
        # --- end Field Mode W2-onset-srp ---
        # Plan 4I: unplaced (no-fix) nodes' placeholder positions never join a solve.
        # Positions, their 1σ and temperature overrides come from ONE registry read.
        solve_geometry = await self.registry.solve_geometry_snapshot(candidate.source_node_id)
        sensor_positions = solve_geometry.sensor_positions
        clock_policy = ClockUncertaintyPolicy.from_settings(self.settings)
        sensor_timing_uncertainty_seconds = await self.registry.sensor_timing_uncertainty_seconds(clock_policy)

        if (
            self.localization_config.cluster_aware_localization
            and self.cluster_registry is not None
        ):
            cluster = await self.cluster_registry.cluster_for_node(candidate.source_node_id)
            if cluster is not None:
                cluster_positions = await self.cluster_registry.cluster_sensor_positions(
                    cluster.id, self.registry
                )
                # Cluster membership does not know about no-fix placeholders; intersect with the
                # already-filtered set so an unplaced member never joins the solve.
                cluster_positions = {
                    sensor_id: position
                    for sensor_id, position in cluster_positions.items()
                    if sensor_id in sensor_positions
                }
                if cluster_positions:
                    sensor_positions = cluster_positions
                    sensor_timing_uncertainty_seconds = (
                        await self.cluster_registry.cluster_sensor_timing_uncertainty_seconds(
                            cluster.id, self.registry, clock_policy
                        )
                    )

        sensor_ids = sorted(sensor_positions.keys())
        if not sensor_ids:
            self._record_silent_drop(
                stage="localization",
                reason="no_sensors",
                candidate_id=candidate.id,
                event_time_ns=candidate.event_time_ns,
                source_node_id=candidate.source_node_id,
            )
            return None

        node_local_window_seconds = family_node_local_window_seconds(
            candidate, self.localization_config.localization_window_seconds
        )
        # Cross-node: the span and wait follow the largest baseline / c, so a
        # km-spread cluster's far node is read (core/localization_event_timing.py).
        event_timing = python_ingest_event_timing(
            settings=self.settings,
            solve_geometry=solve_geometry,
            environment_provider=self.environment_provider,
            sensor_positions=sensor_positions,
            node_local_window_seconds=node_local_window_seconds,
        )
        # A detector family's solve window (sustained: its call; impulse: a tight one).
        candidate.event_time_ns, event_timing = family_solve_window(
            candidate,
            event_timing=event_timing,
            node_local_window_seconds=node_local_window_seconds,
            max_buffer_seconds=self.settings.max_sensor_buffer_seconds,
        )
        trigger_center_time_ns = candidate.event_time_ns
        if candidate.window_ends_with_trigger_frame:
            candidate.event_time_ns, event_timing = broadband_window_holding_last_arrival(
                trigger_center_time_ns,
                event_timing,
                node_local_window_seconds=node_local_window_seconds,
                coverage_wait_enabled=self.settings.localization_coverage_wait_all_streaming_nodes_enabled,
            )
        window_seconds = event_timing.event_span_seconds
        timeout_s = required_coverage_deadline_seconds(
            self.localization_config.localization_buffer_wait_max_seconds, event_timing, node_local_window_seconds
        )
        timeout_s += (candidate.event_time_ns - trigger_center_time_ns) / 1_000_000_000
        if candidate.wide_array_solve_window is not None:
            timeout_s += candidate.wide_array_solve_window.awaited_frame_seconds
        min_localization_sensors = max(2, int(self.localization_config.min_sensors_for_2d))
        # Wait for the per-node sensor buffers to actually cover the requested
        # window before asking for it. The legacy fixed 40 ms grace-sleep
        # retry was insufficient under steady-state ingest jitter and dropped
        # ~96 % of triggers in production with no diagnosable signal.
        ready, coverage_snapshot = await self._await_window_coverage(
            sensor_ids=sensor_ids,
            center_time_ns=candidate.event_time_ns,
            window_seconds=window_seconds,
            timeout_s=timeout_s,
            total_cap_seconds=event_timing.coverage_total_cap_seconds,
        )
        if not ready:
            half_window_ns = int(window_seconds / 2 * 1_000_000_000)
            target_start_ns = candidate.event_time_ns - half_window_ns
            present_starts = [
                state["start_time_ns"]
                for state in coverage_snapshot
                if state.get("present") and state.get("start_time_ns") is not None
            ]
            min_start_ns = min(present_starts) if present_starts else None
            # Two distinct failure modes share the same drop path:
            #   * `event_too_old` — buffer pruned past target; waiting can't help.
            #   * `buffer_lag_timeout` — sensors never caught up within timeout_s.
            reason = (
                "event_too_old"
                if (min_start_ns is not None and target_start_ns < min_start_ns)
                else "buffer_lag_timeout"
            )
            self._record_silent_drop(
                stage="localization",
                reason=reason,
                candidate_id=candidate.id,
                event_time_ns=candidate.event_time_ns,
                source_node_id=candidate.source_node_id,
                sample_rate_hz=candidate.sample_rate_hz,
                sensors_requested=len(sensor_ids),
                timeout_s=timeout_s,
                buffer_snapshot=coverage_snapshot,
            )
            return None

        # Coverage from the same snapshot as the samples: zero-filled (lost
        # packet) spans weight or drop the pairs they touch.
        windows, window_coverage_masks = await self.buffer.get_synchronized_window_with_coverage(
            sensor_ids=sensor_ids,
            center_time_ns=candidate.event_time_ns,
            window_seconds=window_seconds,
            sample_rate_hz=candidate.sample_rate_hz,
        )
        if not windows:
            # Rare residual race: coverage was present at the snapshot but the
            # synchronized fetch returned empty (e.g. concurrent rate-mismatch
            # wipe between snapshot and fetch). Keep the original drop reason
            # so an unexpected regression to "no_window" remains visible.
            buffer_snapshot = await self.buffer.snapshot_state(sensor_ids=sensor_ids)
            self._record_silent_drop(
                stage="localization",
                reason="no_window",
                candidate_id=candidate.id,
                event_time_ns=candidate.event_time_ns,
                source_node_id=candidate.source_node_id,
                sample_rate_hz=candidate.sample_rate_hz,
                sensors_requested=len(sensor_ids),
                buffer_snapshot=buffer_snapshot,
            )
            return None

        energies = {sensor_id: rms(sig) for sensor_id, sig in windows.items()}
        threshold = self.localization_config.trigger_rms * self.fusion_config.sensor_energy_threshold_multiplier
        # A channel joins on the array-wide bar OR on its own event SNR at its
        # siblings' event blocks, so a consistently quiet but live mic keeps the
        # solve in its full tier; a channel clipping alone never joins.
        # Snapshot on the loop (the tracker is loop-owned); the O(window)
        # block measurement then runs off it.
        half_window_ns = int(window_seconds / 2 * 1_000_000_000)
        level_snapshot = (
            None
            if self._sensor_level_tracker is None
            else self._sensor_level_tracker.snapshot(
                energies,
                candidate.event_time_ns - half_window_ns,
                candidate.event_time_ns + half_window_ns,
            )
        )
        participation = await asyncio.to_thread(
            select_participating_sensors,
            energies=energies,
            windows=windows,
            sample_rate_hz=candidate.sample_rate_hz,
            absolute_threshold_rms=threshold,
            level_snapshot=level_snapshot,
            sensor_node_ids=(
                await self.registry.sensor_node_ids(sorted(energies)) if level_snapshot is not None else {}
            ),
        )
        selected_ids, clipping_excluded_count = finalize_solve_sensor_selection(
            decision=participation,
            energies=energies,
            reads_every_covered_sensor=family_solve_reads_every_covered_sensor(candidate),
            minimum_sensor_count=min_localization_sensors,
        )
        self._metrics.localization_sensor_own_floor_admitted_count += len(
            set(participation.own_floor_admitted_ids).intersection(selected_ids)
        )
        self._metrics.localization_sensor_clipping_excluded_count += clipping_excluded_count
        if not selected_ids:
            selected_ids = triggering_node_sensor_ids(
                decision=participation,
                energies=energies,
                sensor_node_ids=await self.registry.sensor_node_ids(sorted(energies)),
                triggering_node_id=candidate.source_node_id,
            )
        if len(selected_ids) < 1:
            self._record_silent_drop(
                stage="localization",
                reason="low_energy",
                candidate_id=candidate.id,
                event_time_ns=candidate.event_time_ns,
                source_node_id=candidate.source_node_id,
                threshold=threshold,
                max_sensor_energy=max(energies.values()) if energies else 0.0,
                sensors_evaluated=len(energies),
            )
            return None

        # FREE_RUNNING clocks skewed past trust join no cross-node pair
        # (core/cross_node_timing_trust.py); their intra-node pairs stay.
        cross_node_untrusted_sensor_ids = await self.registry.cross_node_untrusted_sensor_ids()
        selected_ids = await self._admit_cross_node_sensors(
            selected_ids=selected_ids,
            # A clipping fault stays out of the solve whatever admits it.
            energies={
                sensor_id: energy
                for sensor_id, energy in energies.items()
                if sensor_id not in participation.clipping_fault_ids
            },
            cross_node_untrusted_sensor_ids=cross_node_untrusted_sensor_ids,
        )
        # P8: a sensor buffered at another rate is excluded, not resampled; say so per solve.
        excluded_sensor_features = await python_ingest_excluded_sensor_features(
            buffer=self.buffer,
            registry=self.registry,
            sensor_ids=sensor_ids,
            solve_sample_rate_hz=candidate.sample_rate_hz,
            ledger=self._solve_sensor_exclusions,
        )

        # A sensor whose node left the registry since selection has no node to
        # pair by (clock trust fails closed): it leaves the solve.
        selected_sensor_node_ids = await self.registry.sensor_node_ids(selected_ids)
        selected_ids = [sensor_id for sensor_id in selected_ids if sensor_id in selected_sensor_node_ids]
        if not selected_ids:
            self._record_silent_drop(stage="localization", reason="no_sensors", candidate_id=candidate.id)
            return None
        # A sensor whose window is mostly zero fill (lost packets) leaves the
        # solve and its tier count; it still renders and classifies.
        localization_solve_ids = coverage_admitted_sensor_ids(
            self.localization_config, window_coverage_masks, selected_ids, candidate.sample_rate_hz
        )
        self._metrics.localization_sensors_coverage_excluded_count += len(selected_ids) - len(localization_solve_ids)
        tier = self.degradation_model.tier_for_sensor_count(len(localization_solve_ids))
        selected_windows = {sensor_id: windows[sensor_id] for sensor_id in selected_ids}
        selected_positions = {sensor_id: sensor_positions[sensor_id] for sensor_id in selected_ids}
        selected_sensor_gain_offsets_db = await self.registry.sensor_gain_offsets_db(
            selected_ids
        )
        # Half-space (D7) is a single coplanar node's own up/down constraint; it
        # only applies unambiguously when every selected sensor belongs to one node.
        selected_node_ids = set(selected_sensor_node_ids.values())
        selected_half_space = (
            await self.registry.node_half_space(
                next(iter(selected_node_ids)), self.settings.localization_planar_half_space
            )
            if len(selected_node_ids) == 1
            else None
        )
        localization_audio_quality = {
            sensor_id: coverage_stats_for_mask(window_coverage_masks[sensor_id], candidate.sample_rate_hz)
            for sensor_id in selected_ids
            if sensor_id in window_coverage_masks
        }
        self._metrics.localization_frames_zero_padded_degraded += sum(
            1 for stats in localization_audio_quality.values() if stats.degraded
        )
        classification_windows = await self._classification_windows_for_event(
            candidate=candidate,
            selected_sensor_ids=selected_ids,
            fallback_windows=selected_windows,
        )
        classification_audio_quality, classification_audio_quality_source = await self._classification_quality_for_event(
            candidate=candidate,
            selected_sensor_ids=selected_ids,
            localization_audio_quality=localization_audio_quality,
            classification_windows=classification_windows,
        )
        self._record_degraded_audio_quality_metrics(
            candidate=candidate,
            source_window_type=classification_audio_quality_source,
            audio_quality=classification_audio_quality,
        )

        environment_location = self._sensor_centroid(selected_positions)
        # Same candidate set as the span: both run on one speed of sound.
        conditions = solve_temperature_conditions(
            self.environment_provider.get_conditions(environment_location), solve_geometry, sensor_ids
        )
        environment_summary = {
            "temperature_c": conditions.temperature_c,
            "humidity_fraction": conditions.humidity_fraction,
            "pressure_pa": conditions.pressure_pa,
            "wind_speed_mps": conditions.wind_speed_mps,
            "wind_dir_deg": conditions.wind_dir_deg,
            "metadata": dict(conditions.metadata or {}),
        }
        fallback_candidate = self._build_reference_sensor_candidate(
            candidate=candidate,
            energies=energies,
            sensor_positions=sensor_positions,
            selected_ids=selected_ids,
            selected_windows=selected_windows,
            classification_windows=classification_windows,
            environment_summary=environment_summary,
        )
        if self.localization_config.skip_localization_for_classification:
            return fallback_candidate

        localization_windows = self._condition_localization_windows(
            {sensor_id: selected_windows[sensor_id] for sensor_id in localization_solve_ids},
            candidate.sample_rate_hz,
            ingest_highpassed_node_ids=await self._ingest_highpassed_localization_node_ids(
                localization_solve_ids, candidate.event_time_ns - half_window_ns
            ),
        )
        localization_positions = {sensor_id: selected_positions[sensor_id] for sensor_id in localization_solve_ids}

        localization_kwargs: dict[str, object] = {}
        localize_parameters, localize_2d_parameters = self._localizer_signature_parameters()
        # A sensor with no clock report is an unknown clock, not a perfect one.
        selected_timing_uncertainty_seconds = {
            sensor_id: sensor_timing_uncertainty_seconds.get(sensor_id, clock_policy.unknown_uncertainty_seconds)
            for sensor_id in selected_ids
        }
        if "sensor_timing_uncertainty_seconds" in localize_parameters:
            localization_kwargs["sensor_timing_uncertainty_seconds"] = selected_timing_uncertainty_seconds
        if "sensor_node_ids" in localize_parameters:
            localization_kwargs["sensor_node_ids"] = selected_sensor_node_ids
        selected_cross_node_untrusted_sensor_ids = restrict_cross_node_excluded_sensor_ids(
            cross_node_untrusted_sensor_ids, selected_ids
        )
        if selected_cross_node_untrusted_sensor_ids and "cross_node_untrusted_sensor_ids" in localize_parameters:
            localization_kwargs["cross_node_untrusted_sensor_ids"] = selected_cross_node_untrusted_sensor_ids
        if "node_position_std_m" in localize_parameters:
            # Stated node position accuracy widens the solve covariance (owner decision).
            sensor_position_std_m = solve_geometry.sensor_position_std_m
            localization_kwargs["node_position_std_m"] = {
                sensor_id: sensor_position_std_m[sensor_id] for sensor_id in selected_ids if sensor_id in sensor_position_std_m
            }
        if "sound_speed_uncertainty_fraction" in localize_parameters:
            localization_kwargs["sound_speed_uncertainty_fraction"] = solve_sound_speed_uncertainty_fraction(
                conditions, self.localization_config
            )
        if "sensor_gain_offsets_db" in localize_parameters:
            localization_kwargs["sensor_gain_offsets_db"] = (
                selected_sensor_gain_offsets_db
            )
        if selected_half_space is not None and "half_space" in localize_parameters:
            localization_kwargs["half_space"] = selected_half_space
        localization_2d_kwargs: dict[str, object] = {}
        if localize_2d_parameters is not None:
            if "sensor_timing_uncertainty_seconds" in localize_2d_parameters:
                localization_2d_kwargs["sensor_timing_uncertainty_seconds"] = selected_timing_uncertainty_seconds
            # Phase 5: the 2D tier (~98% of compact-array solves) was node-blind —
            # no cross-node tau lift or clock weighting could ever apply to it.
            if "sensor_node_ids" in localize_2d_parameters:
                localization_2d_kwargs["sensor_node_ids"] = selected_sensor_node_ids
            if selected_cross_node_untrusted_sensor_ids and "cross_node_untrusted_sensor_ids" in localize_2d_parameters:
                localization_2d_kwargs["cross_node_untrusted_sensor_ids"] = selected_cross_node_untrusted_sensor_ids
            if "node_position_std_m" in localization_kwargs and "node_position_std_m" in localize_2d_parameters:
                localization_2d_kwargs["node_position_std_m"] = localization_kwargs["node_position_std_m"]
        sensor_pair_coverage = sensor_pair_coverage_for_solve(
            self.localization_config, window_coverage_masks, localization_solve_ids, candidate.sample_rate_hz
        )
        if sensor_pair_coverage is not None:
            if "sensor_pair_coverage" in localize_parameters:
                localization_kwargs["sensor_pair_coverage"] = sensor_pair_coverage
            if localize_2d_parameters is not None and "sensor_pair_coverage" in localize_2d_parameters:
                localization_2d_kwargs["sensor_pair_coverage"] = sensor_pair_coverage
        localization_branch: LocalizationBranch | None = None
        # Three point nodes' outcome record (a heard outcome too, with no branch).
        height_constraint_features: dict[str, object] = {}
        # The solve's own sensors: a coverage-excluded sensor contributed nothing.
        contributing_centroid_m = (
            np.mean(
                np.vstack(
                    [np.asarray(pos, dtype=np.float64) for pos in localization_positions.values()]
                ),
                axis=0,
            )
            if localization_positions
            else None
        )
        if tier == "full_3d":
            self._metrics.localization_tier_full_3d_count += 1
            try:
                localization = await asyncio.to_thread(
                    self.localizer.localize,
                    localization_positions,
                    localization_windows,
                    candidate.sample_rate_hz,
                    conditions.temperature_c,
                    conditions.humidity_fraction,
                    **localization_kwargs,
                )
                self._record_cross_node_pair_stats(localization)
                localization_branch = self._build_localization_branch(
                    localization=localization,
                    selected_windows=selected_windows,
                    classification_windows=classification_windows,
                    capability_tier=tier,
                    contributing_centroid_m=contributing_centroid_m,
                )
            except LocalizationError as exc:
                self._metrics.localization_failures += 1
                if "did not converge" in str(exc):
                    self._metrics.localization_solver_unconverged_count += 1
        elif tier == "2d" and height_constrained_ingest_applies(
            self.settings, list(localization_positions), selected_sensor_node_ids
        ):
            self._metrics.localization_tier_2d_count += 1
            three_point_node_solve = await asyncio.to_thread(
                solve_three_point_nodes_ingest,
                localizer=self.localizer,
                settings=self.settings,
                metrics=self._metrics,
                sensor_positions=localization_positions,
                sensor_windows=localization_windows,
                sample_rate_hz=candidate.sample_rate_hz,
                temperature_c=conditions.temperature_c,
                humidity_fraction=conditions.humidity_fraction,
                sensor_node_ids=selected_sensor_node_ids,
                sensor_timing_uncertainty_seconds=selected_timing_uncertainty_seconds,
                sensor_position_std_m=solve_geometry.sensor_position_std_m,
                cross_node_untrusted_sensor_ids=selected_cross_node_untrusted_sensor_ids or None,
                sensor_pair_coverage=sensor_pair_coverage,
            )
            height_constraint_features = three_point_node_solve.stored_features
            if three_point_node_solve.localization is not None:
                localization_branch = self._build_localization_branch(
                    localization=three_point_node_solve.localization,
                    selected_windows=selected_windows,
                    classification_windows=classification_windows,
                    capability_tier=tier,
                    contributing_centroid_m=contributing_centroid_m,
                )
        elif tier == "2d" and hasattr(self.localizer, "localize_2d"):
            self._metrics.localization_tier_2d_count += 1
            if getattr(self.localizer, "default_algorithm", "gcc_phat") != "gcc_phat":
                self._metrics.localization_config_bypassed_count += 1
            try:
                mean_z = float(np.mean([pos[2] for pos in localization_positions.values()]))
                localization = await asyncio.to_thread(
                    self.localizer.localize_2d,
                    localization_positions,
                    localization_windows,
                    candidate.sample_rate_hz,
                    conditions.temperature_c,
                    conditions.humidity_fraction,
                    mean_z,
                    **localization_2d_kwargs,
                )
                self._record_cross_node_pair_stats(localization)
                localization_branch = self._build_localization_branch(
                    localization=localization,
                    selected_windows=selected_windows,
                    classification_windows=classification_windows,
                    capability_tier=tier,
                    contributing_centroid_m=contributing_centroid_m,
                )
            except LocalizationError:
                self._metrics.localization_failures += 1

        if localization_branch is not None:
            localization_branch = await self._maybe_fuse_multi_node_bearing(
                localization_branch,
                node_id=candidate.source_node_id,
                contributing_centroid_m=contributing_centroid_m,
                event_time_ns=candidate.event_time_ns,
                sound_speed_mps=None,
                node_position_std_m=solve_geometry.node_position_std_m.get(candidate.source_node_id),
            )

        return LocalizedCandidate(
            candidate=candidate,
            localization_branch=localization_branch,
            selected_sensor_ids=selected_ids,
            selected_windows=selected_windows,
            selected_positions=selected_positions,
            classification_selected_windows=classification_windows,
            omni_reference_sensor=fallback_candidate.omni_reference_sensor,
            omni_reference_signal=fallback_candidate.omni_reference_signal,
            omni_position_m=fallback_candidate.omni_position_m,
            omni_classification_reference_signal=fallback_candidate.omni_classification_reference_signal,
            localization_audio_quality=localization_audio_quality,
            classification_audio_quality=classification_audio_quality,
            classification_audio_quality_source=classification_audio_quality_source,
            environment=environment_summary,
            extra_classification_features={
                **excluded_sensor_features,
                **family_classification_features(candidate),
                **height_constraint_features,
            },
            classification_score_pooling_request=family_classification_score_pooling_request(candidate),
        )

    # ------------------------------------------------------------------
    # Classification + assembly — delegates to orchestrator and assembler
    # ------------------------------------------------------------------

    async def _classify_and_assemble(self, product: LocalizedCandidate) -> list[DetectionProduct]:
        """Classify a localized candidate's beamformed render.

        Raw omni inference is intentionally reserved for ContinuousOmniScanner.
        This keeps triggered work spatially meaningful and avoids re-running
        BirdNET/YAMNet over the same ambient window.

        With window label reconciliation on, an attributed sibling is parked
        (empty return, product flagged) until its window completes; the last
        sibling to arrive returns the whole window's detections.
        """
        if product.localization_branch is None:
            return []
        localized = await self._classify_and_attribute_localized(product)
        if localized is None:
            product.classification_unavailable = True
            self._withdraw_from_window_reconciliation(product)
            return []
        if self._window_label_reconciler is None or product.onset_attribution_context is None:
            return await self._assemble_localized_classification(product, localized)
        context = product.onset_attribution_context
        ready = self._window_label_reconciler.submit(
            window_id=context.window_id,
            sibling_count=context.sibling_product_count,
            candidate_id=product.candidate.id,
            sibling=WindowSibling(product=product, classified=localized),
        )
        self._sync_window_reconciliation_metrics()
        if not ready:
            product.held_for_window_label_reconciliation = True
            return []
        detection_products: list[DetectionProduct] = []
        own_assembly_empty = False
        for sibling in ready:
            assembled = await self._assemble_localized_classification(sibling.product, sibling.classified)
            if not assembled and sibling.product is product:
                own_assembly_empty = True
            elif not assembled:
                # The worker only sees this product's outcome; account for parked siblings here.
                await resolve_classification_without_detections(self, sibling.product)
            detection_products.extend(assembled)
        if own_assembly_empty and detection_products:
            # The worker resolves this product as empty only when the whole window is.
            await resolve_classification_without_detections(self, product)
        return detection_products

    async def _classify_and_attribute_localized(self, product: LocalizedCandidate) -> ClassifiedResult | None:
        """Beamformed classification of one localized product (a point network's
        aligned clearest-node clip instead, P7), then onset attribution."""
        # The family's pooling (impulse: max_over_frames) and the clip kind's routing
        # context (plan 3E: continuous_clip) cover the point-node clip too.
        with product_score_pooling_override(product.classification_score_pooling_request), classifier_clip_kind_scope(
            python_direct_classifier_clip_kind(product)
        ):
            localized = await classify_python_ingest_call(
                self, product, default_classification=lambda: self._classify_beamformed_render(product)
            )
        if localized is None:
            return None
        if product.classification_low_priority_survey:
            count_survey_classification_labels(self._metrics.survey_classification_label_counts, localized.classification)
        if self._onset_attributor is not None and product.onset_attribution_context is not None:
            # Plan 1F: keep only the labels whose segment span covers this cluster's onsets.
            time_bound = python_direct_time_bound_classification(
                localized.classification,
                product.onset_attribution_context,
                min_secondary_confidence=self.settings.detection_min_confidence,
            )
            if time_bound is not localized.classification:
                localized = await self._classification_orchestrator.relabel_classified_result(
                    localized, time_bound, event_time_ns=product.candidate.event_time_ns
                )
            localized = await self._onset_attributor.attribute(  # Field Mode W3-attribution
                localized, product.onset_attribution_context, event_time_ns=product.candidate.event_time_ns
            )
        if product.extra_classification_features:
            localized.classification.features.update(product.extra_classification_features)
        return localized

    async def _classify_beamformed_render(self, product: LocalizedCandidate) -> ClassifiedResult | None:
        branch = product.localization_branch
        with product_score_pooling_override(product.classification_score_pooling_request):
            localized = await self._classification_orchestrator.classify_beamformed_only(
                sample_rate_hz=product.candidate.sample_rate_hz,
                capability_tier=branch.capability_tier,
                selected_sensor_ids=product.selected_sensor_ids,
                selected_positions=product.selected_positions,
                selected_windows=product.classification_selected_windows,
                localization_position_m=branch.localization_position_m,
                event_time_ns=product.candidate.event_time_ns,
                alias_cutoff_hz=branch.alias_cutoff_hz,
            )
        if localized is not None:
            self._metrics.beamform_renders += 1
        return localized

    async def _assemble_localized_classification(
        self, product: LocalizedCandidate, localized: ClassifiedResult
    ) -> list[DetectionProduct]:
        branch = product.localization_branch
        await self._maybe_trigger_speech_capture(
            node_id=product.candidate.source_node_id,
            sensor_id=branch.reference_sensor,
            event_time_ns=product.candidate.event_time_ns,
            scores=localized.classification.scores,
        )
        maybe_detection = await self._assemble_reporting_branch(
            product=product,
            classified=localized,
            reporting_modality="localized",
            localization_position_m=branch.localization_position_m,
            localization_confidence=branch.localization_confidence,
            localization_gdop=branch.localization_gdop,
            localization_position_covariance_m2=branch.localization_position_covariance_m2,
            localization_range_observability=branch.localization_range_observability,
            localization_residual_rms_seconds=branch.localization_residual_rms_seconds,
            localization_range_projection_mode=branch.localization_range_projection_mode,
            reference_sensor=branch.reference_sensor,
            reference_signal=branch.reference_signal,
            tdoa_s=branch.tdoa_s,
            capability_tier=branch.capability_tier,
            localization_method=branch.localization_method,
        )
        return [maybe_detection] if maybe_detection is not None else []

    # --- closeout B2: window label reconciliation ---
    def _withdraw_from_window_reconciliation(self, product: LocalizedCandidate) -> None:
        """A sibling that will never be classified must not hold its window until the timeout."""
        context = product.onset_attribution_context
        if self._window_label_reconciler is None or context is None:
            return
        self._window_label_reconciler.withdraw(
            window_id=context.window_id, sibling_count=context.sibling_product_count, candidate_id=product.candidate.id
        )

    def _sync_window_reconciliation_metrics(self) -> None:
        counters = self._window_label_reconciler.counters
        self._metrics.onset_window_reconciled_count = counters.windows_reconciled
        self._metrics.onset_window_reconciliation_timeout_count = counters.windows_timed_out
        self._metrics.onset_window_reconciliation_dropped_label_count = counters.labels_dropped
        self._metrics.onset_window_reconciliation_late_sibling_count = counters.late_siblings

    async def _emit_released_reconciliation_window(self, siblings: list[WindowSibling]) -> None:
        """Assemble a window released off the worker path (timeout, eviction, withdrawal)."""
        self._sync_window_reconciliation_metrics()
        for sibling in siblings:
            try:
                assembled = await self._assemble_localized_classification(sibling.product, sibling.classified)
                if not assembled:
                    await resolve_classification_without_detections(self, sibling.product)
                for detection_product in assembled:
                    if await self._enqueue_stage(self._rules_queue, detection_product):
                        self._metrics.classification_stage_out += 1
            except Exception as exc:  # pragma: no cover - resilience path
                self._metrics.classification_failures += 1
                self._record_worker_exception(stage="classification", exc=exc, candidate_id=sibling.product.candidate.id)

    async def release_pending_window_reconciliation(self) -> None:
        """Emit every parked sibling now (drain and shutdown: no more siblings will come)."""
        if self._window_label_reconciler is not None:
            await self._window_label_reconciler.release_all()
            self._sync_window_reconciliation_metrics()
    # --- end closeout B2 ---

    async def _classification_windows_for_event(
        self,
        *,
        candidate: EventCandidate,
        selected_sensor_ids: list[str],
        fallback_windows: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        clip_span = family_classifier_clip_span(candidate)
        if clip_span is not None:
            # Plan 2A: the family's event clip (it runs past the solve window).
            await self._await_window_coverage(
                sensor_ids=selected_sensor_ids,
                center_time_ns=clip_span.center_time_ns,
                window_seconds=clip_span.seconds,
                timeout_s=self.localization_config.localization_buffer_wait_max_seconds + clip_span.seconds,
                total_cap_seconds=self.localization_config.localization_buffer_wait_max_seconds + clip_span.seconds,
            )
            clip_windows = await self.buffer.get_synchronized_window(
                sensor_ids=selected_sensor_ids,
                center_time_ns=clip_span.center_time_ns,
                window_seconds=clip_span.seconds,
                sample_rate_hz=candidate.sample_rate_hz,
            )
            return {
                sensor_id: clip_windows.get(sensor_id, fallback_windows.get(sensor_id))
                for sensor_id in selected_sensor_ids
                if sensor_id in clip_windows or sensor_id in fallback_windows
            }
        if (
            self.localization_config.classification_window_seconds
            <= self.localization_config.localization_window_seconds
        ):
            return fallback_windows

        trailing_windows = await self.buffer.get_synchronized_window_ending_at(
            sensor_ids=selected_sensor_ids,
            end_time_ns=candidate.event_time_ns,
            window_seconds=self.localization_config.classification_window_seconds,
            sample_rate_hz=candidate.sample_rate_hz,
        )
        # Use trailing windows per-sensor where available so that sensors with
        # sufficient buffered history give BirdNET longer audio.  Previously the
        # all-or-nothing count check caused every sensor to fall back to the short
        # localization window whenever any single sensor lacked a full trailing window.
        merged: dict[str, np.ndarray] = {}
        for sensor_id in selected_sensor_ids:
            if sensor_id in trailing_windows:
                merged[sensor_id] = trailing_windows[sensor_id]
            elif sensor_id in fallback_windows:
                merged[sensor_id] = fallback_windows[sensor_id]
        return merged

    async def _classification_quality_for_event(
        self,
        *,
        candidate: EventCandidate,
        selected_sensor_ids: list[str],
        localization_audio_quality: dict[str, AudioCoverageStats],
        classification_windows: dict[str, np.ndarray],
    ) -> tuple[dict[str, AudioCoverageStats], str]:
        if (
            self.localization_config.classification_window_seconds
            <= self.localization_config.localization_window_seconds
        ):
            return localization_audio_quality, "localization_centered"

        trailing_quality = await self.buffer.get_synchronized_window_ending_at_coverage_stats(
            sensor_ids=selected_sensor_ids,
            end_time_ns=candidate.event_time_ns,
            window_seconds=self.localization_config.classification_window_seconds,
            sample_rate_hz=candidate.sample_rate_hz,
        )
        merged: dict[str, AudioCoverageStats] = {}
        trailing_count = 0
        for sensor_id in selected_sensor_ids:
            if sensor_id in classification_windows and sensor_id in trailing_quality:
                merged[sensor_id] = trailing_quality[sensor_id]
                trailing_count += 1
            elif sensor_id in localization_audio_quality:
                merged[sensor_id] = localization_audio_quality[sensor_id]
        if trailing_count == 0:
            source = "localization_centered"
        elif trailing_count == len(merged):
            source = "classification_trailing"
        else:
            source = "mixed"
        return merged, source

    def _record_degraded_audio_quality_metrics(
        self,
        *,
        candidate: EventCandidate,
        source_window_type: str,
        audio_quality: dict[str, AudioCoverageStats],
    ) -> None:
        degraded_stats = {
            sensor_id: stats
            for sensor_id, stats in audio_quality.items()
            if stats.degraded
        }
        if not degraded_stats:
            return
        # Always count every degraded sensor; the cumulative metric is the
        # authoritative signal for monitoring.
        self._metrics.frames_zero_padded_degraded += len(degraded_stats)
        # Rate-limit the log per source node — a persistently degraded node
        # would otherwise emit this warning on every candidate and saturate the
        # log ring buffer (observed ~7 warnings/sec on a single-node deployment).
        rate_key = candidate.source_node_id or ""
        now_s = time.monotonic()
        last_logged_s = self._degraded_audio_warning_last_logged_s.get(rate_key, 0.0)
        if now_s - last_logged_s < self._degraded_audio_warning_interval_seconds:
            return
        self._degraded_audio_warning_last_logged_s[rate_key] = now_s
        logger.warning(
            "Zero-padded degraded audio coverage detected",
            extra={
                "candidate_id": candidate.id,
                "source_node_id": candidate.source_node_id,
                "source_window_type": source_window_type,
                "degraded_sensor_ids": sorted(degraded_stats.keys()),
                "max_missing_ratio": max(stats.missing_ratio for stats in degraded_stats.values()),
                "max_gap_seconds": max(stats.max_gap_seconds for stats in degraded_stats.values()),
                "degraded_count_total": self._metrics.frames_zero_padded_degraded,
            },
        )

    def _build_reference_sensor_candidate(
        self,
        *,
        candidate: EventCandidate,
        energies: dict[str, float],
        sensor_positions: dict[str, np.ndarray],
        selected_ids: list[str],
        selected_windows: dict[str, np.ndarray],
        classification_windows: dict[str, np.ndarray],
        environment_summary: dict[str, Any],
    ) -> LocalizedCandidate:
        # The loudest SOLVED sensor: the loudest overall can be a clipping fault
        # kept out of the solve (core/localization_sensor_participation.py).
        reference_sensor = max(selected_ids, key=lambda sensor_id: energies[sensor_id])
        ref_signal = selected_windows[reference_sensor]
        ref_pos = sensor_positions[reference_sensor]
        return LocalizedCandidate(
            candidate=candidate,
            localization_branch=None,
            selected_sensor_ids=selected_ids,
            selected_windows=selected_windows,
            selected_positions={sensor_id: sensor_positions[sensor_id] for sensor_id in selected_ids},
            classification_selected_windows=classification_windows,
            omni_reference_sensor=reference_sensor,
            omni_reference_signal=ref_signal,
            omni_position_m=(float(ref_pos[0]), float(ref_pos[1]), float(ref_pos[2])),
            omni_classification_reference_signal=classification_windows.get(reference_sensor, ref_signal),
            localization_audio_quality={},
            classification_audio_quality={},
            classification_audio_quality_source="localization_centered",
            environment=environment_summary,
        )

    def _floor_unobservable_vertical_variance(self, covariance_m2):
        """Widen the vertical axis when altitude was never actually solved.

        A 2D-tier solve has fewer contributing sensors than ``min_sensors_for_3d``,
        so z is not observable — the solver leaves it at (or near) the array's own
        altitude. The covariance nevertheless came back tight on that axis: field
        data showed σ_z ≈ 9 cm alongside σ_xy = 250 m, i.e. an altitude asserted to
        centimetre precision that was really just the node's own z copied through.
        Downstream consumers read that as authoritative, which is how tracks ended
        up rendered tens of metres below ground with no visible uncertainty.

        The eigenvalue clamp cannot fix this: it applies a ceiling only
        (``np.minimum``), so a falsely *small* variance passes straight through.
        Uses the same additive-outer-product widening the solver already applies to
        the radial axis in cartesian_tdoa, which keeps the matrix symmetric and
        positive semi-definite.
        """
        if covariance_m2 is None:
            return covariance_m2
        floor_std_m = self.localization_config.localization_position_std_floor_m
        if floor_std_m <= 0.0:
            return covariance_m2
        covariance = np.asarray(covariance_m2, dtype=np.float64)
        if covariance.shape != (3, 3) or not np.all(np.isfinite(covariance)):
            return covariance_m2
        vertical_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        vertical_variance_m2 = float(vertical_axis @ covariance @ vertical_axis)
        deficit_m2 = (floor_std_m**2) - vertical_variance_m2
        if deficit_m2 <= 0.0:
            return covariance_m2
        widened = covariance + deficit_m2 * np.outer(vertical_axis, vertical_axis)
        self._metrics.localization_vertical_variance_floored_count += 1
        return [[float(value) for value in row] for row in widened]

    def _clamp_localization_covariance(
        self,
        covariance_m2,
        *,
        position_m,
        contributing_centroid_m,
        capability_tier: str | None = None,
        range_projection_mode: str | None = None,
    ):
        """Range-proportional covariance clamp shared by both ingest seams.

        Effective per-axis std ceiling scales with distance from the contributing
        sensors, so a 1 m near-field solve stays tight while a 1 km bearing cone can
        carry honest uncertainty (up to the absolute ceiling). ``std_factor <= 0``
        reproduces the legacy fixed clamp exactly.

        When ``capability_tier`` says altitude was not solved, the vertical axis is
        widened first so the ceiling clamp below still applies to the honest value.

        An unobservable-range mode's point is a placeholder along the ray (often
        the 50 m default): the source may be anywhere out to the far-field
        envelope, so the range term is the envelope, not the placeholder's
        distance. Otherwise a 2 km gunshot's honest radial spread would be
        clamped to the placeholder's 50 m.
        """
        cfg = self.localization_config
        if capability_tier is not None and capability_tier not in {"full_3d", "3d"}:
            covariance_m2 = self._floor_unobservable_vertical_variance(covariance_m2)
        range_m = 0.0
        if contributing_centroid_m is not None and position_m is not None:
            pos = np.asarray(position_m, dtype=np.float64).reshape(-1)
            cen = np.asarray(contributing_centroid_m, dtype=np.float64).reshape(-1)
            if pos.size == 3 and cen.size == 3 and np.all(np.isfinite(pos)) and np.all(np.isfinite(cen)):
                range_m = float(np.linalg.norm(pos - cen))
        if normalize_range_mode(range_projection_mode) in UNOBSERVABLE_RANGE_MODES:
            if cfg.localization_bearing_cone_far_field_envelope_enabled and range_m > 0.0:
                covariance_m2 = covariance_with_radial_std_at_least(
                    covariance_m2,
                    position_m=position_m,
                    centroid_m=contributing_centroid_m,
                    radial_std_m=float(cfg.localization_far_field_max_range_m),
                )
            range_m = max(range_m, float(cfg.localization_far_field_max_range_m))
        capped, range_capped = clamp_covariance_eigenvalues_range_proportional(
            covariance_m2,
            range_m=range_m,
            std_factor=cfg.localization_std_range_factor,
            floor_std_m=cfg.localization_position_std_floor_m,
            ceiling_std_m=cfg.localization_max_position_std_m,
        )
        if range_capped:
            self._metrics.localization_covariance_range_capped_count += 1
        return capped

    async def _maybe_fuse_multi_node_bearing(
        self,
        branch: LocalizationBranch,
        *,
        node_id: str,
        contributing_centroid_m: np.ndarray | None,
        event_time_ns: int,
        sound_speed_mps: float | None,
        node_position_std_m: float | None | ReadNodePositionStdFromRegistry = READ_NODE_POSITION_STD_FROM_REGISTRY,
    ) -> LocalizationBranch:
        """Opportunistically upgrade a single-node cone via bearing triangulation.

        Server-side, feature-flagged (Phase 4). Registers this cone as a bearing
        observation and, if another node's cone corroborates within the window,
        intersects them to recover range — upgrading the branch in place. Earlier
        detections are not retro-edited (Phase 3 track association merges them); this
        is purely opportunistic on the second-arriving candidate, so cadence is
        unchanged. Returns the branch unmodified when disabled, ineligible, or
        degenerate.
        """

        if not self.settings.multi_node_bearing_fusion_enabled:
            return branch
        if contributing_centroid_m is None or branch.localization_position_covariance_m2 is None:
            return branch
        mode = branch.localization_range_projection_mode
        obs_low = (
            branch.localization_range_observability is not None
            and branch.localization_range_observability < 0.10
        )
        # Only unobservable-range single-node cones benefit; a refined range is left
        # alone unless its observability is low (marginal range). One array's
        # far-field bearing is range_asymptotic since the bearing_only demotion.
        if not (mode in {RANGE_BEARING_PROJECTED, RANGE_ASYMPTOTIC} or (mode == RANGE_REFINED and obs_low)):
            return branch

        position = np.asarray(branch.localization_position_m, dtype=np.float64)
        centroid = np.asarray(contributing_centroid_m, dtype=np.float64).reshape(-1)
        bearing = position - centroid
        norm = float(np.linalg.norm(bearing))
        if centroid.size != 3 or norm < 1e-9 or not np.all(np.isfinite(position)):
            return branch
        direction = bearing / norm
        cov = np.asarray(branch.localization_position_covariance_m2, dtype=np.float64)
        if cov.shape != (3, 3) or not np.all(np.isfinite(cov)):
            return branch
        radial_var = float(direction @ cov @ direction)
        lateral_var_m2 = max((float(np.trace(cov)) - radial_var) / 2.0, BEARING_LATERAL_VARIANCE_FLOOR_M2)
        # The solve covariance already includes the node's stated position error
        # (cartesian_tdoa node-position term, sidecar equivalent): for a single-node
        # cone a rigid shift moves the solution ~1:1, so it contributes ~σ² laterally
        # and does not grow with range. Split it off so only the angular part is
        # rescaled to the fused range.
        # A Python solve passes its snapshot's value (the std its covariance used);
        # a Rust render has no snapshot here and reads the registry now.
        if isinstance(node_position_std_m, ReadNodePositionStdFromRegistry):
            node_position_std_m = await self.registry.node_position_std_m(node_id)
        node_position_std_m = float(node_position_std_m or 0.0)
        angular_lateral_var_m2 = max(
            lateral_var_m2 - node_position_std_m * node_position_std_m, BEARING_LATERAL_VARIANCE_FLOOR_M2
        )

        now_ns = time.time_ns()
        ttl_ns = int(self.settings.multi_node_bearing_ttl_seconds * 1e9)
        observation = BearingObservation(
            node_id=node_id,
            origin_m=centroid,
            direction=direction,
            lateral_std_m=float(np.sqrt(angular_lateral_var_m2)),
            confidence=float(branch.localization_confidence),
            event_time_ns=int(event_time_ns),
            range_prior_m=norm,
            expiry_ns=now_ns + ttl_ns,
            position_std_m=node_position_std_m,
        )
        await self._bearing_fusion_store.register(observation, now_ns=now_ns, sound_speed_mps=sound_speed_mps)
        corroborators = await self._bearing_fusion_store.corroborators(
            observation,
            now_ns=now_ns,
            window_seconds=self.settings.multi_node_bearing_window_seconds,
            sound_speed_mps=sound_speed_mps,
        )
        if not corroborators:
            # Plan 2F: a lone cone still pins the source laterally for track binding.
            return self._with_bearing_partial_constraints(branch, observation, [observation], "insufficient_nodes")

        self._metrics.localization_bearing_fusion_attempt_count += 1
        # Plan 2F: cones aligned to this cone's emission time (a tracked source's
        # velocity moves them; otherwise they widen by an assumed speed).
        result = fuse_bearings_emission_aligned(
            [observation, *corroborators],
            timing_config=self._bearing_fusion_store.timing_config,
            sound_speed_mps=sound_speed_mps,
            source_velocity_m_per_s=track_velocity_on_cone(
                observation,
                await self.tracker.snapshot(include_hidden=True),
                max_miss_sigma=self.settings.multi_node_bearing_max_miss_sigma,
            ),
            window_seconds=self.settings.multi_node_bearing_window_seconds,
            min_separation_deg=self.settings.multi_node_bearing_min_separation_deg,
            max_condition=self.settings.multi_node_bearing_max_condition,
            max_range_m=self.localization_config.localization_max_range_m,
            max_miss_sigma=self.settings.multi_node_bearing_max_miss_sigma,
            min_lateral_std_m=self.settings.multi_node_bearing_min_lateral_std_m,
        )
        branch = self._with_bearing_partial_constraints(branch, observation, [observation, *corroborators], result)
        if not isinstance(result, BearingFusionResult):
            # Every rejection keeps this node's original cone unchanged.
            if result == "stale":
                self._metrics.localization_bearing_fusion_stale_count += 1
            elif result in {"behind_array", "rays_disagree"}:
                self._metrics.localization_bearing_fusion_disagreement_count += 1
            else:
                self._metrics.localization_bearing_fusion_degenerate_count += 1
            return branch
        if node_id not in result.contributor_node_ids:
            # Outlier rejection dropped this node's cone: the fix belongs to the
            # other nodes' source, so this cone stays as it was.
            self._metrics.localization_bearing_fusion_disagreement_count += 1
            # Its own cone (not the others' fix) is the constraint it carries.
            return self._with_bearing_partial_constraints(branch, observation, [observation], "rays_disagree")

        fused_position = result.position_m
        fused_cov = self._clamp_localization_covariance(
            result.covariance_m2.tolist(),
            position_m=fused_position,
            contributing_centroid_m=centroid,
        )
        observability = range_observability_from_covariance(
            result.covariance_m2, fused_position - centroid
        )
        self._metrics.localization_bearing_fusion_fused_count += 1
        self._metrics.last_bearing_fusion_contributor_count = len(result.contributor_node_ids)
        return replace(
            branch,
            localization_position_m=(
                float(fused_position[0]),
                float(fused_position[1]),
                float(fused_position[2]),
            ),
            localization_position_covariance_m2=fused_cov,
            localization_range_observability=observability,
            localization_range_projection_mode=RANGE_REFINED,
            # The fused confidence already weighs every cone's confidence
            # (noisy-OR) by how well the rays agree; max() with this cone hid a
            # disagreement-lowered value from everything downstream.
            localization_confidence=min(0.95, float(result.confidence)),
            localization_method="multi_node_bearing_triangulation",
        )

    @staticmethod
    def _with_bearing_partial_constraints(
        branch: LocalizationBranch,
        observation: BearingObservation,
        contributing_observations: list[BearingObservation],
        fusion_outcome: BearingFusionResult | str,
    ) -> LocalizationBranch:
        """Keep what the bearing evidence still says when it is not a full fix (plan 2F)."""
        return replace(
            branch,
            bearing_partial_constraints=partial_constraints_from_bearing_fusion(
                reference_observation=observation,
                contributing_observations=contributing_observations,
                fusion_outcome=fusion_outcome,
                config=BearingFusionPartialConstraintConfig(),
            ),
        )

    def _record_range_projection_metrics(self, mode: str | None) -> None:
        """Count range-projection states canonically across both ingest paths."""
        canonical = normalize_range_mode(mode)
        if canonical == RANGE_ASYMPTOTIC:
            self._metrics.localization_range_asymptotic_count += 1
        elif canonical == RANGE_BOUNDARY:
            self._metrics.localization_range_boundary_count += 1
        # Legacy telemetry: surfaces sidecars that have not yet been rebuilt with
        # the canonical vocabulary (they still get the haircut via normalization).
        if mode == LEGACY_PRIOR_PROJECTED:
            self._metrics.localization_prior_projected_count += 1

    def _localization_position_is_reportable(
        self,
        position_m,
        contributing_centroid_m: np.ndarray | None,
    ) -> bool:
        """Apply the shared physical localization envelope to an inbound position."""
        position = np.asarray(position_m, dtype=np.float64).reshape(-1)
        if position.size != 3 or not np.all(np.isfinite(position)):
            return False
        # Measured from the contributing sensors (the origin when unknown), so a
        # node surveyed far from origin keeps its full envelope. The radial
        # search is bounded by the far-field envelope, so a runaway radius no
        # longer reaches here.

        max_range_m = self.localization_config.localization_max_range_m
        if max_range_m <= 0.0:
            return True
        centroid = (
            np.asarray(contributing_centroid_m, dtype=np.float64).reshape(-1)
            if contributing_centroid_m is not None
            else np.zeros(3, dtype=np.float64)
        )
        return centroid.size != 3 or float(np.linalg.norm(position - centroid)) <= max_range_m

    def _localization_quality_is_reportable(
        self,
        *,
        confidence: float | None,
        gdop: float | None,
    ) -> str | None:
        """Decide whether a solve's geometry can support a *localized* report.

        Returns ``None`` when reportable, else a short reason string for the drop
        record. Shared by both ingest seams so a solve is judged identically
        whether it came from the Python solver or a precomputed Rust TDOA result.

        Rejection here is not a discard: the candidate falls back to omni evidence
        at its node, which is the honest representation of "we heard it but cannot
        say where". Without this, an ill-conditioned solve was published as a point
        fix with a real lat/lon, spawning tracks the operator could not distinguish
        from genuine ones.

        Deliberately narrow. Range-mode handling already degrades poor geometry
        gracefully (``range_asymptotic``/``range_boundary`` render as bearing rays
        and create no tracks, and ``range_bearing_projected`` is a *supported*
        "good bearing, unknown range" result that legitimately has an unbounded
        GDOP). This gate exists for the case that machinery cannot see: a solve
        arriving with no range-mode metadata at all, where confidence is the only
        remaining evidence that the geometry was bad.

        Both thresholds ship disabled — measurement found no value that separates
        good geometry from bad on either signal (see the config field comments for
        the numbers). Opt in per deployment.
        """
        cfg = self.localization_config

        # Off by default (0). When an operator does set a ceiling, a non-finite
        # GDOP counts as exceeding it. GDOP is NOT checked otherwise: a compact
        # array yields astronomically large — often infinite — GDOP even for
        # perfectly good bearing solves, so it cannot gate on its own.
        max_gdop = cfg.localization_max_reportable_gdop
        if max_gdop > 0.0 and gdop is not None and not (gdop <= max_gdop):
            return "gdop_above_ceiling"

        min_confidence = cfg.localization_min_reportable_confidence
        if min_confidence > 0.0 and confidence is not None and confidence < min_confidence:
            return "low_localization_confidence"

        return None

    def _build_localization_branch(
        self,
        *,
        localization,
        selected_windows: dict[str, np.ndarray],
        classification_windows: dict[str, np.ndarray],
        capability_tier: str,
        contributing_centroid_m: np.ndarray | None = None,
    ) -> LocalizationBranch | None:
        # Sanity gate: drop unphysical solver blowups before they become a track. The
        # candidate falls back to its omni branch (no localized position) instead.
        # Range is measured from the contributing-sensor centroid (how far the source
        # is from the array), NOT the site origin — a node surveyed far from origin
        # must still be allowed a legitimate 1 km solve. A 5 km absolute origin
        # backstop still catches runaway coordinates.
        if not FusionNode._localization_position_is_reportable(
            self,
            localization.position_m,
            contributing_centroid_m,
        ):
            self._metrics.localization_rejected_out_of_range_count += 1
            self._record_silent_drop(stage="localization", reason="position_out_of_range")
            return None

        reference_signal = selected_windows[localization.reference_sensor]
        # Stamp from this result, never the dispatcher's shared last-algorithm:
        # concurrent solves would otherwise label each other's detections.
        # Only non-dispatching localizers leave resolved_algorithm unset, and for
        # those the class name is the algorithm that actually ran.
        localization_method = localization.resolved_algorithm or type(self.localizer).__name__
        self._metrics.last_localization_algorithm = localization_method
        self._metrics.last_attempted_algorithm = localization.attempted_algorithm or localization_method
        if localization.position_covariance_m2 is None:
            self._metrics.localization_covariance_missing_count += 1
        if localization.range_observability is not None and localization.range_observability < 0.10:
            self._metrics.localization_range_observability_low_count += 1
        self._record_range_projection_metrics(localization.range_projection_mode)
        if (
            localization.attempted_algorithm
            and localization.resolved_algorithm
            and localization.attempted_algorithm != localization.resolved_algorithm
        ):
            self._metrics.localization_fallback_count += 1
        if localization.wavelength_factor is not None and localization.wavelength_factor < 1.0:
            self._metrics.localization_band_aliased_count += 1
        range_projection_mode = normalize_range_mode(localization.range_projection_mode)
        localization_confidence, localization_range_observability = apply_unobservable_range_haircut(
            mode=range_projection_mode,
            confidence=localization.confidence,
            range_observability=localization.range_observability,
        )
        # Judged on the post-haircut confidence: the haircut is what encodes
        # "range (and possibly bearing) is unobservable" into a single comparable
        # number, so gating before it would let capped solves through.
        quality_reason = self._localization_quality_is_reportable(
            confidence=localization_confidence,
            gdop=localization.gdop,
        )
        if quality_reason is not None:
            self._metrics.localization_rejected_low_quality_count += 1
            self._record_silent_drop(
                stage="localization",
                reason=quality_reason,
                range_projection_mode=range_projection_mode,
                localization_confidence=localization_confidence,
                gdop=localization.gdop,
            )
            return None
        # Cap covariance so unobservable-range / cone solves can't carry km-scale
        # ellipses into tracking. Catches every covariance path (jacobian + cone).
        # The ceiling scales with distance from the contributing sensors so honest
        # uncertainty survives at range while near-field solves stay tight.
        capped_covariance_m2 = self._clamp_localization_covariance(
            localization.position_covariance_m2,
            position_m=localization.position_m,
            contributing_centroid_m=contributing_centroid_m,
            capability_tier=capability_tier,
            range_projection_mode=range_projection_mode,
        )
        return LocalizationBranch(
            localization_position_m=localization.position_m,
            localization_confidence=localization_confidence,
            localization_gdop=localization.gdop,
            localization_position_covariance_m2=capped_covariance_m2,
            localization_range_observability=localization_range_observability,
            localization_residual_rms_seconds=localization.residual_rms_seconds,
            localization_range_projection_mode=range_projection_mode,
            reference_sensor=localization.reference_sensor,
            reference_signal=reference_signal,
            classification_reference_signal=classification_windows.get(
                localization.reference_sensor,
                reference_signal,
            ),
            tdoa_s=localization.tdoa_s,
            localization_method=localization_method,
            capability_tier=capability_tier,
            wavelength_factor=localization.wavelength_factor,
            dominant_frequency_hz=localization.dominant_frequency_hz,
            alias_cutoff_hz=localization.alias_cutoff_hz,
        )

    @staticmethod
    def _merge_source_observation_ids(
        existing_source_observation_ids: list[str],
        new_source_observation_ids: list[str],
    ) -> list[str]:
        return list(dict.fromkeys([*existing_source_observation_ids, *new_source_observation_ids]))

    @staticmethod
    def _classification_features_for_reporting(
        product: LocalizedCandidate,
        *,
        classified,
        reporting_modality: str,
    ) -> dict[str, Any]:
        classification_features = dict(classified.classification.features)
        if reporting_modality != "localized" or product.localization_branch is None:
            return classification_features

        for feature_name, feature_value in (
            ("wavelength_factor", product.localization_branch.wavelength_factor),
            ("dominant_frequency_hz", product.localization_branch.dominant_frequency_hz),
            ("alias_cutoff_hz", product.localization_branch.alias_cutoff_hz),
        ):
            if feature_value is not None:
                classification_features[feature_name] = feature_value
        return classification_features

    async def _assemble_reporting_branch(
        self,
        *,
        product: LocalizedCandidate,
        classified,
        reporting_modality: str,
        localization_position_m: tuple[float, float, float],
        localization_confidence: float,
        localization_gdop: float,
        localization_position_covariance_m2: list[list[float]] | None,
        localization_range_observability: float | None,
        localization_residual_rms_seconds: float | None,
        localization_range_projection_mode: str | None,
        reference_sensor: str,
        reference_signal: np.ndarray,
        tdoa_s: dict[str, float],
        capability_tier: str,
        localization_method: str,
    ) -> DetectionProduct | None:
        if classified.beamforming_error:
            self._metrics.beamforming_failures += 1

        source_node_id = await self.registry.node_id_for_sensor(reference_sensor)
        audio_quality = self._audio_quality_for_detection(product, reference_sensor)
        branch_details = {
            "label": classified.classification.label,
            "confidence": classified.classification.confidence,
            "classification_path": classified.classification_path,
            "capability_tier": capability_tier,
            "event_time_ns": product.candidate.event_time_ns,
            "localization_method": localization_method,
            "localization_confidence": localization_confidence,
            "gdop": localization_gdop,
            "suppressed": False,
        }
        # --- Field Mode W3-entity --- entity-keyed sliding window for its categories.
        decision_is_entity_routed = self.entity_reporting is not None and self.entity_reporting.applies_to(
            classified.label_category
        )
        spatial_display_mode = spatial_display_mode_for_detection(
            reporting_modality=reporting_modality,
            feature_summary={
                "localization_range_projection_mode": localization_range_projection_mode,
                "localization_range_observability": localization_range_observability,
            },
        )
        # Before reporting decides: a merged or suppressed clip can hold a call as well.
        self.coyote_candidates.consider(
            product=product,
            classified=classified,
            reporting_modality=reporting_modality,
            spatial_display_mode=spatial_display_mode,
            position_m=localization_position_m,
            source_node_id=source_node_id,
            audio_quality=audio_quality,
        )
        if decision_is_entity_routed:
            decision = await self.entity_reporting.decide(
                event_time_ns=product.candidate.event_time_ns,
                source_node_id=source_node_id,
                label=classified.classification.label,
                reporting_modality=reporting_modality,
                spatial_display_mode=spatial_display_mode,
                branch_details=branch_details,
                localization_position_m=localization_position_m,
                below_display_threshold=detection_is_below_display_threshold(classified.classification.features),
                # Field Mode S-fixes tracking: covariance-gated / bearing-evidence absorption.
                localization_position_covariance_m2=localization_position_covariance_m2,
                localization_range_projection_mode=localization_range_projection_mode,
            )
        else:
            decision = await self.reporting_policy.decide(
                event_time_ns=product.candidate.event_time_ns,
                source_node_id=source_node_id,
                label=classified.classification.label,
                reporting_modality=reporting_modality,
                branch_details=branch_details,
                source_position_m=product.omni_position_m,
                report_window_bounds_ns=sibling_report_window_bounds_from_features(
                    classified.classification.features
                ),
            )
        # --- end Field Mode W3-entity ---
        classification_tracker_feed = self._classification_tracker_feed(
            product=product,
            classified=classified,
            source_node_id=source_node_id,
            capability_tier=capability_tier,
            reference_sensor=reference_sensor,
            tdoa_s=tdoa_s,
            localization_position_m=localization_position_m,
            localization_position_covariance_m2=localization_position_covariance_m2,
        )
        if decision.action == "suppress":
            await self._label_track_of_unreported_classification(classification_tracker_feed)
            return None
        if decision.action == "enrich_existing":
            existing_detection = DetectionEvent.model_validate(decision.existing_detection)
            existing_feature_summary = dict(existing_detection.feature_summary)
            existing_feature_summary["branch_evidence"] = decision.branch_evidence
            existing_detection.feature_summary = existing_feature_summary
            existing_detection.source_observation_ids = self._merge_source_observation_ids(
                existing_detection.source_observation_ids,
                product.candidate.source_observation_ids,
            )
            await self.storage.update_detection(
                detection=existing_detection,
                snippet_path=existing_detection.snippet_path,
                snippet_expires_ns=None,
                retention_tier=existing_detection.retention_tier.value,
            )
            if decision.entity_id is not None and self.entity_reporting is not None:
                # Field Mode W3-entity: absorbed bout still feeds partial binding.
                absorbed_track = await self.entity_reporting.feed_absorbed_bout_to_tracker(
                    entity_id=decision.entity_id, **classification_tracker_feed
                )
                await self.absorbed_call_rules.submit(
                    product=product,
                    classified=classified,
                    report=existing_detection,
                    entity_id=decision.entity_id,
                    track=absorbed_track,
                    source_node_id=source_node_id,
                    reporting_modality=reporting_modality,
                    spatial_display_mode=spatial_display_mode,
                    position_m=localization_position_m,
                    position_covariance_m2=localization_position_covariance_m2,
                    audio_quality=audio_quality,
                )
            else:
                await self._label_track_of_unreported_classification(classification_tracker_feed)
            return None

        if reporting_modality == "localized" and not decision_is_entity_routed:
            # Feed the pre-render report-window gate. Keyed on the candidate's
            # source node and the *legacy* bucket — exactly the key
            # _should_skip_saturated_report_window reads — not the registry-derived
            # reference-sensor node or the decision's window (an entity decision's
            # sliding window never matches a bucket start). Entity-routed emissions
            # are not counted: duplicates of one bird already end as
            # enrich_existing above, so what reaches here is a distinct entity, and
            # capping those caps distinct birds per node (S gate review).
            # A later IntegrityError on insert still means the window has a
            # detection, so counting here stays semantically correct.
            legacy_report_window_start_ns, _ = self.reporting_policy.report_window_bounds(
                product.candidate.event_time_ns
            )
            self._note_localized_window_emission(
                source_node_id=product.candidate.source_node_id,
                report_window_start_ns=legacy_report_window_start_ns,
            )

        persist_mode = "update" if decision.action == "upgrade_existing" else "insert"
        try:
            classification_features = self._classification_features_for_reporting(
                product,
                classified=classified,
                reporting_modality=reporting_modality,
            )
            assembly = await self._detection_assembler.assemble(
                localization_position_m=localization_position_m,
                localization_confidence=localization_confidence,
                localization_gdop=localization_gdop,
                localization_position_covariance_m2=localization_position_covariance_m2,
                localization_range_observability=localization_range_observability,
                localization_residual_rms_seconds=localization_residual_rms_seconds,
                localization_range_projection_mode=localization_range_projection_mode,
                reference_sensor=reference_sensor,
                tdoa_s=tdoa_s,
                selected_sensor_ids=product.selected_sensor_ids,
                reference_signal=reference_signal,
                capability_tier=capability_tier,
                localization_method=localization_method,
                environment=product.environment,
                classification_label=classified.classification.label,
                classification_confidence=classified.classification.confidence,
                classification_scores=classified.classification.scores,
                classification_features=classification_features,
                classification_path=classified.classification_path,
                omni_confidence=classified.omni_classification.confidence,
                beamformed_classification_confidence=(
                    classified.beamformed_classification.confidence
                    if classified.beamformed_classification is not None
                    else None
                ),
                beamformed_classification_label=(
                    classified.beamformed_classification.label
                    if classified.beamformed_classification is not None
                    else None
                ),
                beamforming_error=classified.beamforming_error,
                classification_signal=classified.classification_signal,
                listening_signal=classified.listening_signal,
                label_category=classified.label_category,
                iff_category=classified.iff_category,
                label_id=classified.label_id,
                report_window_start_ns=decision.report_window_start_ns,
                report_window_end_ns=decision.report_window_end_ns,
                reporting_modality=decision.reporting_modality,
                branch_evidence=decision.branch_evidence,
                event_time_ns=product.candidate.event_time_ns,
                source_type=product.candidate.source_type,
                time_quality=product.candidate.time_quality,
                source_observation_ids=product.candidate.source_observation_ids,
                sample_rate_hz=product.candidate.sample_rate_hz,
                audio_quality=audio_quality,
                existing_detection=decision.existing_detection,
                persist_mode=persist_mode,
                persist_fused_track_position=self._persists_fused_entity_position(classified.label_category),
                tracker=self.tracker,
                storage_batch_ctx=self._storage_batch,
                solve_id=position_observation_solve_id(product),
                position_observations=self._position_observations(),
                bearing_partial_constraints=(
                    product.localization_branch.bearing_partial_constraints
                    if product.localization_branch is not None
                    else None
                ),
            )
        except aiosqlite.IntegrityError as exc:
            # A concurrent worker won the canonical insert for this reporting window.
            if "uq_detections_reporting_window_canonical" in str(exc):
                return None
            raise
        if assembly.suppressed_by_zone:
            self._metrics.detections_suppressed_by_zone += 1
        return DetectionProduct(
            detection=assembly.detection,
            track=assembly.track,
            suppressed_by_zone=assembly.suppressed_by_zone,
            suppression_reasons=assembly.suppression_reasons,
            pipeline_item_id=assembly.detection.id,
            event_time_ns=assembly.detection.timestamp_ns,
            entity_id=decision.entity_id,
            evidence=self.alert_evidence.capture(
                product=product,
                classified=classified,
                reporting_modality=reporting_modality,
                spatial_display_mode=spatial_display_mode,
                position_m=localization_position_m,
                source_node_id=source_node_id,
                audio_quality=audio_quality,
                suppressed_by_zone=assembly.suppressed_by_zone,
            ),
        )

    def _position_observations(self):
        """P5: the pipeline that already applied this solve's position, if any."""
        return classified_solve_resolver(self._localization_seam_collaborators.position_observation_sink)

    async def _release_held_position_without_classification(self, product: LocalizedCandidate) -> None:
        if (position_observations := self._position_observations()) is not None:
            await position_observations.release_held_position_without_classification(
                position_observation_solve_id(product)
            )

    def _classification_tracker_feed(
        self,
        *,
        product: LocalizedCandidate,
        classified,
        source_node_id: str | None,
        capability_tier: str,
        reference_sensor: str,
        tdoa_s: dict[str, float],
        localization_position_m: tuple[float, float, float],
        localization_position_covariance_m2: list[list[float]] | None,
    ) -> dict[str, Any]:
        """``resolve_detection_track`` keywords for a classification no detection carries."""
        return {
            "solve_id": position_observation_solve_id(product),
            "position_observations": self._position_observations(),
            "capability_tier": capability_tier,
            "event_time_ns": product.candidate.event_time_ns,
            "localization_position_m": localization_position_m,
            "localization_position_covariance_m2": localization_position_covariance_m2,
            "classification_label": classified.classification.label,
            "classification_confidence": classified.classification.confidence,
            "classification_scores": classified.classification.scores,
            "classification_features": dict(classified.classification.features),
            "label_category": classified.label_category,
            "iff_category": classified.iff_category,
            "label_id": classified.label_id,
            "selected_sensor_ids": product.selected_sensor_ids,
            "source_node_id": source_node_id,
            "reference_sensor": reference_sensor,
            "tdoa_s": tdoa_s,
            "environment": product.environment,
        }

    async def _label_track_of_unreported_classification(self, classification_tracker_feed: dict[str, Any]) -> None:
        """P5: a classification reporting will not surface (suppressed, merged into an
        existing detection) still labels, or resolves the held fix of, its solve's track."""
        await label_observed_solve_track_without_report(
            tracker=self.tracker, registry=self.registry, **classification_tracker_feed
        )

    def _persists_fused_entity_position(self, label_category: str | None) -> bool:
        """Field Mode S-fixes tracking: entity rows store the fused track position."""
        coordinator = self.entity_reporting
        return (
            coordinator is not None
            and coordinator.applies_to(label_category)
            and coordinator.config.canonical_row_fused_position_enabled
        )

    @staticmethod
    def _audio_quality_for_detection(product: LocalizedCandidate, reference_sensor: str) -> dict[str, Any]:
        stats = product.classification_audio_quality.get(reference_sensor)
        source_window_type = product.classification_audio_quality_source
        if stats is None:
            stats = product.localization_audio_quality.get(reference_sensor)
            source_window_type = "localization_centered"
        if stats is None:
            return {
                "source_window_type": source_window_type,
                "degraded": True,
                "warning": True,
                "coverage_ratio": 0.0,
                "missing_ratio": 1.0,
                "max_gap_seconds": 0.0,
                "sample_count": 0,
                "covered_samples": 0,
                "missing_samples": 0,
            }
        return stats.to_feature_summary(source_window_type=source_window_type)

    # ------------------------------------------------------------------
    # Rules & delivery stage
    # ------------------------------------------------------------------

    async def _process_rules_and_delivery(self, product: DetectionProduct) -> None:
        detection = product.detection
        track = product.track

        if product.suppressed_by_zone:
            self._record_silent_drop(
                stage="rules",
                reason="suppressed_by_zone",
                candidate_id=product.pipeline_item_id,
                event_time_ns=product.event_time_ns,
                source_node_id=detection.source_node_id,
                suppression_reasons=list(product.suppression_reasons or []),
            )
            return

        # --- Field Mode W2-tracker --- a sub-display (two-threshold) result only
        # surfaces through a visible track; alone it feeds track belief silently.
        if track is None and detection_is_below_display_threshold(detection.feature_summary):
            self._record_silent_drop(
                stage="rules",
                reason="below_display_threshold",
                candidate_id=product.pipeline_item_id,
                event_time_ns=product.event_time_ns,
                source_node_id=detection.source_node_id,
            )
            return
        # --- end Field Mode W2-tracker ---

        # Skip broadcasting unknown/0% confidence detections — they provide no
        # actionable information for the operator and clutter the live feed.
        # The DB row is still written so the reporting-window policy can track
        # it and upgrade to a real species label if one arrives later.
        if detection.label == "unknown" and detection.label_confidence == 0.0:
            self._record_silent_drop(
                stage="rules",
                reason="unknown_zero_confidence",
                candidate_id=product.pipeline_item_id,
                event_time_ns=product.event_time_ns,
                source_node_id=detection.source_node_id,
            )
            return

        payload = {
            "event_id": detection.event_id,
            "event_type": "detection",
            "source_type": detection.source_type,
            "node_id": detection.source_node_id,
            "toa_ns": detection.toa_ns,
            "tor_ns": detection.tor_ns,
            "time_quality": detection.time_quality.value,
            "stale_ns": detection.stale_ns,
            "position": {
                "local_m": list(detection.position_m),
                "geo": detection.position_geo.model_dump(mode="json") if detection.position_geo else None,
            },
            "provenance": {
                "source_observation_ids": detection.source_observation_ids,
                "track_id": detection.track_id,
            },
            "type": "detection",
            "detection": detection.model_dump(mode="json"),
            "track": track.model_dump(mode="json") if track is not None else None,
            "server_time_ns": time.time_ns(),
        }
        await self.live_callback(payload)
        self._metrics.detections_emitted += 1
        self._metrics.last_detection_emission_ns = time.time_ns()
        self._detection_progress.detection_emitted(now_ns=time.monotonic_ns())
        self._realtime_tracker.record_completed(
            event_time_ns=product.event_time_ns, source=product.delay_source
        )

        # --- Field Mode W3-entity --- each rule fires once per entity (grace-aware).
        if self.entity_reporting is not None and self.entity_reporting.applies_to(detection.label_category):
            await self.entity_reporting.on_detection_surfaced(
                detection=detection, track=track, entity_id=product.entity_id, evidence=product.evidence
            )
            return
        # --- end Field Mode W3-entity ---
        await self._evaluate_and_dispatch_rules(detection, track, evidence=product.evidence)

    async def _evaluate_and_dispatch_rules(
        self,
        detection: DetectionEvent,
        track: TrackState | None,
        used_up_rule_ids: set[str] | None = None,
        evidence: HeardCallEvidence | None = None,
    ) -> None:
        """``used_up_rule_ids``: rules already done with this detection's entity; None = no entity.

        ``evidence`` is the evaluated call's own, whatever the detection's row holds by now.
        """
        if used_up_rule_ids is None:
            used_up_rule_ids = set()
        evaluations = await self.rules_engine.evaluate(
            detection=detection, track=track, used_up_rule_ids=frozenset(used_up_rule_ids)
        )
        # Marked before the first dispatch: a slow or failing action must not
        # leave a rule open for the entity's next call.
        evaluations = [item for item in evaluations if item.uses_up_rule and item.rule_id not in used_up_rule_ids]
        used_up_rule_ids.update(item.rule_id for item in evaluations)
        dispatch_errors: list[Exception] = []
        alert_ids: list[str] = []
        for evaluation in evaluations:
            if not evaluation.matched:
                continue
            for descriptor in evaluation.descriptors:
                try:
                    await self._dispatch_rule_action(
                        descriptor=descriptor,
                        rule_id=evaluation.rule_id,
                        detection=detection,
                        track=track,
                        evidence=evidence,
                        raised_alert_ids=alert_ids,
                    )
                except Exception as exc:  # noqa: BLE001 - raised below; the other marked rules get no second chance
                    logger.exception("alert rule %s failed to dispatch", evaluation.rule_id)
                    dispatch_errors.append(exc)
        if evidence is not None:
            await self.alert_evidence.save_for_alerts(evidence, alert_ids=alert_ids, detection_id=detection.id)
        if dispatch_errors:
            raise dispatch_errors[0]

    def _suppressed_by_loaded_zones(self, detection: DetectionEvent) -> bool:
        suppressed, _reasons = self.zone_matcher.loaded_detection_policies(
            zone_ids=detection.zone_ids, label=detection.label, label_category=detection.label_category
        )
        return suppressed

    async def _dispatch_rule_action(
        self,
        *,
        descriptor: ActionDescriptor,
        rule_id: str,
        detection: DetectionEvent | None,
        track: TrackState | None,
        evidence: HeardCallEvidence | None = None,
        raised_alert_ids: list[str] | None = None,
    ) -> None:
        """``raised_alert_ids`` gets the new alert's id even if its action then fails."""
        timestamp_ns = time.time_ns()
        payload = {
            "action_type": descriptor.action_type,
            "destination": descriptor.destination,
            "priority": descriptor.priority,
            "payload": descriptor.payload,
        }
        if evidence is not None:
            payload[EVIDENCE_PAYLOAD_KEY] = evidence.snapshot
        alert_id = await self.storage.insert_alert(
            timestamp_ns=timestamp_ns,
            rule_id=rule_id,
            detection_id=detection.id if detection else None,
            track_id=track.id if track else None,
            destination=descriptor.destination,
            priority=descriptor.priority,
            status=AlertStatus.SENT.value,
            payload=payload,
            evidence_status=self.alert_evidence.initial_status(evidence) if evidence is not None else None,
        )
        if raised_alert_ids is not None:
            raised_alert_ids.append(alert_id)
        handler = self._action_handlers.get(descriptor.destination, self._action_without_sender)
        status = AlertStatus.SENT.value
        patch: dict[str, Any] = {}
        try:
            result = await handler.handle(
                descriptor,
                detection=detection,
                track=track,
                alert_id=alert_id,
                rule_id=rule_id,
            )
            patch = result if isinstance(result, dict) else {}
            delivered = bool(patch.get("delivered", True))
            # "skipped": the handler chose not to act, and nobody has to do anything about it.
            if not delivered and not patch.get("skipped", False):
                status = AlertStatus.ACTION_FAILED.value
        except Exception as exc:  # pragma: no cover - resilience path
            status = AlertStatus.ACTION_FAILED.value
            patch = {"error": f"{type(exc).__name__}: {exc}"}
        await self.storage.update_alert_status(
            alert_id=alert_id,
            status=status,
            # The alert was visible while the handler ran, so a person may have answered it.
            only_if_status=AlertStatus.SENT.value,
            updated_ns=time.time_ns(),
            payload_patch=patch,
        )

    async def _on_transcript(self, record: TranscriptRecord) -> None:
        payload = {
            "type": "transcript",
            "event_type": "transcript",
            "transcript": record.model_dump(mode="json"),
            "server_time_ns": time.time_ns(),
        }
        await self.live_callback(payload)

        evaluations = await self.rules_engine.evaluate_transcript(record)
        for evaluation in evaluations:
            if not evaluation.matched:
                continue
            for descriptor in evaluation.descriptors:
                await self._dispatch_rule_action(
                    descriptor=descriptor,
                    rule_id=evaluation.rule_id,
                    detection=None,
                    track=None,
                )

    async def _maybe_trigger_speech_capture(
        self,
        *,
        node_id: str,
        sensor_id: str,
        event_time_ns: int,
        scores: dict[str, float],
    ) -> None:
        speech_confidence = scores.get("Speech")
        if speech_confidence is None:
            return
        await self.speech_pipeline.maybe_trigger(
            node_id=node_id,
            sensor_id=sensor_id,
            event_time_ns=event_time_ns,
            speech_confidence=float(speech_confidence),
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _record_beamform_failure(self, error: str) -> None:
        self._metrics.beamform_failures += 1

    def _create_beamformer(self) -> Beamformer | None:
        """Create the classification beamformer with recall-biased settings.

        Uses the ``create_beamformer`` factory from the beamforming module,
        applying ``classifier_diagonal_loading_scale`` so that MVDR widens
        its main lobe for higher recall — preferable when the output feeds
        a classifier that benefits from capturing more target energy.
        """
        if not self.settings.beamformed_classification_enabled:
            return None
        if self.settings.beamformer_type == "band_split_das":
            from minimappr.core.beamforming import BandSplitDasRenderer, BandSplitRenderConfig

            return BandSplitDasRenderer(
                config=BandSplitRenderConfig(
                    highpass_hz=self.settings.beamform_render_highpass_hz,
                    low_crossover_width_hz=self.settings.beamform_low_crossover_width_hz,
                    high_crossover_width_min_hz=self.settings.beamform_high_crossover_width_min_hz,
                    high_crossover_width_fraction=self.settings.beamform_high_crossover_width_fraction,
                    high_band_reference_mic_enabled=self.settings.classifier_render_high_band_reference_mic_enabled,
                )
            )
        return create_beamformer(
            beamformer_type=self.settings.beamformer_type,
            diagonal_loading=self.settings.mvdr_diagonal_loading,
            classifier_diagonal_loading_scale=self.localization_config.classifier_diagonal_loading_scale,
        )

    def _build_classification_chunking_policy(self) -> ClassificationChunkingPolicy | None:
        if not self.fusion_config.birdnet_chunked_dispatch_enabled:
            return None
        if not self.settings.birdnet_enabled:
            return None
        stride_seconds = max(
            self.localization_config.localization_window_seconds,
            self.localization_config.classification_window_seconds - self.fusion_config.birdnet_chunk_overlap_seconds,
        )
        return ClassificationChunkingPolicy(
            stride_seconds=stride_seconds,
            max_retries_per_chunk=self.fusion_config.birdnet_chunk_max_retries_per_chunk,
            min_retry_progress_seconds=self.fusion_config.birdnet_chunk_min_retry_progress_seconds,
        )

    def _should_suppress_chunked_classification(self, product: LocalizedCandidate) -> bool:
        if self._classification_chunking_policy is None or product.carries_authoritative_classification:
            return False
        return not self._classification_chunking_policy.should_dispatch(
            source_node_id=product.candidate.source_node_id,
            event_time_ns=product.candidate.event_time_ns,
        )

    async def _admit_cross_node_sensors(
        self,
        *,
        selected_ids: list[str],
        energies: dict[str, float],
        cross_node_untrusted_sensor_ids: frozenset[str] = frozenset(),
    ) -> list[str]:
        """Admit other nodes' sensors past the top-N energy selection (Phase 5).

        Energy selection pins to the loudest sensors — in practice one node's
        mics (the 2026-08-01 live box: 18991 single-node 2D solves, 0 cross-node
        pairs measured). When enabled and the selection is single-node, sensors
        from OTHER nodes are admitted if they clear a relative energy floor, so
        the solve can span nodes. Clock class never blocks admission: a weak
        clock's pairs are down-weighted in the solve instead (P9), except a
        clock untrusted for cross-node timing, whose cross-node pairs are all
        refused: such sensors are never admitted, and nothing is admitted to a
        selection on such a node. Default off.
        """
        cfg = self.localization_config
        if not getattr(cfg, "localization_cross_node_admission_enabled", False):
            return selected_ids
        if not selected_ids:
            return selected_ids
        node_ids_by_sensor = await self.registry.sensor_node_ids(sorted(energies))
        selected_nodes = {
            node_ids_by_sensor.get(sensor_id)
            for sensor_id in selected_ids
            if node_ids_by_sensor.get(sensor_id) is not None
        }
        if len(selected_nodes) != 1:
            # Already multi-node (or node-less stubs): nothing to admit.
            return selected_ids
        if cross_node_untrusted_sensor_ids.intersection(selected_ids):
            return selected_ids
        max_selected_energy = max(energies[sensor_id] for sensor_id in selected_ids)
        energy_floor = (
            cfg.localization_cross_node_relative_energy_floor * max_selected_energy
        )
        admissible = sorted(
            (
                (energies[sensor_id], sensor_id)
                for sensor_id in energies
                if sensor_id not in selected_ids
                and sensor_id not in cross_node_untrusted_sensor_ids
                and node_ids_by_sensor.get(sensor_id) is not None
                and node_ids_by_sensor[sensor_id] not in selected_nodes
                and energies[sensor_id] >= energy_floor
            ),
            reverse=True,
        )
        extra = [
            sensor_id
            for _, sensor_id in admissible[
                : max(0, int(cfg.localization_cross_node_max_extra_sensors))
            ]
        ]
        if not extra:
            return selected_ids
        self._metrics.localization_cross_node_admitted_sensor_count += len(extra)
        return [*selected_ids, *extra]

    def _record_cross_node_pair_stats(self, localization) -> None:
        """Fold a solve's pair stats into FusionMetrics: cross-node counters
        (None fields: the solve path measures no pairs) and the intra-array
        polarity checks."""
        polarity_checks = getattr(localization, "intra_array_polarity_checks", None)
        if polarity_checks:
            monitor = self._sensor_polarity_monitor
            registry = getattr(self, "registry", None)
            monitor.record(
                polarity_checks,
                operator_flipped=registry.sensor_flipped_by_operator if registry is not None else None,
            )
            self._metrics.localization_polarity_decisive_pair_count = monitor.decisive_pair_count
            self._metrics.localization_polarity_inverted_pair_count = monitor.inverted_pair_count
            self._metrics.sensors_suspected_inverted_polarity = monitor.suspected_inverted_sensors()
        measured = getattr(localization, "cross_node_pairs_measured", None)
        if measured is not None:
            self._metrics.localization_cross_node_pairs_measured_count += int(measured)
            self._metrics.last_cross_node_pair_count = int(measured)
        untrusted_clock_excluded = getattr(localization, "cross_node_pairs_untrusted_clock_excluded", None)
        if untrusted_clock_excluded is not None:
            self._metrics.localization_cross_node_pairs_untrusted_clock_excluded_count += int(untrusted_clock_excluded)
        residual_gated_excluded = getattr(localization, "cross_node_pairs_residual_gated_excluded", None)
        if residual_gated_excluded is not None:
            self._metrics.localization_cross_node_pairs_residual_gated_excluded_count += int(residual_gated_excluded)
        self._metrics.localization_pairs_coverage_excluded_count += int(
            getattr(localization, "pairs_coverage_excluded", None) or 0
        )
        self._metrics.localization_pairs_coverage_downweighted_count += int(
            getattr(localization, "pairs_coverage_downweighted", None) or 0
        )

    def _should_skip_saturated_report_window(self, product: LocalizedCandidate) -> bool:
        """Pre-render report-window gate (cap = 0 disables).

        ``ReportingFusionPolicy.decide`` dedupes per (node, label, window) — but
        only AFTER the beamform render + classifier inference have been paid
        for. The label isn't knowable pre-render, so this gate is coarser: once
        a (node, window) has emitted ``cap`` localized detections, further
        localized candidates in that window are skipped outright. Omni-lane
        emissions never count toward the cap, so the omni→localized
        ``upgrade_existing`` path stays reachable. What the gate costs is the
        (cap+1)-th *distinct label* in one node+window.
        """
        cap = self.fusion_config.report_window_localized_emission_cap
        if cap <= 0:
            return False
        # A Rust render (a P7 render queued here) was never subject to the cap.
        if product.deferred_classification is not None:
            return False
        # Only candidates that would classify on the localized branch are gated;
        # everything else (omni fallback) is the reporting policy's business.
        if product.localization_branch is None:
            return False
        # Field Mode S gate: onset-SRP products are one per accepted cluster (a
        # distinct bird; the stage's consumed-onset memory stops re-surfacing), so
        # the cap's "one trigger, many candidates" premise does not hold. Capping
        # them skipped real birds before classification (12-37 per replay on the
        # four-bird fixture scene), and in entity mode the cap is also keyed on
        # legacy buckets that wildlife emissions are never noted under.
        if product.localization_branch.localization_method == ONSET_SRP_LOCALIZATION_METHOD:
            return False
        window_start_ns, _ = self.reporting_policy.report_window_bounds(
            product.candidate.event_time_ns
        )
        key = (product.candidate.source_node_id, window_start_ns)
        return self._localized_window_emissions.get(key, 0) >= cap

    def _note_localized_window_emission(
        self,
        *,
        source_node_id: str | None,
        report_window_start_ns: int,
    ) -> None:
        key = (source_node_id, report_window_start_ns)
        self._localized_window_emissions[key] = self._localized_window_emissions.get(key, 0) + 1
        # Opportunistic prune: drop windows more than ~10 reporting windows old
        # so the dict stays at a few windows × node count.
        horizon_ns = report_window_start_ns - 10 * self.reporting_policy.reporting_window_ns
        if len(self._localized_window_emissions) > 64:
            self._localized_window_emissions = {
                k: v for k, v in self._localized_window_emissions.items() if k[1] >= horizon_ns
            }

    @staticmethod
    def _detection_products_had_backend_failure(detection_products: list[DetectionProduct]) -> bool:
        return bool(detection_products) and all(
            product.detection.feature_summary.get("reason") == "classification_error"
            for product in detection_products
        )

    def _record_chunk_dispatch_outcome(
        self,
        *,
        product: LocalizedCandidate,
        detection_products: list[DetectionProduct],
        classification_failed: bool,
    ) -> None:
        if self._classification_chunking_policy is None:
            return
        produced_actionable_detection = any(
            detection_product.detection.label != "unknown"
            and detection_product.detection.label_confidence > 0.0
            # A label recovered from an abstaining member's sub-threshold
            # ranking is a description, not a positive identification. Counting
            # it as actionable would cancel the chunked re-dispatch that exists
            # to find the real species.
            and not detection_product.detection.feature_summary.get(
                "abstention_recovered_from"
            )
            for detection_product in detection_products
        )
        self._classification_chunking_policy.record_dispatch_outcome(
            source_node_id=product.candidate.source_node_id,
            event_time_ns=product.candidate.event_time_ns,
            produced_actionable_detection=produced_actionable_detection,
            allow_retry_for_non_actionable=(
                not classification_failed
                or self.fusion_config.birdnet_chunk_retry_on_classifier_error
            ),
        )

    def _current_localizer_name(self) -> str:
        getter = getattr(self.localizer, "last_algorithm_name", None)
        if callable(getter):
            try:
                value = getter()
            except Exception:  # pragma: no cover - resilience path
                value = None
            if isinstance(value, str) and value:
                return value
        return type(self.localizer).__name__

    async def _refresh_taxonomy(self, now_ns: int | None = None, force: bool = False) -> None:
        now = now_ns if now_ns is not None else time.time_ns()
        refresh_interval_ns = int(self.fusion_config.taxonomy_refresh_interval_seconds * 1_000_000_000)
        if not force and now - self._taxonomy_refresh_ns < refresh_interval_ns:
            return
        rows = await self.storage.list_labels()
        if hasattr(self.taxonomy_provider, "merge_labels"):
            self.taxonomy_provider.merge_labels(rows)
        self._taxonomy_refresh_ns = now

    def _record_ingest_result_metrics(self, request: IngestFrameRequest, result: Any) -> None:
        self._metrics.frames_accepted += 1
        if result.environment_counts is not None:
            self._metrics.environment_samples_ingested += result.environment_counts.ingested
            self._metrics.environment_samples_persisted += result.environment_counts.persisted
        if result.sequence_gap_count > 0:
            self._metrics.frame_sequence_gaps += result.sequence_gap_count

        per_node_metrics = self._per_node_frame_metrics.setdefault(
            request.node.id,
            {"frames_accepted": 0, "frame_gaps": 0, "last_frame_ns": 0},
        )
        per_node_metrics["frames_accepted"] += 1
        per_node_metrics["last_frame_ns"] = max(
            per_node_metrics["last_frame_ns"],
            request.frame.start_time_ns,
        )
        if result.sequence_gap_count > 0:
            per_node_metrics["frame_gaps"] += result.sequence_gap_count

        result.response.queue_depth = self._localization_queue.qsize()

    async def _queue_trigger_candidate(self, request: IngestFrameRequest, result: Any) -> None:
        if not result.triggered:
            return

        enqueued_ns = time.time_ns()
        candidate = EventCandidate(
            id=f"evt-{next(self._candidate_counter):08d}",
            source_node_id=request.node.id,
            event_time_ns=result.event_time_ns,
            sample_rate_hz=result.sample_rate_hz,
            source_type=result.source_type,
            time_quality=result.time_quality,
            source_observation_ids=result.observation_ids or [],
            enqueued_ns=enqueued_ns,
            attempt_kind=result.attempt_kind,
            detector_family_opening=result.detector_family_opening,
            wide_array_solve_window=result.wide_array_solve_window,
            window_ends_with_trigger_frame=result.detector_family_opening is None,
        )
        if await self._enqueue_stage(self._localization_queue, candidate):
            if result.trigger is not None:
                self._ingest_processor.confirm_trigger(result.trigger)
            if result.detector_family_opening is not None:
                self._ingest_processor.confirm_detector_family_opening(result.detector_family_opening)
            self._metrics.triggers_enqueued += 1
            self._metrics.last_trigger_enqueue_ns = enqueued_ns
            result.response.queued_event_id = candidate.id
            return

        # Queue full — report as not triggered to the caller.
        result.response.triggered = False
        self._metrics.triggers_dropped_queue_full += 1

    def _record_stage_enqueue(
        self,
        *,
        stage_name: str,
        item_id: str,
        event_time_ns: int,
    ) -> None:
        self._realtime_tracker.mark_enqueued(
            stage_name=stage_name,
            item_id=item_id,
            event_time_ns=event_time_ns,
        )

    def _classification_priority_key(self, product: LocalizedCandidate) -> tuple[int, int]:
        return priority_key(
            significance=product.classification_significance,
            event_time_ns=product.candidate.event_time_ns,
            buckets=self._classification_priority_buckets,
        )

    async def _refresh_priority_track_positions(self) -> list[tuple[float, float, float]]:
        """TTL-cached active-track positions for the track-affinity term.

        Snapshotting the TrackManager takes its lock, so doing it per enqueue
        would put the classification producer in contention with the tracker on
        exactly the busy path this feature exists to protect.
        """
        now_s = time.monotonic()
        if (
            now_s - self._priority_track_positions_refreshed_s
            < self._classification_priority_track_cache_seconds
        ):
            return self._priority_track_positions_m
        try:
            tracks = await self.tracker.snapshot()
        except Exception:  # pragma: no cover - scoring must never break ingest
            return self._priority_track_positions_m
        self._priority_track_positions_m = [
            (float(t.position_m[0]), float(t.position_m[1]), float(t.position_m[2]))
            for t in tracks
            if t.position_m is not None and len(t.position_m) >= 3
        ]
        self._priority_track_positions_refreshed_s = now_s
        return self._priority_track_positions_m

    async def _score_classification_significance(self, product: LocalizedCandidate) -> float:
        branch = product.localization_branch
        signal = product.omni_classification_reference_signal
        signal_rms: float | None = None
        if signal is not None and getattr(signal, "size", 0) > 0:
            signal_rms = rms(np.asarray(signal, dtype=np.float32))
        audio_degraded = any(
            stats.degraded for stats in product.classification_audio_quality.values()
        )
        return score_significance(
            localization_confidence=(None if branch is None else branch.localization_confidence),
            capability_tier=(None if branch is None else branch.capability_tier),
            sensor_count=len(product.selected_sensor_ids),
            signal_rms=signal_rms,
            trigger_rms=self.localization_config.trigger_rms,
            position_m=(None if branch is None else branch.localization_position_m),
            track_positions_m=await self._refresh_priority_track_positions(),
            track_radius_m=self._classification_priority_track_radius_m,
            audio_degraded=audio_degraded,
            weights=self._classification_priority_weights,
        )

    def _record_stage_backpressure_drop(
        self,
        *,
        event_time_ns: int,
        item_id: str,
        queue: asyncio.Queue,
        stage_name: str,
    ) -> None:
        self._metrics.stage_drops_backpressure += 1
        now_s = time.monotonic()
        last_logged_s = self._backpressure_warning_last_logged_s.get(stage_name, 0.0)
        if now_s - last_logged_s >= self._backpressure_warning_interval_seconds:
            self._backpressure_warning_last_logged_s[stage_name] = now_s
            logger.warning(
                "Dropping pipeline item due to fusion backpressure",
                extra={
                    "stage_name": stage_name,
                    "item_id": item_id,
                    "event_time_ns": event_time_ns,
                    "queue_size": queue.qsize(),
                    "queue_maxsize": queue.maxsize,
                },
            )

    _DROP_REASON_COUNTER_FIELDS: dict[str, str] = {
        "localization": "localization_drops_by_reason",
        "classification": "classification_drops_by_reason",
        "rules": "rules_drops_by_reason",
    }

    def _record_silent_drop(
        self,
        *,
        stage: str,
        reason: str,
        candidate_id: str | None = None,
        event_time_ns: int | None = None,
        **extras: Any,
    ) -> None:
        """Count a silent stage drop, and log it: ordinary ones as periodic counts, others rate-limited.

        A "silent drop" is a stage exit that produces no downstream item but is
        not a timeout or raised exception — historically these were invisible
        and produced a hung-pipeline symptom with no diagnosable signal.
        """
        field_name = self._DROP_REASON_COUNTER_FIELDS.get(stage)
        if field_name is None:
            return
        counters: dict[str, int] = getattr(self._metrics, field_name)
        counters[reason] = counters.get(reason, 0) + 1
        self._detection_progress.note_drop(stage_name=stage, reason=reason, item_id=candidate_id)
        if reason in ORDINARY_DROP_REASONS and not self._ordinary_drop_summary.count(stage, reason):
            return

        rate_key = (stage, reason)
        now_s = time.monotonic()
        # Absent means "never logged" — a 0.0 default would instead compare
        # against the monotonic epoch, so on a host whose uptime is still below
        # the throttle interval the *first* occurrence is silently swallowed.
        last_logged_s = self._drop_warning_last_logged_s.get(rate_key)
        if last_logged_s is not None and now_s - last_logged_s < self._drop_warning_interval_seconds:
            return
        self._drop_warning_last_logged_s[rate_key] = now_s
        log_extra: dict[str, Any] = {
            "stage_name": stage,
            "drop_reason": reason,
            "candidate_id": candidate_id,
            "event_time_ns": event_time_ns,
            "drop_count_for_reason": counters[reason],
        }
        log_extra.update(extras)
        logger.warning("Silent pipeline drop", extra=log_extra)

    _EXCEPTION_COUNTER_FIELDS: dict[str, str] = {
        "localization": "localization_exceptions_by_type",
        "classification": "classification_exceptions_by_type",
        "rules": "rules_exceptions_by_type",
    }

    def _record_worker_exception(
        self,
        *,
        stage: str,
        exc: BaseException,
        **extras: Any,
    ) -> None:
        """Count and rate-limit-log an unexpected worker exception.

        Mirrors the _record_silent_drop throttling pattern: same 10s interval,
        same throttle dict, keyed by (\"exception\", stage, exc_type) so a
        persistent bug floods neither logs nor the counter dict.
        """
        field_name = self._EXCEPTION_COUNTER_FIELDS.get(stage)
        if field_name is None:
            return
        counters: dict[str, int] = getattr(self._metrics, field_name)
        exc_type = type(exc).__name__
        counters[exc_type] = counters.get(exc_type, 0) + 1

        rate_key = ("exception", stage, exc_type)
        now_s = time.monotonic()
        # See _record_silent_drop: absent must mean "never logged", not t=0.
        last_logged_s = self._drop_warning_last_logged_s.get(rate_key)
        if last_logged_s is not None and now_s - last_logged_s < self._drop_warning_interval_seconds:
            return
        self._drop_warning_last_logged_s[rate_key] = now_s
        logger.warning(
            "Fusion worker exception",
            extra={
                "stage_name": stage,
                "exception_type": exc_type,
                "exception_message": str(exc),
                "count_for_type": counters[exc_type],
                **extras,
            },
            exc_info=exc,
        )

    async def _enqueue_stage(self, queue: asyncio.Queue, item: Any) -> bool:
        tracker_stage_name = self._queue_stage_name(queue)
        tracker_item_id = self._stage_item_id(item)
        tracker_event_time_ns = self._stage_item_event_time_ns(item)
        if self.fusion_config.offline_replay_mode or not self.fusion_config.drop_on_backpressure:
            await queue.put(item)
            self._record_stage_enqueue(
                stage_name=tracker_stage_name,
                item_id=tracker_item_id,
                event_time_ns=tracker_event_time_ns,
            )
            return True
        try:
            queue.put_nowait(item)
            self._record_stage_enqueue(
                stage_name=tracker_stage_name,
                item_id=tracker_item_id,
                event_time_ns=tracker_event_time_ns,
            )
            return True
        except asyncio.QueueFull:
            pass

        # Queue full. Shedding the *arriving* item keeps the oldest work and
        # permanently pins the stage at max-depth staleness: it then only ever
        # processes audio from `depth / throughput` ago, and every fresh event is
        # rejected. Evicting the head instead bounds latency and keeps the
        # freshest audio flowing, which is what an operator actually wants.
        # On a priority queue the head is the *best* item, so eviction there
        # sheds the tail instead (see _evict_oldest_queued).
        if self.fusion_config.backpressure_drop_policy == "oldest":
            evicted = self._evict_oldest_queued(queue=queue, stage_name=tracker_stage_name)
            if evicted is not None:
                try:
                    queue.put_nowait(item)
                except asyncio.QueueFull:
                    # A concurrent producer refilled the slot. Shed the arriving
                    # item rather than loop; the next enqueue will evict again.
                    self._record_stage_backpressure_drop(
                        event_time_ns=tracker_event_time_ns,
                        item_id=tracker_item_id,
                        queue=queue,
                        stage_name=tracker_stage_name,
                    )
                    return False
                self._record_stage_enqueue(
                    stage_name=tracker_stage_name,
                    item_id=tracker_item_id,
                    event_time_ns=tracker_event_time_ns,
                )
                return True

        self._record_stage_backpressure_drop(
            event_time_ns=tracker_event_time_ns,
            item_id=tracker_item_id,
            queue=queue,
            stage_name=tracker_stage_name,
        )
        return False

    def _evict_oldest_queued(self, *, queue: asyncio.Queue, stage_name: str) -> Any | None:
        """Remove and account for one item from a full stage queue.

        FIFO stages shed the head — the stalest work. A priority stage sheds its
        least significant item instead, because its head is the item admission
        control just ranked most worth doing.

        The evicted item is retired through the same drop accounting as a
        rejected arrival, and must also be removed from the realtime tracker —
        otherwise it stays in ``queued_event_times_ns`` forever and reports an
        ever-growing lag for work that no longer exists.
        """
        if isinstance(queue, PriorityStageQueue):
            evicted = queue.evict_least_significant()
            if evicted is None:
                # Empty, or only the shutdown sentinel remains (never dropped,
                # or the worker would never exit).
                return None
            queue.task_done()
        else:
            try:
                evicted = queue.get_nowait()
            except asyncio.QueueEmpty:
                return None
            # Balance the get_nowait() so queue.join() cannot deadlock on shutdown.
            queue.task_done()
            if evicted is None:
                # A shutdown sentinel: never drop it, or the worker never exits.
                # Put it back and let the arriving item be shed instead.
                queue.put_nowait(evicted)
                return None
        evicted_id = self._stage_item_id(evicted)
        self._record_stage_backpressure_drop(
            event_time_ns=self._stage_item_event_time_ns(evicted),
            item_id=evicted_id,
            queue=queue,
            stage_name=stage_name,
        )
        self._realtime_tracker.mark_dropped(stage_name=stage_name, item_id=evicted_id)
        if isinstance(evicted, LocalizedCandidate) and (position_observations := self._position_observations()):
            # Its classification will never run: a held fix goes on geometry-only.
            position_observations.schedule_held_position_release(position_observation_solve_id(evicted))
        return evicted

    def _queue_stage_name(self, queue: asyncio.Queue) -> str:
        stage_map: dict[asyncio.Queue, str] = {
            self._localization_queue: "localization",
            self._classification_queue: "classification",
            self._rules_queue: "rules",
        }
        return stage_map[queue]

    @staticmethod
    def _stage_item_id(item: Any) -> str:
        if isinstance(item, EventCandidate):
            return item.id
        if isinstance(item, LocalizedCandidate):
            return item.candidate.id
        if isinstance(item, DetectionProduct):
            return item.pipeline_item_id
        raise TypeError(f"Unsupported pipeline item type: {type(item).__name__}")

    @staticmethod
    def _stage_item_event_time_ns(item: Any) -> int:
        if isinstance(item, EventCandidate):
            return item.event_time_ns
        if isinstance(item, LocalizedCandidate):
            return item.candidate.event_time_ns
        if isinstance(item, DetectionProduct):
            return item.event_time_ns
        raise TypeError(f"Unsupported pipeline item type: {type(item).__name__}")

    @asynccontextmanager
    async def _storage_batch(self):
        begin_batch = getattr(self.storage, "begin_batch", None)
        if callable(begin_batch):
            async with begin_batch():
                yield
            return
        yield

    @staticmethod
    def _sensor_centroid(
        selected_positions: dict[str, np.ndarray],
    ) -> tuple[float, float, float] | None:
        if not selected_positions:
            return None
        stacked = np.stack([np.asarray(pos, dtype=np.float64) for pos in selected_positions.values()], axis=0)
        centroid = np.mean(stacked, axis=0)
        return (float(centroid[0]), float(centroid[1]), float(centroid[2]))
