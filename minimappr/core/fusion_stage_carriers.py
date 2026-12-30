"""Data carriers passed between FusionNode pipeline stages.

Kept apart from ``fusion_node.py`` so stage collaborators (for example
``localized_render_handoff.py``) can build them without importing the
coordinator, which imports those collaborators.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from minimappr.core.audio_buffer import AudioCoverageStats
from minimappr.core.pipeline_realtime import DetectionDelaySource
from minimappr.models import DetectionEvent, TimeQuality, TrackState

if TYPE_CHECKING:
    from minimappr.classifiers.score_pooling import ClassifierScorePoolingRequest
    from minimappr.core.ingest_detector_families import DetectorFamilyTriggerOpening
    from minimappr.core.heard_call_evidence import HeardCallEvidence
    from minimappr.core.wide_array_solve_window import WideArraySolveWindow


@dataclass(slots=True)
class EventCandidate:
    id: str
    source_node_id: str
    event_time_ns: int
    sample_rate_hz: int
    source_type: str
    time_quality: TimeQuality
    source_observation_ids: list[str]
    # Wall-clock time the candidate was enqueued onto `_localization_queue`.
    # Used to compute queue-wait latency (mirrors the Rust sidecar's
    # `IngestDiagnostics.record_queue_wait_ms`, see diagnostics.rs) for the
    # `/api/v1/diagnostics/summary` side-by-side comparison.
    enqueued_ns: int = 0
    # Provenance attempt kind of a non-trigger Python-ingest solve (plan 2D:
    # ``continuous_source_cadence``, which may update but never start a track).
    # None: the ingest event trigger fired.
    attempt_kind: str | None = None
    # The detector family that opened this solve (plans 2A/2C/2D): its solve
    # window, event clip and pooling (core/python_ingest_detector_family_solve.py).
    detector_family_opening: "DetectorFamilyTriggerOpening | None" = None
    # A broadband trigger on a wide array (core/wide_array_solve_window.py); None: the global window.
    wide_array_solve_window: "WideArraySolveWindow | None" = None
    # The window around ``event_time_ns`` ends with the frame that triggered, so
    # the sound may start at its very end (core/python_ingest_event_span.py).
    window_ends_with_trigger_frame: bool = False


@dataclass(slots=True)
class LocalizedCandidate:
    candidate: EventCandidate
    localization_branch: LocalizationBranch | None
    selected_sensor_ids: list[str]
    selected_windows: dict[str, np.ndarray]
    selected_positions: dict[str, np.ndarray]
    classification_selected_windows: dict[str, np.ndarray]
    omni_reference_sensor: str
    omni_reference_signal: np.ndarray
    omni_position_m: tuple[float, float, float]
    omni_classification_reference_signal: np.ndarray
    localization_audio_quality: dict[str, AudioCoverageStats]
    classification_audio_quality: dict[str, AudioCoverageStats]
    classification_audio_quality_source: str
    environment: dict[str, Any]
    extra_classification_features: dict[str, Any] = field(default_factory=dict)
    # Admission score in [0,1] computed once at classification-enqueue time (see
    # core/classification_priority.py). Ordering only; never affects inference.
    classification_significance: float = 0.0
    # Field Mode W3-attribution: ClusterAttributionContext from the onset stage (None = no attribution).
    onset_attribution_context: Any = None
    # Closeout B2: parked by window label reconciliation; a sibling or the timeout emits it.
    held_for_window_label_reconciliation: bool = False
    # No render or clip to classify (too few sensors, beamform error): "could not
    # classify", not "classified as nothing", so a held fix applies geometry-only.
    classification_unavailable: bool = False
    # P7: work a classification worker runs instead of the beamformed classification
    # (a point-network Rust render's clip classification, ``localized_render_reporting``);
    # returns the detections to deliver. None for every Python-ingest product.
    deferred_classification: Callable[[], Awaitable[list["DetectionProduct"]]] | None = None
    # A Rust render carrying the sidecar's label: never chunk-suppressed, inline or on a worker.
    carries_authoritative_classification: bool = False
    # Plan 1E/1G: a survey product beside event clips (onset_survey_classification);
    # ranked last by the classification priority queue.
    classification_low_priority_survey: bool = False
    # A detector family's own score pooling for its event clip (plan 2A
    # impulse: max over frames); None = the orchestrator's default request.
    classification_score_pooling_request: "ClassifierScorePoolingRequest | None" = None


@dataclass(slots=True)
class DetectionProduct:
    detection: DetectionEvent
    track: TrackState | None
    suppressed_by_zone: bool
    suppression_reasons: list[str]
    pipeline_item_id: str
    event_time_ns: int
    entity_id: str | None = None  # Field Mode W3-entity
    # This call's own audio and snapshot, for an alert it may raise.
    evidence: "HeardCallEvidence | None" = None
    # Which delay statistic it counts in (core/pipeline_realtime.py).
    delay_source: DetectionDelaySource = DetectionDelaySource.TRIGGER


@dataclass(slots=True)
class LocalizationBranch:
    localization_position_m: tuple[float, float, float]
    localization_confidence: float
    localization_gdop: float
    localization_position_covariance_m2: list[list[float]] | None
    localization_range_observability: float | None
    localization_residual_rms_seconds: float | None
    localization_range_projection_mode: str | None
    reference_sensor: str
    reference_signal: np.ndarray
    classification_reference_signal: np.ndarray
    tdoa_s: dict[str, float]
    localization_method: str
    capability_tier: str
    wavelength_factor: float | None = None
    dominant_frequency_hz: float | None = None
    alias_cutoff_hz: float | None = None
    # Plan 2F: what multi-node bearing evidence still says when it was not a
    # full fix (core/bearing_fusion_partial_constraints.py); None = no bearing
    # fusion ran. Track binding uses it ahead of rebuilding constraints.
    bearing_partial_constraints: list[Any] | None = None
