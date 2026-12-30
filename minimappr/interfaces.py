"""Core interface contracts for pluggable MinimapPR subsystems."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, AsyncContextManager, Mapping, Protocol, runtime_checkable

import numpy as np

from minimappr.cleanup_policy import CleanupPolicy
from minimappr.models import (
    AlertStatus,
    ClassificationResult,
    DetectionEvent,
    EnvironmentSampleIn,
    GeoPoint,
    IngestFrameRequest,
    IngestFrameResponse,
    LabelId,
    LocalizationResult,
    NodeSpec,
    StoreForwardIngestRequest,
    StoreForwardIngestResponse,
    TrackState,
)
from minimappr.core.sound_speed import LEGACY_FIXED_SOUND_SPEED_MPS

if TYPE_CHECKING:
    from minimappr.storage.expired_row_scan import KeptRowScanProgress
    from minimappr.storage.retention_batching import PolicyScanProgress
    from minimappr.api.binary_ingest import BinaryIngestPayload
    from minimappr.api.rust_dsp_manifests import LocalizedClassifierRenderRequest


Vec3Array = np.ndarray


@dataclass(slots=True)
class EnvironmentReading:
    temperature_c: float
    humidity_fraction: float
    pressure_pa: float | None = None
    wind_speed_mps: float | None = None
    wind_dir_deg: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ActionDescriptor:
    action_type: str
    destination: str
    priority: str = "normal"
    payload: dict[str, Any] = field(default_factory=dict)


RULE_COOLDOWN_REASON = "cooldown"
RULE_ALREADY_USED_UP_REASON = "already_used_up"


@dataclass(slots=True)
class RuleEvaluationResult:
    rule_id: str
    matched: bool
    descriptors: list[ActionDescriptor] = field(default_factory=list)
    reason: str | None = None

    @property
    def uses_up_rule(self) -> bool:
        """The rule is done with this animal: it fired, or only its cooldown held it back."""
        return self.matched or self.reason == RULE_COOLDOWN_REASON


@runtime_checkable
class Localizer(Protocol):
    def localize(
        self,
        sensor_positions: dict[str, Vec3Array],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        temperature_c: float,
        humidity_fraction: float,
        sensor_timing_uncertainty_seconds: dict[str, float] | None = None,
        sensor_node_ids: dict[str, str] | None = None,
        sensor_gain_offsets_db: dict[str, float] | None = None,
        cross_node_untrusted_sensor_ids: frozenset[str] | None = None,
        node_position_std_m: dict[str, float] | None = None,
    ) -> LocalizationResult:
        """``node_position_std_m`` (sensor -> its node's stated position error) widens the region.

        The dispatcher does not use a localizer that lacks a parameter it needs for an honest
        region: it solves with ``gcc_phat`` instead.
        """
        ...


@dataclass(frozen=True, slots=True)
class AssociationContext:
    """Non-positional detection context available to an associator.

    Passed only to associators whose ``associate`` signature accepts a fifth
    parameter — 3- and 4-argument custom strategies keep working unchanged.
    ``track_fingerprints`` maps track id -> L2-normalised classifier-score
    fingerprint (see ``TrackManager``); it is read-only for the associator.
    ``gate_widening_m_by_track_id`` adds metres to a track's gate radii (fast
    targets, ``core/track_speed_aware_gate.py``); absent tracks are not widened.
    """

    label: str = "unknown"
    label_category: str = "unknown"
    classifier_scores: dict[str, float] | None = None
    track_fingerprints: Mapping[str, dict[str, float]] = field(default_factory=dict)
    gate_widening_m_by_track_id: Mapping[str, float] = field(default_factory=dict)


@runtime_checkable
class TrackAssociator(Protocol):
    def associate(
        self,
        timestamp_ns: int,
        position_m: tuple[float, float, float],
        existing_tracks: list[TrackState],
        measurement_covariance_m2: list[list[float]] | None = None,
        context: "AssociationContext | None" = None,
    ) -> str | None:
        ...


@runtime_checkable
class TrackFilter(Protocol):
    def predict(self, state: TrackState, dt_s: float) -> TrackState:
        """Return predicted state extrapolated by *dt_s*.

        Non-destructive — internal filter state must not be modified.
        Used by TrackManager for association gating (the predicted
        position is compared against new measurements).
        """
        ...

    def update(
        self,
        state: TrackState,
        measurement_m: tuple[float, float, float],
        dt_s: float,
        measurement_covariance_m2: list[list[float]] | None = None,
    ) -> TrackState:
        """Apply measurement update and return the updated state.

        For filters with internal state (e.g. Kalman), this performs
        the full predict-then-correct cycle.  Returns a TrackState copy
        with updated position, velocity, and covariance fields.
        """
        ...

    def initialize_track(
        self,
        track_id: str,
        position_m: tuple[float, float, float],
    ) -> None:
        """Initialize internal filter state for a newly created track."""
        ...

    def remove_track(self, track_id: str) -> None:
        """Clean up internal filter state for a dropped/reaped track."""
        ...


@runtime_checkable
class StorageBackend(Protocol):
    async def initialize(self) -> None:
        ...

    async def close(self) -> None:
        ...

    async def upsert_node(
        self,
        spec: NodeSpec,
        last_seen_ns: int,
        position_geo: GeoPoint | None = None,
    ) -> None:
        ...

    async def insert_observation(
        self,
        *,
        node_id: str,
        sensor_id: str,
        sensor_type: str,
        source_type: str,
        toa_ns: int,
        tor_ns: int,
        time_quality: str,
        sample_rate_hz: int | None,
        channel_index: int | None,
        frame_sequence: int | None,
        retention_tier: str = "short",
        metadata: dict[str, Any] | None = None,
        event_id: str | None = None,
    ) -> str:
        ...

    async def insert_large_artifact(
        self,
        *,
        artifact_type: str,
        path: str,
        retention_tier: str,
        source_detection_id: str | None,
        source_track_id: str | None,
        created_ns: int,
        expires_ns: int | None,
        metadata: dict[str, Any] | None = None,
        artifact_id: str | None = None,
    ) -> str:
        ...

    async def upsert_label(
        self,
        *,
        name: str,
        category: str,
        source: str,
        parent_label_id: LabelId | None = None,
        external_taxonomy: str | None = None,
        external_label_id: str | None = None,
        created_ns: int,
    ) -> LabelId:
        ...

    async def insert_detection(
        self,
        detection: DetectionEvent,
        snippet_path: str | None,
        snippet_expires_ns: int | None,
        retention_tier: str = "short",
    ) -> None:
        ...

    async def upsert_detection_embedding(
        self,
        *,
        detection_id: str,
        embedding: Any,
        modality: str | None,
        created_ns: int,
    ) -> None:
        ...

    async def update_detection(
        self,
        detection: DetectionEvent,
        snippet_path: str | None,
        snippet_expires_ns: int | None,
        retention_tier: str = "short",
    ) -> bool:
        ...

    async def release_detection_snippet(self, detection_id: str) -> None:
        ...

    async def update_detection_review(
        self,
        *,
        detection_id: str,
        review_state: str,
        review_label_id: LabelId | None,
        review_label: str | None,
        review_label_category: str | None,
        review_notes: str | None,
        promote_to_training: bool,
        training_example_kind: str | None,
        review_updated_ns: int,
    ) -> bool:
        ...

    async def get_training_example(self, detection_id: str) -> dict[str, Any] | None:
        ...

    async def upsert_training_example(
        self,
        *,
        detection_id: str,
        label: str,
        label_category: str,
        example_kind: str,
        audio_path: str,
        manifest_path: str,
        created_ns: int,
        updated_ns: int,
    ) -> None:
        ...

    async def delete_training_example(self, detection_id: str) -> dict[str, Any] | None:
        ...

    async def find_detection_for_reporting_window(
        self,
        *,
        source_node_id: str | None,
        label: str,
        report_window_start_ns: int,
        report_window_end_ns: int,
        any_node: bool = False,
    ) -> dict[str, Any] | None:
        ...

    async def upsert_track(self, track: TrackState) -> None:
        ...

    async def insert_track_update(
        self,
        *,
        track: TrackState,
        timestamp_ns: int,
        event_id: str | None,
        update_type: str,
        detection_id: str | None,
        observation_ids: list[str],
        metadata: dict[str, Any] | None = None,
    ) -> str:
        ...

    async def insert_alert(
        self,
        *,
        timestamp_ns: int,
        rule_id: str | None,
        detection_id: str | None,
        track_id: str | None,
        destination: str,
        priority: str,
        status: str,
        payload: dict[str, Any] | None = None,
        alert_id: str | None = None,
        evidence_status: str | None = None,
    ) -> str:
        ...

    async def update_alert_status(
        self,
        *,
        alert_id: str,
        status: str,
        updated_ns: int,
        payload_patch: dict[str, Any] | None = None,
        only_if_status: str | None = None,
    ) -> bool:
        """``only_if_status`` leaves any other status as it is; the patch still applies."""
        ...

    async def insert_ping(
        self,
        *,
        timestamp_ns: int,
        ping_type: str,
        label: str | None,
        label_id: LabelId | None,
        received_level_db: float | None,
        position_m: tuple[float, float, float] | None,
        position_geo: GeoPoint | None,
        source_detection_id: str | None,
        source_observation_id: str | None,
        source_track_id: str | None,
        retention_tier: str,
        metadata: dict[str, Any] | None = None,
        ping_id: str | None = None,
    ) -> str:
        ...

    async def insert_environment(
        self,
        *,
        node_id: str,
        timestamp_ns: int,
        temperature_c: float | None,
        pressure_pa: float | None,
        humidity_fraction: float | None,
        wind_speed_mps: float | None,
        wind_dir_deg: float | None,
        solar_lux: float | None,
        metadata: dict[str, Any] | None = None,
        environment_id: str | None = None,
    ) -> str:
        ...

    async def list_environment(self, limit: int = 500, node_id: str | None = None) -> list[dict[str, Any]]:
        ...

    async def list_latest_environment_per_node(self, limit: int = 500) -> list[dict[str, Any]]:
        ...

    async def list_labels(self) -> list[dict[str, Any]]:
        ...

    async def get_node_by_id(self, node_id: str) -> dict[str, Any] | None:
        ...

    async def get_detection_by_event_id(self, event_id: str) -> dict[str, Any] | None:
        ...

    # --- Field Mode W3-entity --- canonical-row lookup for entity absorption.
    async def get_detection(self, detection_id: str) -> dict[str, Any] | None:
        ...

    async def list_observations_by_ids(self, observation_ids: list[str]) -> list[dict[str, Any]]:
        ...

    async def list_latest_observation_metadata_per_node(self) -> dict[str, dict[str, Any]]:
        ...

    async def latest_detection_audio_for_track(self, track_id: str) -> tuple[str, str] | None:
        ...

    async def list_track_updates(
        self,
        *,
        track_id: str | None = None,
        detection_id: str | None = None,
        event_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        ...

    async def list_alerts(
        self,
        limit: int = 100,
        *,
        detection_id: str | None = None,
        track_id: str | None = None,
        statuses: Sequence[AlertStatus] | None = None,
    ) -> list[dict[str, Any]]:
        """Newest first. ``statuses`` is applied before ``limit``; None means every status."""
        ...

    async def count_alerts(self, *, statuses: Sequence[AlertStatus]) -> int:
        ...

    async def cleanup_policy_managed_files(
        self,
        *,
        now_ns: int,
        policy: CleanupPolicy,
        dry_run: bool = False,
        progress: PolicyScanProgress | None = None,
    ) -> dict[str, int]:
        ...

    async def cleanup_retention(
        self,
        *,
        now_ns: int,
        tier_ttls_seconds: dict[str, int],
        operational_ttls_seconds: dict[str, int] | None = None,
        policy: CleanupPolicy | None = None,
        kept_row_progress: KeptRowScanProgress | None = None,
        held_back_rows: frozenset[str] = frozenset(),
        dry_run: bool = False,
    ) -> dict[str, Any]:
        ...

    async def run_sqlite_maintenance(self) -> dict[str, int]:
        ...

    def begin_batch(self) -> AsyncContextManager[None]:
        ...


@runtime_checkable
class EnvironmentProvider(Protocol):
    def get_speed_of_sound(self, location_m: tuple[float, float, float] | None = None) -> float:
        ...

    def get_conditions(self, location_m: tuple[float, float, float] | None = None) -> EnvironmentReading:
        ...


@runtime_checkable
class IngestTransport(Protocol):
    async def deliver_frame(self, payload: IngestFrameRequest) -> IngestFrameResponse:
        ...

    async def deliver_store_forward(self, payload: StoreForwardIngestRequest) -> StoreForwardIngestResponse:
        ...

    async def deliver_binary(self, payload: "BinaryIngestPayload") -> StoreForwardIngestResponse:
        ...

    async def deliver_localized_render(self, payload: "LocalizedClassifierRenderRequest") -> None:
        ...

    async def deliver_event_localization(self, payload: "LocalizedClassifierRenderRequest") -> None:
        """An event-only solve (no render, no audio): feeds the tracker only."""
        ...

    async def deliver_node_heartbeat(
        self,
        node: NodeSpec,
        *,
        last_sample_time_ns: int | None = None,
        sample_rate_hz: int | None = None,
        active_sensor_count: int | None = None,
        rms: float | None = None,
    ) -> None:
        ...

    async def deliver_environment_sample(self, *, node_id: str, sample: EnvironmentSampleIn) -> None:
        ...


@runtime_checkable
class AudioPreprocessor(Protocol):
    """``process`` streams contiguous audio of one ``channel_idx`` (stateful
    filters carry memory across calls); ``process_window`` conditions an
    isolated, non-contiguous window from its own first sample (steady-state
    init), never reading or writing stored memory."""

    def process(
        self,
        samples: np.ndarray,
        sample_rate_hz: int,
        *,
        node_id: str | None = None,
        channel_idx: int = 0,
    ) -> np.ndarray:
        ...

    def process_window(
        self,
        samples: np.ndarray,
        sample_rate_hz: int,
        *,
        node_id: str | None = None,
        channel_idx: int = 0,
    ) -> np.ndarray:
        ...


@runtime_checkable
class Beamformer(Protocol):
    def beamform(
        self,
        sensor_positions: dict[str, Vec3Array],
        sensor_windows: dict[str, np.ndarray],
        sample_rate_hz: int,
        steer_position_m: tuple[float, float, float],
        sound_speed_mps: float = LEGACY_FIXED_SOUND_SPEED_MPS,
        frequency_weights: np.ndarray | None = None,
    ) -> np.ndarray:
        ...


@runtime_checkable
class TaxonomyProvider(Protocol):
    def category_for_label(self, label: str) -> str:
        ...

    def iff_for_category(self, category: str) -> str:
        ...


@runtime_checkable
class RuleActionHandler(Protocol):
    async def handle(
        self,
        descriptor: ActionDescriptor,
        *,
        detection: DetectionEvent | None = None,
        track: TrackState | None = None,
        alert_id: str | None = None,
        rule_id: str | None = None,
    ) -> dict[str, Any]:
        """Deliver one rule action.

        ``alert_id``/``rule_id`` identify the alert row ``_dispatch_rule_action``
        inserted just before calling us. Handlers that emit the alert onward need
        them so their payload matches the shape the REST alert list returns —
        without the id, a websocket-delivered alert cannot be correlated with the
        stored row.
        """
        ...


@runtime_checkable
class RuleEngine(Protocol):
    async def evaluate(
        self,
        *,
        detection: DetectionEvent | None = None,
        track: TrackState | None = None,
        used_up_rule_ids: Collection[str] = (),
    ) -> list[RuleEvaluationResult]:
        """``used_up_rule_ids`` are skipped without touching their cooldowns."""
        ...
