"""Ingest processing — PCM decode, preprocessing, buffer insertion, observation
persistence, environment extraction, and trigger evaluation.

Extracted from FusionNode to isolate the ingest-to-trigger path as an
independently testable component.
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Sequence

_logger = logging.getLogger(__name__)

# Log a summary after this many accepted (non-duplicate) frames.
_INGEST_LOG_INTERVAL_FRAMES = 5000
_AUDIO_SUMMARY_PUBLISH_INTERVAL_NS = 500_000_000

import numpy as np

from minimappr.config import FusionConfig, LocalizationConfig
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.audio_loss_events import ObservedFrame
from minimappr.core.audio_outage_recorder import AudioOutageRecorder
from minimappr.core.captured_node_report import CapturedNodeReport, CaptureIngestPath
from minimappr.core.captured_packet_timing import CapturedFrameTiming, reported_clock_holdover
from minimappr.core.cross_node_timing_trust import cross_node_timing_untrusted, node_clock_skew_exceeds_trust
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.ingest_health import IngestHealthClassifier, runner_stats_from_timing_diagnostics
from minimappr.core.ingest_detector_families import DetectorFamilyTriggerOpening, IngestDetectorFamilyDispatcher
from minimappr.core.ingest_detector_family_types import IngestDetectorFamilyFrame
from minimappr.core.ingest_metadata_writer import IngestMetadataWriter
from minimappr.core.ingest_node_state_reset import NodeTriggerStateResetTracker
from minimappr.core.ingest_relative_trigger import (
    NoiseFloorRelativeTrigger,
    broadband_relatively_loud,
    peak_short_block_rms,
)
from minimappr.core.ingest_trigger_funnel_counters import (
    IngestTriggerFunnelCounters,
    TriggerRejectionReason,
    broadband_opened_kind,
    frame_trigger_rejection_reason,
)
from minimappr.core.ingest_same_sound_gate import SameSoundTriggerGate
from minimappr.core.ingest_same_event_gate import IngestTrigger, SameEventTriggerGate, default_same_event_gate
from minimappr.core.live_ingest_state import FrameIdentity, LiveIngestState
from minimappr.core.sensor_level_tracker import (
    FrameChannelLevels,
    SensorLevelTracker,
    measure_frame_channel_levels,
)
from minimappr.core.wide_array_solve_window import WideArraySolveWindow
from minimappr.core.node_boot_session import boot_session_from_node_metadata
from minimappr.core.node_override_application import sensor_polarity_signs_for_frame
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.node_position_estimator import StationaryKdeState, compute_stationary_kde
from minimappr.core.pair_timing_uncertainty import node_clock_evidence_from_frame
from minimappr.core.preprocessing import NodePreprocessorFactory
from minimappr.core.ingest_reported_position_fix import IngestReportedPositionFixStage
from minimappr.core.reported_position_fix import ReportedPositionFix, ReportedPositionFixPolicy
from minimappr.core.site_origin import node_has_trusted_gps_position
from minimappr.core.unusable_packet_time import UnusablePacketTimes
from minimappr.interfaces import AudioPreprocessor, StorageBackend
from minimappr.models import (
    EnvironmentSampleIn,
    GeoPoint,
    IngestFrameRequest,
    IngestFrameResponse,
    NodeSpec,
    TimeQuality,
    sync_grade_from_time_quality,
)
from minimappr.utils.audio import decode_pcm16le_b64, trigger_rms

#: Called with (node_id, geo) for each trusted GPS fix while the site is
#: un-anchored, so the runtime can adopt it as the site origin.
SiteOriginAnchorCallback = Callable[[str, GeoPoint], Awaitable[None]]


# Firmware NodeRunner telemetry counters carried in frame timing_diagnostics.
# Surfaced verbatim on the API so publish-queue/Wi-Fi health can be monitored
# (queue overflows drive server-side frame sequence gaps; the publish-failure
# breakdown distinguishes a saturated link from a slow consumer).
# ---------------------------------------------------------------------------
# Supporting dataclasses
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class EnvironmentCounts:
    ingested: int = 0
    persisted: int = 0


@dataclass(slots=True)
class _NodePositionKalman:
    """Per-node 1-D Kalman state for each ENU axis (x=east, y=north, z=up)."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    px: float = 100.0
    py: float = 100.0
    pz: float = 100.0
    initialized: bool = False


@dataclass(slots=True)
class IngestResult:
    """Result of processing a single ingest frame."""

    response: IngestFrameResponse
    triggered: bool
    event_time_ns: int | None = None
    sample_rate_hz: int | None = None
    source_type: str | None = None
    time_quality: TimeQuality | None = None
    observation_ids: list[str] | None = None
    environment_counts: EnvironmentCounts | None = None
    sequence_gap_count: int = 0
    # What ``confirm_trigger`` commits to the same-event gate once enqueued.
    trigger: IngestTrigger | None = None
    # A detector family opened this solve (plans 2A/2C/2D); commit it with
    # ``confirm_detector_family_opening`` once enqueued.
    detector_family_opening: DetectorFamilyTriggerOpening | None = None
    # Provenance attempt kind of a family solve (None: the broadband trigger).
    attempt_kind: str | None = None
    # Set on a wide array: the solve window, centred on ``event_time_ns``.
    wide_array_solve_window: WideArraySolveWindow | None = None


class EnvironmentUpdater:
    """Thin adapter that forwards environment samples to an EnvironmentProvider."""

    def __init__(self, environment_provider) -> None:
        self._provider = environment_provider

    def update(self, sample: dict[str, Any]) -> None:
        ingest_fn = getattr(self._provider, "ingest_sample", None)
        if not callable(ingest_fn):
            return
        ingest_fn(
            node_id=sample["node_id"],
            timestamp_ns=sample["timestamp_ns"],
            temperature_c=sample["temperature_c"],
            humidity_fraction=sample["humidity_fraction"],
            pressure_pa=sample["pressure_pa"],
            wind_speed_mps=sample["wind_speed_mps"],
            wind_dir_deg=sample["wind_dir_deg"],
            solar_lux=sample["solar_lux"],
            location_m=sample.get("location_m"),
            metadata=sample["metadata"],
        )


class IngestProcessor:
    """Handles the ingest path: decode → preprocess → buffer → observe → trigger.

    Responsibilities:
      - PCM base64 decoding and channel validation
      - Per-node audio preprocessing (highpass/lowpass)
      - Multi-sensor buffer insertion
            - Optional observation persistence plus environment sample persistence
      - Frame energy trigger evaluation and cooldown gating
    """

    def __init__(
        self,
        *,
        localization_config: LocalizationConfig,
        fusion_config: FusionConfig,
        registry: NodeRegistry,
        buffer: MultiSensorBuffer,
        storage: StorageBackend,
        coordinate_frame: LocalCoordinateFrame,
        preprocessor_factory: NodePreprocessorFactory,
        live_ingest_state: LiveIngestState | None = None,
        environment_updater: EnvironmentUpdater | None = None,
        persist_observations_on_ingest: bool = True,
        node_position_kalman_q: float = 0.5,
        node_position_kalman_q_stationary: float = 0.001,
        node_position_kalman_r: float = 25.0,
        node_position_kalman_init_p: float = 100.0,
        node_position_gps_gate_m: float = 5.0,
        node_position_kde_bandwidth_m: float = 2.5,
        node_position_kde_reservoir_capacity: int = 2048,
        node_position_kde_warmup_fixes: int = 30,
        node_position_kde_recompute_seconds: float = 30.0,
        node_position_kde_checkpoint_seconds: float = 60.0,
        node_position_kde_acceptance_radius_m: float = 100.0,
        node_position_kde_rejection_streak_reset: int = 60,
        node_position_kde_sample_interval_seconds: float = 1.0,
        node_position_kde_sample_count_cap: int = 4096,
        position_fix_monotonic_clock: Callable[[], float] = time.monotonic,
        pending_bit_report_limit: int = 256,
        audio_outage_recorder: AudioOutageRecorder | None = None,
        gps_2d_altitude_mode: str = "site_origin",
        relative_trigger: NoiseFloorRelativeTrigger | None = None,
        relative_trigger_short_block_seconds: float | None = None,
        same_event_gate: SameEventTriggerGate | None = None,
        relative_trigger_opens_broadband: bool = True,
        short_block_opens_broadband: bool = True,
        detector_family_dispatcher: IngestDetectorFamilyDispatcher | None = None,
        node_trigger_state_reset: NodeTriggerStateResetTracker | None = None,
        measured_timeline_residual_widens_timing: bool = False,
        timeline_residual_gate_excludes_cross_node_pairs: bool = True,
        reported_position_fix_policy: ReportedPositionFixPolicy | None = None,
        sensor_level_tracker: SensorLevelTracker | None = None,
        same_sound_gate: SameSoundTriggerGate | None = None,
    ) -> None:
        self._localization_config = localization_config
        # Per-channel floor + clipping for the solve's participation gate
        # (core/localization_sensor_participation.py); None = not tracked.
        self._sensor_level_tracker = sensor_level_tracker
        # None: a loud frame triggers whether or not its microphones agree.
        self._same_sound_gate = same_sound_gate
        # Field Mode W3-attribution: optional noise-floor-relative trigger, OR'd with trigger_rms.
        # Also built for the impulse family alone (plan 2A), which then opens on its
        # short-block sub-decision while the broadband trigger ignores the floor.
        self._relative_trigger = relative_trigger
        # Short-block excess candidate (None = off): only consulted with the relative trigger on.
        self._relative_trigger_short_block_seconds = (
            relative_trigger_short_block_seconds if relative_trigger is not None else None
        )
        self._relative_trigger_opens_broadband = relative_trigger_opens_broadband
        self._short_block_opens_broadband = short_block_opens_broadband
        # Plans 2A/2C/2D: impulse, sustained narrowband and continuous-source cadence.
        self._detector_family_dispatcher = (
            detector_family_dispatcher
            if detector_family_dispatcher is not None and detector_family_dispatcher.has_families
            else None
        )
        # The dispatcher keeps per-node detector state: one frame at a time.
        self._detector_family_lock = asyncio.Lock()
        self._node_trigger_state_reset = node_trigger_state_reset
        # Plan 4G (flag-gated): the buffer's measured timeline residual joins the
        # node's clock evidence, as the sidecar's assessment always does.
        self._measured_timeline_residual_widens_timing = measured_timeline_residual_widens_timing
        # C3: a residual over the hard limit drops the node's cross-node pairs
        # (the sidecar's gate), unless clock pair weighting keeps them at the
        # residual's weight (``localization_clock_pair_weighting_enabled``).
        self._timeline_residual_gate_excludes_cross_node_pairs = timeline_residual_gate_excludes_cross_node_pairs
        # Receipt time the clock-trust decisions (skew past trust, receipt
        # re-timing) compare packet time with. None: the server wall clock. A
        # bundle replay sets it to the recorded timeline (sim/replay.py), so a
        # replay hours later reaches the live capture's decision.
        self.clock_trust_receipt_ns: Callable[[], int] | None = None
        self._fusion_config = fusion_config
        self._registry = registry
        # Plan 4I (flag-gated): placement from the firmware's 0x0080 position_fix section.
        self._reported_position_fix = IngestReportedPositionFixStage(
            reported_position_fix_policy or ReportedPositionFixPolicy(), registry
        )
        self._buffer = buffer
        self._storage = storage
        self._metadata_writer = IngestMetadataWriter(storage, pending_bit_report_limit=pending_bit_report_limit)
        # Started and stopped by the owner; None: lost audio is not recorded.
        self._audio_outage_recorder = audio_outage_recorder
        self._coordinate_frame = coordinate_frame
        self._preprocessor_factory = preprocessor_factory
        self._live_ingest_state = live_ingest_state or LiveIngestState()
        self._environment_updater = environment_updater
        self._persist_observations_on_ingest = persist_observations_on_ingest
        self._kalman_q = node_position_kalman_q
        self._kalman_q_stationary = node_position_kalman_q_stationary
        self._kalman_r = node_position_kalman_r
        self._kalman_init_p = node_position_kalman_init_p
        self._gps_gate_m = node_position_gps_gate_m
        self._kde_bandwidth_m = node_position_kde_bandwidth_m
        self._kde_reservoir_capacity = max(1, node_position_kde_reservoir_capacity)
        self._kde_warmup_fixes = max(1, node_position_kde_warmup_fixes)
        self._kde_recompute_seconds = max(0.1, node_position_kde_recompute_seconds)
        self._kde_checkpoint_seconds = max(1.0, node_position_kde_checkpoint_seconds)
        self._kde_acceptance_radius_m = max(0.0, node_position_kde_acceptance_radius_m)
        self._kde_rejection_streak_reset = max(1, node_position_kde_rejection_streak_reset)
        self._kde_sample_interval_seconds = max(0.0, node_position_kde_sample_interval_seconds)
        self._kde_sample_count_cap = max(self._kde_reservoir_capacity, node_position_kde_sample_count_cap)
        # Receipt time on the monotonic clock, not frame/GPS time: frame time jumps
        # when a node gains or loses its fix or reboots, and one frame stamped in
        # the future would stop sampling until real time caught up. Late,
        # out-of-order or burst-delivered frames also cannot add extra samples.
        self._position_fix_monotonic_clock = position_fix_monotonic_clock
        # "site_origin" (default): a node that has NEVER produced a 3D fix has
        # its unmeasured 2D-fix altitude replaced with the site datum (ENU z=0)
        # instead of feeding fabricated GGA altitude into the filters.
        # "raw" restores the legacy passthrough.
        self._gps_2d_altitude_mode = str(gps_2d_altitude_mode).strip().lower()

        # Geometry-aware cooldown (core/ingest_same_event_gate.py).
        self._same_event_gate = same_event_gate or default_same_event_gate(localization_config)
        self._accepted_frame_count = 0
        # Plan 5B: per-reason trigger funnel (the sidecar's detection_funnel twin).
        self._trigger_funnel = IngestTriggerFunnelCounters()
        self._last_audio_summary_publish_ns_by_node: dict[str, int] = {}
        self._preprocess_locks_by_node: dict[str, asyncio.Lock] = {}
        self._position_kalman: dict[str, _NodePositionKalman] = {}
        self._position_kde: dict[str, StationaryKdeState] = {}
        self._kde_rejection_streak: dict[str, int] = {}
        self._kde_last_sample_monotonic_s: dict[str, float] = {}
        # Nodes whose row is known to exist, so a checkpoint write cannot violate
        # node_position_estimator_states' foreign key.
        self._persisted_node_ids: set[str] = set()
        self._position_filter_by_node: dict[str, str] = {}
        # Last altitude that came from an actual 3D fix, held so a later 2D fix
        # (which does not solve altitude at all) cannot move the node vertically.
        self._last_trusted_altitude_m: dict[str, float] = {}
        self._untrusted_altitude_warned_node_ids: set[str] = set()
        self._kde_evaluation_tasks: dict[str, asyncio.Task] = {}
        self._kde_checkpoint_tasks: dict[str, asyncio.Task] = {}
        # Rate-limit the per-frame sequence-gap warning per node; on a lossy
        # link this fires on most frames and saturates the log ring buffer.
        self._seq_gap_warning_last_logged_s: dict[str, float] = {}
        self._seq_gap_warning_interval_seconds = 10.0
        self._unknown_capability_warning_node_ids: set[str] = set()
        self._ingest_health = IngestHealthClassifier()
        self._unusable_packet_times = UnusablePacketTimes()
        # Set by the runtime when the site origin is still un-anchored; see
        # set_site_origin_anchor(). None once the site has a real origin.
        self._site_origin_anchor: SiteOriginAnchorCallback | None = None

    @property
    def last_trigger_ns(self) -> int:
        return self._same_event_gate.last_trigger_ns

    def trigger_funnel_snapshot(self) -> dict[str, dict[str, int]]:
        """Trigger opened-by-kind / rejected-by-reason counts (plan 5B)."""
        return self._trigger_funnel.snapshot()

    @property
    def accepted_frame_count(self) -> int:
        return self._accepted_frame_count

    def replace_coordinate_frame(self, coordinate_frame: LocalCoordinateFrame) -> None:
        self._coordinate_frame = coordinate_frame

    def set_site_origin_anchor(self, anchor: SiteOriginAnchorCallback | None) -> None:
        """Install (or clear) the callback that anchors the site origin on GPS.

        While set, every frame from a node with a trusted GPS fix is offered to
        the callback before its position is projected. The runtime clears it once
        the site is anchored, so the steady-state cost is a single None check.
        """
        self._site_origin_anchor = anchor

    def reproject_position_estimators(self, previous_frame: LocalCoordinateFrame) -> None:
        """Move in-memory estimator state from `previous_frame` into the current one.

        Estimator state is ENU metres, so an origin change invalidates it as
        written — but the underlying fixes are geodetic and origin-independent, so
        it can be reprojected instead of discarded. That keeps however many hours
        of GNSS averaging a stationary node has accumulated, which is the entire
        reason the state is durable. Call after replace_coordinate_frame().
        """
        for node_id, state in list(self._position_kde.items()):
            reprojected = StationaryKdeState.from_snapshot(
                state.snapshot(previous_frame), self._coordinate_frame
            )
            if reprojected is None:  # unreachable: we just wrote the current format
                self._position_kde.pop(node_id, None)
                continue
            reprojected.last_checkpoint_monotonic_s = state.last_checkpoint_monotonic_s
            reprojected.last_evaluated_monotonic_s = state.last_evaluated_monotonic_s
            self._position_kde[node_id] = reprojected

        for node_id, kalman in list(self._position_kalman.items()):
            if not kalman.initialized:
                continue
            east, north, up = self._coordinate_frame.geo_to_local(
                previous_frame.local_to_geo((kalman.x, kalman.y, kalman.z))
            )
            # Variances are unchanged: both frames are local ENU tangent planes and
            # the rotation between two origins at one site is negligible.
            self._position_kalman[node_id] = _NodePositionKalman(
                x=east, y=north, z=up,
                px=kalman.px, py=kalman.py, pz=kalman.pz,
                initialized=True,
            )

        # Held altitudes are ENU up-metres, so they move with the origin too.
        for node_id, altitude_m in list(self._last_trusted_altitude_m.items()):
            self._last_trusted_altitude_m[node_id] = self._coordinate_frame.geo_to_local(
                previous_frame.local_to_geo((0.0, 0.0, altitude_m))
            )[2]

        self._kde_rejection_streak.clear()

    async def _maybe_anchor_site_origin(self, spec: NodeSpec) -> None:
        anchor = self._site_origin_anchor
        if anchor is None or spec.position_geo is None:
            return
        if not node_has_trusted_gps_position(spec.metadata):
            return
        await anchor(spec.id, spec.position_geo)

    async def hydrate_position_estimator_states(self) -> None:
        loader = getattr(self._storage, "list_node_position_estimator_states", None)
        if not callable(loader):
            return
        deleter = getattr(self._storage, "discard_node_position_estimator_checkpoint", None)
        for node_id, row in (await loader()).items():
            state = row.get("state") if isinstance(row, dict) else None
            if not isinstance(state, dict):
                continue
            restored = StationaryKdeState.from_snapshot(state, self._coordinate_frame)
            if restored is None:
                _logger.warning(
                    "Discarding node %s position estimator checkpoint written in the "
                    "pre-geodetic format; it will re-converge from live GPS fixes",
                    node_id,
                )
                if callable(deleter):
                    await deleter(node_id)
                continue
            # Counts saved before sampling was rate-limited are audio frames (millions).
            restored.limit_sample_count(self._kde_sample_count_cap)
            self._position_kde[node_id] = restored
            self._position_filter_by_node[node_id] = "kde"
            # The node row already exists for anything we just hydrated, so its
            # checkpoints can be written without re-checking the FK dependency.
            self._persisted_node_ids.add(node_id)

    async def prepare_node_registration(
        self, raw_node: NodeSpec
    ) -> tuple[NodeSpec, GeoPoint, ReportedPositionFix | None]:
        """Operator position policy, 0x0080 rewrite, anchoring, normalization and placement.

        Shared by the frame path and the heartbeat path (``FusionNode.refresh_live_node``):
        a heartbeat that skipped it re-registered a no-fix node at its f32 header
        placeholder as placed, undoing the frame path's unplaced flag until the
        next frame. Returns ``(normalized, geo_position, section)``; ``section`` is
        None for a report without the position-fix section (or the policy off).
        """
        mobility, position_filter = self._registry.position_policy_for(raw_node.id, raw_node.mobility)
        raw_node = raw_node.model_copy(update={"mobility": mobility})
        raw_node, reported_position_fix = self._reported_position_fix.prepare_node_spec(raw_node)
        # Anchor before projecting: _normalize_node_spec converts geo to ENU against
        # the current frame, so adopting the origin afterwards would bake one frame's
        # worth of pre-anchor coordinates into the estimators.
        await self._maybe_anchor_site_origin(raw_node)
        normalized_node, geo_position = self._normalize_node_spec(raw_node, position_filter=position_filter)
        normalized_node = await self._reported_position_fix.resolve_placement(
            normalized_node,
            reported_position_fix,
            has_retained_estimate=self._has_retained_position_estimate(normalized_node.id),
        )
        return normalized_node, geo_position, reported_position_fix

    async def reset_position_estimator(self, node_id: str) -> None:
        self._position_kde.pop(node_id, None)
        self._kde_rejection_streak.pop(node_id, None)
        self._kde_last_sample_monotonic_s.pop(node_id, None)
        self._position_kalman.pop(node_id, None)
        self._position_filter_by_node.pop(node_id, None)
        task = self._kde_evaluation_tasks.pop(node_id, None)
        if task is not None:
            task.cancel()
        deleter = getattr(self._storage, "discard_node_position_estimator_checkpoint", None)
        if callable(deleter):
            await deleter(node_id)

    async def forget_deleted_node(self, node_id: str, sensor_ids: Sequence[str]) -> None:
        """Drop per-node state after another process deleted the node's row.

        The persisted-row memo matters most: left set, the node's next KDE
        checkpoint would write against a missing ``nodes`` row (FK failure inside
        a storage batch), and the unchanged fingerprint would skip re-creating it.
        """
        # First, and before any await: a refresh waiting for the write lock would
        # otherwise re-create the deleted row.
        self._metadata_writer.discard_node(node_id)
        if self._audio_outage_recorder is not None:
            self._audio_outage_recorder.forget_node(node_id)
        await self.reset_position_estimator(node_id)
        self._persisted_node_ids.discard(node_id)
        self._last_trusted_altitude_m.pop(node_id, None)
        self._forget_node_trigger_state(node_id, sensor_ids)
        await self._live_ingest_state.forget_node_row(node_id)

    def metadata_writer_snapshot(self) -> dict[str, int]:
        return self._metadata_writer.snapshot()

    def queue_bit_report(self, report: dict[str, Any]) -> None:
        self._metadata_writer.queue_bit_report(report)

    async def drain_background_writes(self, timeout_seconds: float) -> bool:
        """Save node refreshes, environment entries and BIT reports still waiting for storage."""
        return await self._metadata_writer.drain(timeout_seconds)

    def position_estimator_diagnostics(self, node_id: str) -> dict[str, Any]:
        state = self._position_kde.get(node_id)
        effective = self._position_filter_by_node.get(node_id)
        if state is None:
            return {"effective_filter": effective, "status": "inactive", "sample_count": 0}
        return {
            "effective_filter": effective or "kde",
            "status": "ready" if state.estimate is not None else "warming",
            "sample_count": state.seen_count,
            "horizontal_std_m": state.horizontal_std_m,
        }

    def confirm_trigger(self, trigger: IngestTrigger) -> None:
        """Commit the cooldown after a trigger was successfully enqueued."""
        self._same_event_gate.commit(trigger)

    def confirm_detector_family_opening(self, opening: DetectorFamilyTriggerOpening) -> None:
        """Start the family's own cooldown after its solve was enqueued."""
        if self._detector_family_dispatcher is not None:
            self._detector_family_dispatcher.commit(opening)

    def _forget_node_trigger_state(self, node_id: str, sensor_ids: Sequence[str]) -> None:
        if self._relative_trigger is not None:
            self._relative_trigger.forget_node(node_id)
        if self._sensor_level_tracker is not None:
            self._sensor_level_tracker.forget_sensors(sensor_ids)
        if self._detector_family_dispatcher is not None:
            self._detector_family_dispatcher.forget_node(node_id)
        if self._same_sound_gate is not None:
            self._same_sound_gate.forget_node(node_id)

    async def process_frame(
        self,
        request: IngestFrameRequest,
        *,
        storage_batch_ctx,
        decoded_audio: np.ndarray | None = None,
        decoded_full_scale: float = 1.0,
    ) -> IngestResult:
        """Decode, preprocess, persist observations, and evaluate trigger.

        Returns an ``IngestResult`` containing the response to send back to the
        node, along with trigger metadata if the frame qualified for downstream
        processing. ``decoded_full_scale`` is the magnitude a full-scale sample
        decodes to (1 for pcm16le JSON / legacy binary; 2^-shift for a
        gain-shifted wire format), for clipping detection.
        """
        frame = request.frame
        normalized_node, geo_position, reported_position_fix = await self.prepare_node_registration(request.node)
        server_received_ns = time.time_ns()
        clock_trust_received_ns = (
            self.clock_trust_receipt_ns() if self.clock_trust_receipt_ns is not None else server_received_ns
        )
        # The packet's own start identifies a retransmit; its receipt would not.
        sent_start_time_ns = frame.start_time_ns
        request_timed_by_receipt = self._unusable_packet_times.timed_by_receipt(request, clock_trust_received_ns)
        packet_time_unusable = request_timed_by_receipt is not None
        if request_timed_by_receipt is not None:
            request, frame = request_timed_by_receipt, request_timed_by_receipt.frame
        runtime = await self._registry.upsert(
            normalized_node,
            server_received_ns,
            baked_heading_deg=reported_position_fix.baked_heading_deg if reported_position_fix is not None else None,
        )
        frame_sync_grade = sync_grade_from_time_quality(frame.time_quality)
        await self._registry.update_node_sensor_sync_grade(
            runtime.spec.id,
            frame_sync_grade,
        )
        boot_session = boot_session_from_node_metadata(normalized_node.metadata)
        toa_ns = frame.toa_ns or frame.start_time_ns
        tor_ns = frame.tor_ns if frame.tor_ns is not None else server_received_ns

        # -- decode PCM --------------------------------------------------------
        audio = await asyncio.to_thread(
            _decode_audio_frame,
            samples_b64=frame.samples_b64,
            channels=frame.channels,
            decoded_audio=decoded_audio,
        )
        if audio.ndim != 2:
            raise ValueError("Decoded audio must be channels-first")
        if audio.shape[0] != frame.channels:
            raise ValueError("Decoded channel count does not match frame.channels")
        if frame.samples_per_channel is not None and audio.shape[1] != frame.samples_per_channel:
            raise ValueError("Decoded sample count does not match frame.samples_per_channel")
        # Operator polarity override: flip inverted mics before any stage sees
        # them, so preprocessing, buffers and every solve get same-polarity audio
        # (the sidecar flips at the same point; see dsp_manifest_buffering.rs).
        polarity_signs = sensor_polarity_signs_for_frame(
            normalized_node.id, self._registry.operator_overrides_for(normalized_node.id), audio.shape[0]
        )
        if polarity_signs is not None:
            audio = audio * polarity_signs[:, np.newaxis]

        # -- preprocess --------------------------------------------------------
        preprocessor: AudioPreprocessor = self._preprocessor_factory.for_node(normalized_node)
        preprocess_lock = self._preprocess_locks_by_node.setdefault(normalized_node.id, asyncio.Lock())
        async with preprocess_lock:
            processed, processing_metrics = await asyncio.to_thread(
                _preprocess_audio_frame,
                audio,
                frame.sample_rate_hz,
                normalized_node.id,
                preprocessor,
            )
        self._preprocessor_factory.record_frame_metrics(normalized_node.id, processing_metrics)

        # -- environment extraction -------------------------------------------
        environment_sample = _extract_environment_sample(
            request=request,
            node=normalized_node,
            toa_ns=toa_ns,
            tor_ns=tor_ns,
        )

        buffer_start_time_ns, buffer_end_time_ns, buffer_uses_receipt_time = _buffer_timestamps_for_frame(
            frame_start_time_ns=frame.start_time_ns,
            frame_end_time_ns=frame.utc_end_ns,
            sample_count=processed.shape[1],
            sample_rate_hz=frame.sample_rate_hz,
            time_quality=frame.time_quality,
            server_received_ns=clock_trust_received_ns,
            # Firmware nodes advertise GPS optional; only they need receipt-time
            # debug audio while waiting for a real NTP/GPS discipline source.
            allow_receipt_time_fallback="gps_optional" in normalized_node.capabilities,
        )
        buffer_uses_receipt_time = buffer_uses_receipt_time or packet_time_unusable

        # Reserve before writing frame-derived metadata. A replay must not leave
        # duplicate observation provenance even though it is excluded from audio.
        frame_identity = FrameIdentity.from_frame(
            node_id=normalized_node.id,
            boot_session=boot_session,
            source_type=frame.source_type,
            start_sample_index=frame.start_sample_index,
            end_sample_index=frame.end_sample_index,
            start_time_ns=sent_start_time_ns,
            frame_sequence=frame.sequence,
        )
        # False only once the original committed: a retransmit racing an
        # in-flight original waits for it (FrameRetransmitInFlightError -> 503
        # past the wait) rather than being acked for audio that may never land.
        if not await self._live_ingest_state.reserve_frame(frame_identity):
            return IngestResult(
                response=IngestFrameResponse(
                    accepted=True,
                    duplicate=True,
                    triggered=False,
                    frame_energy=0.0,
                    detection_id=None,
                    queued_event_id=None,
                    queue_depth=0,
                ),
                triggered=False,
            )

        # -- persist bounded metadata after reserving buffer insertion ---------
        observation_ids: list[str] = []
        sequence_gap_count = 0

        # Every await after the reservation sits inside a release-on-any-exit
        # block: a cancel (the route's timeout) or error left outside it would
        # strand the reservation, and every retransmit would then 503 forever.
        try:
            persist_node_registration = await self._live_ingest_state.should_persist_node_row(
                normalized_node,
                now_ns=server_received_ns,
            )
            persist_environment_sample = environment_sample is not None and await self._live_ingest_state.should_persist_environment_sample(
                node_id=normalized_node.id,
                timestamp_ns=int(environment_sample["timestamp_ns"]),
            )
            # The write lock is shared with housekeeping, which can hold it longer
            # than a node can buffer. Only what must land with this frame waits for
            # it: a node's first row (everything else references it), and
            # observation provenance when that is on. Refreshes go to the writer.
            save_node_row_with_frame = persist_node_registration and (
                self._persist_observations_on_ingest or normalized_node.id not in self._persisted_node_ids
            )
            if save_node_row_with_frame or self._persist_observations_on_ingest:
                async with storage_batch_ctx():
                    if save_node_row_with_frame:
                        await self._storage.upsert_node(
                            spec=normalized_node,
                            last_seen_ns=server_received_ns,
                            position_geo=geo_position,
                        )
                    if self._persist_observations_on_ingest:
                        for channel_index, sensor_id in enumerate(runtime.sensor_ids):
                            observation_id = await self._storage.insert_observation(
                                node_id=normalized_node.id,
                                sensor_id=sensor_id,
                                sensor_type="audio",
                                source_type=frame.source_type,
                                toa_ns=toa_ns,
                                tor_ns=tor_ns,
                                time_quality=frame.time_quality.value,
                                sample_rate_hz=frame.sample_rate_hz,
                                channel_index=channel_index,
                                frame_sequence=frame.sequence,
                                metadata={
                                    "frame_start_ns": frame.start_time_ns,
                                    "frame_end_ns": frame.utc_end_ns,
                                    "start_sample_index": frame.start_sample_index,
                                    "end_sample_index": frame.end_sample_index,
                                    "frame_channels": frame.channels,
                                    "samples_per_channel": audio.shape[1],
                                    "encoding": frame.encoding,
                                    "server_received_ns": server_received_ns,
                                    "buffer_uses_receipt_time": buffer_uses_receipt_time,
                                    "timing_diagnostics": frame.timing_diagnostics,
                                    "preprocess": normalized_node.properties.get("preprocess", {}),
                                },
                            )
                            observation_ids.append(observation_id)
            if save_node_row_with_frame:
                # Unblocks position-estimator checkpointing for this node; see
                # _maybe_checkpoint_kde for why the FK ordering matters.
                self._persisted_node_ids.add(normalized_node.id)
            elif persist_node_registration:
                self._metadata_writer.queue_node_refresh(
                    normalized_node, last_seen_ns=server_received_ns, position_geo=geo_position
                )
            if environment_sample is not None:
                if persist_environment_sample:
                    self._metadata_writer.queue_environment_sample(environment_sample)
                if self._environment_updater is not None:
                    self._environment_updater.update(environment_sample)
            sequence_gap_count = await self._registry.record_frame_sequence(
                node_id=normalized_node.id,
                boot_session=boot_session,
                frame_sequence=frame.sequence,
            )
            if sequence_gap_count > 0 and frame.sequence is not None:
                # The cumulative gap count is aggregated downstream from the
                # IngestResult and is unaffected by this log throttle.
                now_s = time.monotonic()
                last_logged_s = self._seq_gap_warning_last_logged_s.get(
                    normalized_node.id, 0.0
                )
                if now_s - last_logged_s >= self._seq_gap_warning_interval_seconds:
                    self._seq_gap_warning_last_logged_s[normalized_node.id] = now_s
                    expected_sequence = frame.sequence - sequence_gap_count
                    _logger.warning(
                        "Detected ingest frame sequence gap",
                        extra={
                            "node_id": normalized_node.id,
                            "boot_session": boot_session or None,
                            "expected_sequence": expected_sequence,
                            "received_sequence": frame.sequence,
                            "gap_size": sequence_gap_count,
                        },
                    )
        except BaseException:
            await self._live_ingest_state.release_reserved_frame(frame_identity)
            raise

        # -- insert, then commit live audio -----------------------------------
        # A retransmit that races this request is held in-memory. Crucially, a
        # failed insert releases its reservation so it cannot turn a transient
        # error into a permanent audio gap.
        try:
            clock_holdover = reported_clock_holdover(frame.timing_diagnostics)
            packet_timings = (
                CapturedFrameTiming(
                    sample_offset=0,
                    sample_count=int(processed.shape[1]),
                    start_time_ns=buffer_start_time_ns,
                    time_quality=frame.time_quality.value,
                    sequence=frame.sequence,
                    boot_session=boot_session or None,
                    holdover_active=clock_holdover.active,
                    holdover_age_ms=clock_holdover.age_ms,
                    predicted_clock_error_ns=clock_holdover.predicted_error_ns,
                    start_time_is_packet_time=not buffer_uses_receipt_time,
                ),
            )
            for channel_index, sensor_id in enumerate(runtime.sensor_ids):
                await self._buffer.append(
                    sensor_id=sensor_id,
                    sample_rate_hz=frame.sample_rate_hz,
                    start_time_ns=buffer_start_time_ns,
                    samples=processed[channel_index],
                    start_sample_index=frame.start_sample_index,
                    end_sample_index=frame.end_sample_index,
                    end_time_ns=buffer_end_time_ns,
                    time_quality=frame.time_quality.value,
                    sequence=frame.sequence,
                    timeline_on_packet_time=not buffer_uses_receipt_time,
                    packet_timings=packet_timings,
                )
                if self._persist_observations_on_ingest:
                    await self._registry.record_observation(
                        sensor_id=sensor_id,
                        observation_id=observation_ids[channel_index],
                    )
        except BaseException:
            await self._live_ingest_state.release_reserved_frame(frame_identity)
            raise
        await self._live_ingest_state.commit_reserved_frame(frame_identity)
        if self._buffer.has_capture_sessions:
            self._buffer.record_captured_node_report(
                CapturedNodeReport.from_upload(
                    request.node,
                    ingest_path=CaptureIngestPath.PYTHON,
                    stages=self._preprocessor_factory.effective_stage_specs_for_node(normalized_node),
                    inverted_channel_indices=[] if polarity_signs is None else np.flatnonzero(polarity_signs < 0).tolist(),
                )
            )
        if self._audio_outage_recorder is not None and frame.source_type == "raw_sensor":
            self._audio_outage_recorder.observe(
                ObservedFrame(
                    node_id=normalized_node.id,
                    boot_session=boot_session,
                    start_sample_index=frame.start_sample_index,
                    end_sample_index=frame.end_sample_index,
                    sequence=frame.sequence,
                    sample_rate_hz=frame.sample_rate_hz,
                    sample_count=audio.shape[1],
                    capture_start_ns=frame.start_time_ns,
                    capture_end_ns=frame.start_time_ns + audio.shape[1] * 1_000_000_000 // frame.sample_rate_hz,
                    received_ns=server_received_ns,
                    timing_diagnostics=frame.timing_diagnostics,
                )
            )
        self._registry.latest_clock_quality.record(
            runtime.spec.id,
            boot_session=boot_session,
            frame_sequence=frame.sequence,
            time_quality=frame.time_quality,
        )
        # After the append: the measured residual and step state include this frame.
        buffer_clock_trust = await self._buffer.sensor_clock_trust(runtime.sensor_ids[0]) if runtime.sensor_ids else None
        residual_over_hard_limit = buffer_clock_trust is not None and buffer_clock_trust.timeline_residual_over_hard_limit
        # A gated node is always widened by its residual, as the sidecar's is.
        measured_timeline_residual_seconds = (
            buffer_clock_trust.windowed_timeline_residual_seconds
            if buffer_clock_trust is not None
            and (self._measured_timeline_residual_widens_timing or residual_over_hard_limit)
            else None
        )
        await self._registry.record_node_clock_evidence(
            runtime.spec.id,
            node_clock_evidence_from_frame(
                frame.time_quality,
                frame.timing_diagnostics,
                measured_timeline_residual_seconds,
                cross_node_timing_untrusted=packet_time_unusable
                or cross_node_timing_untrusted(
                    time_quality=frame.time_quality,
                    frame_start_time_ns=frame.start_time_ns,
                    server_received_ns=clock_trust_received_ns,
                ),
                cross_node_timeline_residual_gated=(
                    residual_over_hard_limit and self._timeline_residual_gate_excludes_cross_node_pairs
                ),
                step_penalty_seconds=None if buffer_clock_trust is None else buffer_clock_trust.step_penalty_seconds,
                timeline_residual_over_hard_limit=residual_over_hard_limit,
            ),
        )

        # -- trigger evaluation ------------------------------------------------
        # `trigger_rms` is an O(N) numpy reduction over the processed frame.
        # Concurrent-ingest audit measured this at ~1 ms on a 32-channel frame —
        # not catastrophic, but worth keeping off the event loop alongside the
        # other to_thread'd hot-path numpy work.
        frame_energy, relative_trigger_level, frame_peak_short_block_rms, frame_channel_levels = await asyncio.to_thread(
            self._frame_trigger_levels, audio, processed, frame.sample_rate_hz, decoded_full_scale
        )
        await self._publish_audio_summary_if_due(
            node_id=normalized_node.id,
            sensor_ids=list(runtime.sensor_ids),
            now_ns=time.time_ns(),
            frame_energy=frame_energy,
            frame_sequence=frame.sequence,
            source_type=frame.source_type,
            time_quality=frame.time_quality.value,
            buffer_uses_receipt_time=buffer_uses_receipt_time,
            timing_diagnostics=frame.timing_diagnostics,
            sequence_gap_count=sequence_gap_count,
        )
        half_window_ns = int(self._localization_config.localization_window_seconds * 0.5 * 1_000_000_000)
        # Anchor event_time_ns to the buffer's own sample-count timeline rather
        # than the firmware GPS clock.  The GPS clock drifts from the ADC crystal
        # oscillator (~40 ppm); after ~4 hours of uptime frame.start_time_ns
        # advances ~1.2 s ahead of buffer.end_time_ns(), causing every trigger
        # to time out with buffer_lag_timeout.  Using the buffer's sample-count
        # end time keeps event_time_ns consistent with what is actually stored
        # while still using the GPS-originated timeline anchor — this is NOT
        # server receipt time and does not break TDOA alignment.
        first_sensor_id = runtime.sensor_ids[0] if runtime.sensor_ids else None
        buf_end_ns: int | None = (
            await self._buffer.sensor_end_time_ns(first_sensor_id)
            if first_sensor_id is not None
            else None
        )
        if buf_end_ns is not None:
            center_time_ns = buf_end_ns - half_window_ns
        else:
            frame_duration_ns = int((processed.shape[1] / frame.sample_rate_hz) * 1_000_000_000)
            center_time_ns = frame.start_time_ns + max(0, frame_duration_ns - half_window_ns)
        trigger = self._same_event_gate.trigger_for(
            event_time_ns=center_time_ns,
            node_id=normalized_node.id,
            node_position_m=normalized_node.position_m,
            time_quality=frame.time_quality.value,
        )

        # Same relative-trigger math as the sidecar's (parity goldens) and the same
        # defaults. Intentional differences: the
        # floor here follows each 20 ms frame, the sidecar's each upload segment
        # (finer: admits sub-upload chips, costs more rain triggers); floor
        # time constants come from Settings (sidecar: core defaults, equal
        # values). Like the sidecar, a node's floor and family state reset on a
        # reboot or a stream-inactivity gap.
        if self._node_trigger_state_reset is not None and self._node_trigger_state_reset.observe(
            normalized_node.id, boot_session, server_received_ns
        ):
            self._forget_node_trigger_state(normalized_node.id, runtime.sensor_ids)
        if self._sensor_level_tracker is not None and frame_channel_levels is not None:
            # After the reset check, so a rebooted node's floors start from this frame.
            self._sensor_level_tracker.observe_frame(
                sensor_ids=runtime.sensor_ids,
                channel_levels=frame_channel_levels,
                frame_end_ns=buf_end_ns,
            )
        # Read before the frame moves the floor: the state this frame is judged under.
        relative_trigger_warming_up = (
            self._relative_trigger is not None
            and self._relative_trigger_opens_broadband
            and self._relative_trigger.is_warming_up(normalized_node.id)
        )
        relative_observation = (
            None
            if self._relative_trigger is None
            else self._relative_trigger.observe_with_decision(
                normalized_node.id,
                relative_trigger_level,
                processed.shape[1] / frame.sample_rate_hz,
                frame_peak_short_block_rms,
            )
        )
        relatively_loud = broadband_relatively_loud(
            relative_observation,
            relative_enabled=self._relative_trigger_opens_broadband,
            short_block_or_enabled=self._short_block_opens_broadband,
        )
        broadband_level_open = frame_energy >= self._localization_config.trigger_rms or relatively_loud
        broadband_kind = (
            broadband_opened_kind(frame_energy=frame_energy, trigger_rms=self._localization_config.trigger_rms)
            if broadband_level_open
            else None
        )
        same_sound_rejection: TriggerRejectionReason | None = None
        wide_array_window: WideArraySolveWindow | None = None
        if buffer_uses_receipt_time:
            broadband_kind = None
        elif self._same_sound_gate is not None:
            verdict = await self._same_sound_gate.judge_frame(
                node_id=normalized_node.id,
                channels=processed,
                sample_rate_hz=frame.sample_rate_hz,
                sensor_offsets_m=normalized_node.sensor_offsets_m,
                level_kind=broadband_kind,
                trigger=trigger,
                frame_end_ns=center_time_ns + half_window_ns,
                is_same_event=self._same_event_gate.is_same_event_as_last,
            )
            broadband_kind, same_sound_rejection = None, verdict.rejection
            if verdict.opened is not None:
                # On a wide array the frame the call began in may be an earlier one.
                broadband_kind, trigger = verdict.opened.kind, verdict.opened.trigger
                wide_array_window = verdict.solve_window
                center_time_ns = (
                    trigger.event_time_ns if wide_array_window is None else wide_array_window.center_time_ns
                )
        elif self._same_event_gate.is_same_event_as_last(trigger):
            broadband_kind = None
        # Don't commit here — the caller decides whether the trigger was
        # actually accepted (enqueue succeeded). Call ``confirm_trigger()``.
        triggered = broadband_kind is not None
        response_triggered = triggered
        attempt_kind: str | None = None
        detector_family_opening: DetectorFamilyTriggerOpening | None = None
        if self._detector_family_dispatcher is not None and not buffer_uses_receipt_time and buf_end_ns is not None:
            family_frame = IngestDetectorFamilyFrame(
                node_id=normalized_node.id,
                channels=processed,
                sample_rate_hz=frame.sample_rate_hz,
                frame_end_time_ns=buf_end_ns,
                node_position_m=normalized_node.position_m,
                time_quality=frame.time_quality.value,
                relative_trigger_observation=relative_observation,
                broadband_level_open=broadband_level_open,
            )
            async with self._detector_family_lock:
                detector_family_opening = await asyncio.to_thread(
                    self._detector_family_dispatcher.observe_frame, family_frame, broadband_triggered=triggered
                )
        if detector_family_opening is not None:
            triggered = True
            attempt_kind = detector_family_opening.attempt_kind
            center_time_ns = detector_family_opening.candidate.event_time_ns
            wide_array_window = None
            if detector_family_opening.trigger is None:
                # A cadence fix (plan 2D, exact cadence): holds the broadband
                # trigger off for its cooldown like the sidecar's dispatch commit,
                # and is no event trigger for the node.
                trigger = self._same_event_gate.trigger_for(
                    event_time_ns=center_time_ns,
                    node_id=normalized_node.id,
                    node_position_m=normalized_node.position_m,
                    time_quality=frame.time_quality.value,
                )
            else:
                trigger = detector_family_opening.trigger
                response_triggered = True

        if triggered:
            self._trigger_funnel.record_trigger_opened(attempt_kind or broadband_kind)
        else:
            self._trigger_funnel.record_trigger_rejected(
                frame_trigger_rejection_reason(
                    buffer_uses_receipt_time=buffer_uses_receipt_time,
                    broadband_level_open=broadband_level_open,
                    relative_trigger_warming_up=relative_trigger_warming_up,
                    same_sound_rejection=same_sound_rejection,
                )
            )

        env_counts = EnvironmentCounts(
            ingested=1 if environment_sample is not None else 0,
            # Handed to the writer; its failures are counted in metadata_writer_snapshot().
            persisted=1 if persist_environment_sample else 0,
        )

        self._accepted_frame_count += 1
        if self._accepted_frame_count % _INGEST_LOG_INTERVAL_FRAMES == 0:
            _logger.info(
                "Ingest summary: %d frames accepted; last node=%s energy=%.4f triggered=%s",
                self._accepted_frame_count,
                normalized_node.id,
                frame_energy,
                triggered,
            )

        return IngestResult(
            response=IngestFrameResponse(
                accepted=True,
                duplicate=False,
                triggered=response_triggered,
                frame_energy=frame_energy,
                detection_id=None,
                queued_event_id=None,
                queue_depth=0,
            ),
            triggered=triggered,
            event_time_ns=center_time_ns if triggered else None,
            sample_rate_hz=frame.sample_rate_hz if triggered else None,
            source_type=frame.source_type if triggered else None,
            time_quality=frame.time_quality if triggered else None,
            observation_ids=observation_ids,
            environment_counts=env_counts,
            sequence_gap_count=sequence_gap_count,
            trigger=trigger if triggered else None,
            detector_family_opening=detector_family_opening,
            attempt_kind=attempt_kind,
            wide_array_solve_window=wide_array_window,
        )

    def _frame_trigger_levels(
        self, raw_audio: np.ndarray, processed: np.ndarray, sample_rate_hz: int, decoded_full_scale: float
    ) -> tuple[float, float, float | None, FrameChannelLevels | None]:
        """Strongest-channel frame RMS, the level the relative trigger follows
        (that RMS unless it tracks the median channel), the loudest short block
        when that candidate is on, and per-channel levels when the sensor level
        tracker is."""
        frame_energy = trigger_rms(processed)
        relative_trigger_level = (
            frame_energy if self._relative_trigger is None else self._relative_trigger.frame_level_rms(processed, frame_energy)
        )
        channel_levels = (
            None
            if self._sensor_level_tracker is None
            else measure_frame_channel_levels(
                raw_audio,
                processed,
                sample_rate_hz=sample_rate_hz,
                block_seconds=self._sensor_level_tracker.config.event_block_seconds,
                clipping_level=self._sensor_level_tracker.config.clipping_full_scale_fraction * decoded_full_scale,
            )
        )
        if self._relative_trigger_short_block_seconds is None:
            return frame_energy, relative_trigger_level, None, channel_levels
        return (
            frame_energy,
            relative_trigger_level,
            peak_short_block_rms(processed, sample_rate_hz, self._relative_trigger_short_block_seconds),
            channel_levels,
        )

    async def _publish_audio_summary_if_due(
        self,
        *,
        node_id: str,
        sensor_ids: list[str],
        now_ns: int,
        frame_energy: float,
        frame_sequence: int | None,
        source_type: str,
        time_quality: str,
        buffer_uses_receipt_time: bool,
        timing_diagnostics: dict | None = None,
        sequence_gap_count: int = 0,
    ) -> None:
        last_publish_ns = self._last_audio_summary_publish_ns_by_node.get(node_id, 0)
        if now_ns - last_publish_ns < _AUDIO_SUMMARY_PUBLISH_INTERVAL_NS:
            return
        self._last_audio_summary_publish_ns_by_node[node_id] = now_ns

        audio_summary = await self._buffer.summarize_sensors(sensor_ids=sensor_ids, now_ns=now_ns)
        summary = {
            "sensor_count": len(sensor_ids),
            "active_sensor_count": int(audio_summary["active_sensor_count"] or 0),
            "sample_rate_hz": audio_summary["sample_rate_hz"],
            "last_sample_time_ns": audio_summary["last_sample_time_ns"],
            "age_seconds": audio_summary["age_seconds"],
            "rms": audio_summary["rms"],
            "recent_coverage_ratio": audio_summary["recent_coverage_ratio"],
            "recent_missing_ratio": audio_summary["recent_missing_ratio"],
            "recent_max_gap_seconds": audio_summary["recent_max_gap_seconds"],
            "max_buffer_samples": audio_summary["max_buffer_samples"],
            "max_buffer_seconds": audio_summary["max_buffer_seconds"],
            "frame_energy": frame_energy,
            "frame_sequence": frame_sequence,
            "source_type": source_type,
            "time_quality": time_quality,
            "buffer_uses_receipt_time": buffer_uses_receipt_time,
            "status": "live_ingest_process",
        }
        runner_stats = runner_stats_from_timing_diagnostics(timing_diagnostics)
        if runner_stats is not None:
            summary["runner_stats"] = runner_stats
        summary["ingest_health"] = self._ingest_health.observe(
            node_id=node_id,
            sequence_gap_count=sequence_gap_count,
            timing_diagnostics=timing_diagnostics,
        )
        await self._live_ingest_state.record_audio_summary(node_id=node_id, summary=summary)

    @staticmethod
    def _kalman_1d(x: float, p: float, z: float, q: float, r: float) -> tuple[float, float]:
        p += q
        k = p / (p + r)
        return x + k * (z - x), p * (1.0 - k)

    def _has_retained_position_estimate(self, node_id: str) -> bool:
        kde_state = self._position_kde.get(node_id)
        kalman_state = self._position_kalman.get(node_id)
        return (kde_state is not None and kde_state.estimate is not None) or (
            kalman_state is not None and kalman_state.initialized
        )

    def _is_gps_outlier(
        self, state: "_NodePositionKalman", raw_local: tuple[float, float, float]
    ) -> bool:
        gate = self._gps_gate_m
        if gate <= 0.0:
            return False
        return (
            abs(raw_local[0] - state.x) > gate
            or abs(raw_local[1] - state.y) > gate
            or abs(raw_local[2] - state.z) > gate
        )

    def _normalize_node_spec(self, spec: NodeSpec, *, position_filter: str | None = None) -> tuple[NodeSpec, GeoPoint]:
        unrecognized_capabilities = spec.metadata.get("unrecognized_capabilities")
        if (
            spec.id not in self._unknown_capability_warning_node_ids
            and isinstance(unrecognized_capabilities, list)
            and unrecognized_capabilities
        ):
            self._unknown_capability_warning_node_ids.add(spec.id)
            _logger.warning(
                "node %s reported unsupported capabilities that were ignored: %s",
                spec.id,
                ", ".join(str(capability) for capability in unrecognized_capabilities),
            )

        gps_metadata = spec.metadata.get("gps") if isinstance(spec.metadata, dict) else None
        gps_position_source = (
            gps_metadata.get("position_source")
            if isinstance(gps_metadata, dict)
            else spec.metadata.get("position_source") if isinstance(spec.metadata, dict) else None
        )
        has_trusted_gps_position = (
            isinstance(gps_position_source, str)
            and gps_position_source.startswith("gps")
            and gps_position_source != "gps_fallback"
        )
        # A 2D fix solves latitude and longitude only — its altitude is not a
        # measurement. Two co-sited nodes were reporting altitudes 25 m apart
        # because a fix_2d node's altitude was accepted and smoothed like any
        # other axis, becoming the vertical baseline for every track it produced.
        gps_signal = gps_metadata.get("signal") if isinstance(gps_metadata, dict) else None
        has_trusted_gps_altitude = isinstance(gps_signal, str) and gps_signal.strip().lower() == "fix_3d"

        if spec.position_geo is not None:
            raw_local = self._coordinate_frame.geo_to_local(spec.position_geo)
            if has_trusted_gps_position and not has_trusted_gps_altitude:
                # Substitute the last altitude that came from a real 3D fix before
                # any filtering, so the horizontal axes still track normally and the
                # vertical filter state is never advanced by an unmeasured value.
                #
                # A node that has NEVER produced a 3D fix has no measured altitude
                # at all; in "site_origin" mode (default) it is pinned to the site
                # datum (ENU z = 0) rather than feeding raw GGA altitude — which a
                # receiver emits even under a GSA 2D fix — into the filters. On the
                # 2026-08-01 live box that passthrough fabricated a 5.7 m vertical
                # spread between two co-sited nodes on a 7.9 m baseline. "raw" mode
                # restores the legacy passthrough for sites that prefer it.
                retained_altitude_m = self._last_trusted_altitude_m.get(spec.id)
                if retained_altitude_m is None and self._gps_2d_altitude_mode == "site_origin":
                    retained_altitude_m = 0.0
                if retained_altitude_m is not None:
                    raw_local = (raw_local[0], raw_local[1], retained_altitude_m)
                if spec.id not in self._untrusted_altitude_warned_node_ids:
                    self._untrusted_altitude_warned_node_ids.add(spec.id)
                    _logger.warning(
                        "node %s reports GPS signal %r; altitude is not solved by a 2D fix "
                        "and will be held (site datum until a 3D fix is seen) rather than tracked",
                        spec.id,
                        gps_signal,
                    )
            elif has_trusted_gps_position and has_trusted_gps_altitude:
                self._last_trusted_altitude_m[spec.id] = float(raw_local[2])
                self._untrusted_altitude_warned_node_ids.discard(spec.id)
            if has_trusted_gps_position:
                effective_filter = position_filter or ("kalman" if spec.mobility == "mobile" else "kde")
                previous_filter = self._position_filter_by_node.get(spec.id)
                if effective_filter == "kde" and previous_filter not in (None, "kde"):
                    # Returning a relocated node to fixed operation must not blend
                    # its former installation into the new geometry.
                    self._position_kde.pop(spec.id, None)
                    self._kde_rejection_streak.pop(spec.id, None)
                    self._kde_last_sample_monotonic_s.pop(spec.id, None)
                    deleter = getattr(self._storage, "discard_node_position_estimator_checkpoint", None)
                    if callable(deleter):
                        asyncio.create_task(deleter(spec.id))
                self._position_filter_by_node[spec.id] = effective_filter
                if effective_filter == "raw":
                    local_pos = raw_local
                elif (
                    effective_filter == "kde"
                    and isinstance(gps_metadata, dict)
                    and gps_metadata.get("kde_admitted") is False
                ):
                    # Plan 4I: a poor-geometry fix places the node only until the
                    # estimate settles and never enters the averaged reservoir.
                    kde_state = self._position_kde.get(spec.id)
                    local_pos = kde_state.estimate if kde_state and kde_state.estimate is not None else raw_local
                elif effective_filter == "kde":
                    local_pos = self._update_stationary_kde(spec.id, raw_local)
                else:
                    # Kalman remains selectable for either mobility class.
                    is_stationary = spec.mobility == "stationary"
                    q = self._kalman_q_stationary if is_stationary else self._kalman_q
                    state = self._position_kalman.get(spec.id)
                    if state is None or not state.initialized:
                        state = _NodePositionKalman(x=raw_local[0], y=raw_local[1], z=raw_local[2], px=self._kalman_init_p, py=self._kalman_init_p, pz=self._kalman_init_p, initialized=True)
                    elif not (is_stationary and self._is_gps_outlier(state, raw_local)):
                        nx, px = self._kalman_1d(state.x, state.px, raw_local[0], q, self._kalman_r)
                        ny, py = self._kalman_1d(state.y, state.py, raw_local[1], q, self._kalman_r)
                        nz, pz = self._kalman_1d(state.z, state.pz, raw_local[2], q, self._kalman_r)
                        state = _NodePositionKalman(x=nx, y=ny, z=nz, px=px, py=py, pz=pz, initialized=True)
                    self._position_kalman[spec.id] = state
                    local_pos = (state.x, state.y, state.z)
            else:
                # No live GPS fix: retain the most recent estimator output.
                state = self._position_kalman.get(spec.id)
                kde_state = self._position_kde.get(spec.id)
                local_pos = (
                    kde_state.estimate if kde_state and kde_state.estimate is not None
                    else (state.x, state.y, state.z) if state and state.initialized else raw_local
                )
            geo = self._coordinate_frame.local_to_geo(local_pos)
            normalized = spec.model_copy(update={"position_m": local_pos, "position_geo": geo})
            return normalized, geo

        if spec.position_m is not None:
            local_pos = (float(spec.position_m[0]), float(spec.position_m[1]), float(spec.position_m[2]))
            geo = self._coordinate_frame.local_to_geo(local_pos)
            normalized = spec.model_copy(update={"position_m": local_pos, "position_geo": geo})
            return normalized, geo

        raise ValueError("NodeSpec must include position_geo")

    def _update_stationary_kde(self, node_id: str, raw_local: tuple[float, float, float]) -> tuple[float, float, float]:
        state = self._position_kde.setdefault(node_id, StationaryKdeState())
        now = self._position_fix_monotonic_clock()
        last_sample_s = self._kde_last_sample_monotonic_s.get(node_id)
        if last_sample_s is not None and now - last_sample_s < self._kde_sample_interval_seconds:
            # The same fix repeated on another audio frame: neither evidence for
            # the estimate nor, below, another rejection against it.
            return state.estimate or raw_local
        self._kde_last_sample_monotonic_s[node_id] = now
        if state.estimate is not None and self._kde_acceptance_radius_m > 0:
            distance = float(np.linalg.norm(np.asarray(raw_local[:2]) - np.asarray(state.estimate[:2])))
            if distance > self._kde_acceptance_radius_m:
                # Rejecting outliers indefinitely means a node whose estimate is
                # wrong — relocated, or restored from a stale frame — can never
                # recover: every correct fix looks like the outlier. A sustained
                # run of rejections is evidence the estimate is wrong, not the fix.
                streak = self._kde_rejection_streak.get(node_id, 0) + 1
                if streak < self._kde_rejection_streak_reset:
                    self._kde_rejection_streak[node_id] = streak
                    return state.estimate
                _logger.warning(
                    "node %s position estimate rejected %d consecutive fixes (last %.1f m away); "
                    "resetting the estimator and re-converging on live GPS",
                    node_id,
                    streak,
                    distance,
                )
                state = StationaryKdeState()
                self._position_kde[node_id] = state
        self._kde_rejection_streak.pop(node_id, None)
        state.add(raw_local, self._kde_reservoir_capacity)
        state.limit_sample_count(self._kde_sample_count_cap)
        due = (state.seen_count >= self._kde_warmup_fixes and (
            state.estimate is None or state.seen_count - state.last_evaluated_seen_count >= 128
            or now - state.last_evaluated_monotonic_s >= self._kde_recompute_seconds
        ))
        if due and node_id not in self._kde_evaluation_tasks:
            samples = list(state.samples)
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                # Pure-logic callers (not the live audio path) have no event
                # loop; compute deterministically so unit tests remain useful.
                state.estimate, state.horizontal_std_m = compute_stationary_kde(samples, self._kde_bandwidth_m)
                state.last_evaluated_seen_count, state.last_evaluated_monotonic_s = state.seen_count, now
            else:
                self._kde_evaluation_tasks[node_id] = asyncio.create_task(
                    self._evaluate_kde_in_background(node_id, samples), name=f"node-kde-{node_id}"
                )
        self._maybe_checkpoint_kde(node_id, state, now)
        return state.estimate or raw_local

    async def _evaluate_kde_in_background(self, node_id: str, samples: list[tuple[float, float, float]]) -> None:
        try:
            estimate, std = await asyncio.to_thread(compute_stationary_kde, samples, self._kde_bandwidth_m)
            state = self._position_kde.get(node_id)
            if state is not None:
                state.estimate, state.horizontal_std_m = estimate, std
                state.last_evaluated_seen_count, state.last_evaluated_monotonic_s = state.seen_count, self._position_fix_monotonic_clock()
                await self._registry.set_node_position_std_m(
                    node_id, self._reported_position_fix.stationary_position_std_m(std)
                )
                self._maybe_checkpoint_kde(node_id, state, self._position_fix_monotonic_clock(), force=True)
        finally:
            self._kde_evaluation_tasks.pop(node_id, None)

    def _maybe_checkpoint_kde(self, node_id: str, state: StationaryKdeState, now: float, *, force: bool = False) -> None:
        # node_position_estimator_states has a FK onto nodes(id), but the position
        # estimator runs during spec normalization — before the frame's node row is
        # written. Checkpointing a node we have not yet persisted raised
        # IntegrityError inside a storage batch, and a failed commit there leaves
        # the transaction open and stalls every later write.
        if node_id not in self._persisted_node_ids:
            return
        if not force and now - state.last_checkpoint_monotonic_s < self._kde_checkpoint_seconds:
            return
        writer = getattr(self._storage, "upsert_node_position_estimator_state", None)
        if not callable(writer):
            return
        checkpoint_in_flight = self._kde_checkpoint_tasks.get(node_id)
        if checkpoint_in_flight is not None and not checkpoint_in_flight.done():
            # Storage is behind. The due time stays put, so the next tick retries
            # instead of stacking up copies of the reservoir.
            return
        state.last_checkpoint_monotonic_s = now
        # Serializing converts every reservoir sample to geodetic — up to 2048
        # projections, far too much to run inline on the frame path. Copy the
        # reservoir cheaply (a shallow list of tuples) so the conversion can run
        # in a worker thread without racing the appends this path keeps making.
        detached = StationaryKdeState(
            samples=list(state.samples),
            seen_count=state.seen_count,
            estimate=state.estimate,
            horizontal_std_m=state.horizontal_std_m,
            last_evaluated_seen_count=state.last_evaluated_seen_count,
        )
        self._kde_checkpoint_tasks[node_id] = asyncio.create_task(
            self._write_position_checkpoint(node_id, detached, writer), name=f"node-kde-checkpoint-{node_id}"
        )

    async def _write_position_checkpoint(self, node_id: str, state: StationaryKdeState, writer) -> None:
        try:
            payload = await asyncio.to_thread(state.snapshot, self._coordinate_frame)
            await writer(node_id, payload)
        except Exception as exc:  # noqa: BLE001
            # A dropped checkpoint costs averaging history, never correctness: the
            # estimator keeps running in memory and the next tick retries.
            _logger.warning("Position estimator checkpoint failed for node %s: %s", node_id, exc)


# (Supporting dataclasses are defined at the top of the module.)


# ---------------------------------------------------------------------------
# Environment sample extraction (pure logic, no I/O)
# ---------------------------------------------------------------------------


def _decode_audio_frame(
    *,
    samples_b64: str,
    channels: int,
    decoded_audio: np.ndarray | None,
) -> np.ndarray:
    return (
        decode_pcm16le_b64(samples_b64, channels)
        if decoded_audio is None
        else np.asarray(decoded_audio, dtype=np.float32)
    )


def _preprocess_audio_frame(
    audio: np.ndarray,
    sample_rate_hz: int,
    node_id: str,
    preprocessor: AudioPreprocessor,
) -> tuple[np.ndarray, dict[str, float | int]]:
    processed = np.zeros_like(audio, dtype=np.float32)
    for channel_idx in range(audio.shape[0]):
        processed[channel_idx] = preprocessor.process(
            audio[channel_idx],
            sample_rate_hz,
            node_id=node_id,
            channel_idx=channel_idx,
        )
    input_rms = float(np.sqrt(np.mean(np.square(audio), dtype=np.float64) + 1e-12))
    output_rms = float(np.sqrt(np.mean(np.square(processed), dtype=np.float64) + 1e-12))
    input_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    output_peak = float(np.max(np.abs(processed))) if processed.size else 0.0
    return processed, {
        "input_rms": input_rms,
        "output_rms": output_rms,
        "input_peak": input_peak,
        "output_peak": output_peak,
        "observed_level_delta_db": 20.0 * float(np.log10(output_rms / input_rms)) if input_rms > 1e-12 else 0.0,
        "clipping_risk_sample_count": int(np.count_nonzero(np.abs(processed) > 1.0)),
    }


def _extract_environment_sample(
    *,
    request: IngestFrameRequest,
    node: NodeSpec,
    toa_ns: int,
    tor_ns: int,
) -> dict[str, Any] | None:
    """Extract environment data from an ingest request.

    Tries the explicit ``request.environment`` field first, then falls back to
    legacy environment data embedded in node metadata.
    """
    environment: EnvironmentSampleIn | None = request.environment
    timestamp_ns = toa_ns
    temperature_c: float | None = None
    humidity_fraction: float | None = None
    pressure_pa: float | None = None
    wind_speed_mps: float | None = None
    wind_dir_deg: float | None = None
    solar_lux: float | None = None
    metadata: dict[str, Any] = {}

    if environment is not None and environment.has_any_measurement():
        timestamp_ns = environment.timestamp_ns or toa_ns
        temperature_c = environment.temperature_c
        humidity_fraction = environment.humidity_fraction
        pressure_pa = environment.pressure_pa
        wind_speed_mps = environment.wind_speed_mps
        wind_dir_deg = environment.wind_dir_deg
        solar_lux = environment.solar_lux
        if environment.source:
            metadata["source"] = environment.source
        if environment.metadata:
            metadata.update(environment.metadata)
    else:
        from_metadata = _extract_environment_from_node_metadata(node.metadata)
        if from_metadata is None:
            return None
        temperature_c = from_metadata.get("temperature_c")
        humidity_fraction = from_metadata.get("humidity_fraction")
        pressure_pa = from_metadata.get("pressure_pa")
        wind_speed_mps = from_metadata.get("wind_speed_mps")
        wind_dir_deg = from_metadata.get("wind_dir_deg")
        solar_lux = from_metadata.get("solar_lux")
        metadata = from_metadata.get("metadata", {})

    if all(
        value is None
        for value in (
            temperature_c,
            humidity_fraction,
            pressure_pa,
            wind_speed_mps,
            wind_dir_deg,
            solar_lux,
        )
    ):
        return None

    if humidity_fraction is not None:
        humidity_fraction = max(0.0, min(1.0, float(humidity_fraction)))
    metadata.setdefault("tor_ns", tor_ns)

    return {
        "node_id": node.id,
        "timestamp_ns": timestamp_ns,
        "temperature_c": temperature_c,
        "humidity_fraction": humidity_fraction,
        "pressure_pa": pressure_pa,
        "wind_speed_mps": wind_speed_mps,
        "wind_dir_deg": wind_dir_deg,
        "solar_lux": solar_lux,
        "metadata": metadata,
        "location_m": node.position_m,
    }


def _extract_environment_from_node_metadata(metadata: dict[str, Any]) -> dict[str, Any] | None:
    """Extract environment fields from legacy node metadata dicts."""
    root = metadata if isinstance(metadata, dict) else {}
    nested = root.get("environment")
    env = nested if isinstance(nested, dict) else {}

    def _value(keys: tuple[str, ...]) -> float | None:
        for key in keys:
            candidate = _coerce_float(env.get(key))
            if candidate is not None:
                return candidate
        for key in keys:
            candidate = _coerce_float(root.get(key))
            if candidate is not None:
                return candidate
        return None

    temperature_c = _value(("temperature_c", "temp_c"))
    humidity_fraction = _value(("humidity_fraction",))
    if humidity_fraction is None:
        humidity_raw = _value(("humidity", "humidity_percent"))
        if humidity_raw is not None:
            humidity_fraction = humidity_raw / 100.0 if humidity_raw > 1.0 else humidity_raw

    pressure_pa = _value(("pressure_pa",))
    wind_speed_mps = _value(("wind_speed_mps",))
    wind_dir_deg = _value(("wind_dir_deg",))
    solar_lux = _value(("solar_lux",))

    if all(
        value is None
        for value in (
            temperature_c,
            humidity_fraction,
            pressure_pa,
            wind_speed_mps,
            wind_dir_deg,
            solar_lux,
        )
    ):
        return None

    source = (
        env.get("temperature_source")
        or root.get("temperature_source")
        or env.get("source")
        or root.get("source")
    )
    out_meta: dict[str, Any] = {"ingest": "node_metadata"}
    if isinstance(source, str) and source.strip():
        out_meta["source"] = source.strip()
    return {
        "temperature_c": temperature_c,
        "humidity_fraction": humidity_fraction,
        "pressure_pa": pressure_pa,
        "wind_speed_mps": wind_speed_mps,
        "wind_dir_deg": wind_dir_deg,
        "solar_lux": solar_lux,
        "metadata": out_meta,
    }


def _coerce_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _buffer_timestamps_for_frame(
    *,
    frame_start_time_ns: int,
    frame_end_time_ns: int | None,
    sample_count: int,
    sample_rate_hz: int,
    time_quality: TimeQuality,
    server_received_ns: int,
    allow_receipt_time_fallback: bool = False,
) -> tuple[int, int | None, bool]:
    # Receipt-time fallback (debug audio only). When the firmware reports
    # FREE_RUNNING time quality *and* declares gps_optional *and* its clock is
    # skewed past trust (core/cross_node_timing_trust.py), the frame is placed
    # at server receipt so debug audio stays playable while the node lacks a
    # GPS/NTP lock. Such frames open no localization trigger.
    #
    # TDOA: every FREE_RUNNING node skewed past trust — re-timed here or not —
    # is flagged in its clock evidence and joins no cross-node TDOA pair on
    # either ingest path; its within-node bearings and gain-corrected
    # amplitude ratios stay (one clock cancels inside a pair). The sidecar
    # never re-times a frame that carries a timestamp; that difference now
    # only moves debug audio, not what localization admits.
    duration_ns = int(round((sample_count / sample_rate_hz) * 1_000_000_000))
    if (
        allow_receipt_time_fallback
        and time_quality == TimeQuality.FREE_RUNNING
        and node_clock_skew_exceeds_trust(frame_start_time_ns, server_received_ns)
    ):
        start_ns = max(1, server_received_ns - duration_ns)
        return start_ns, server_received_ns, True
    return frame_start_time_ns, frame_end_time_ns, False
