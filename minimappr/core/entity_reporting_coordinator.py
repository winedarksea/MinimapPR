"""Field Mode W3-entity: glue between FusionNode and the bird-entity registry.

FusionNode calls three seams, all off the ingest hot path (classification and
rules workers):

1. ``decide`` (pre-assembly, instead of ``ReportingFusionPolicy.decide``) for
   detections whose category ``applies_to``; absorbed bouts emit an entity
   event and no detection. ``on_call_absorbed`` still shows them to the alert
   rules.
2. ``on_detection_surfaced`` (rules stage, after every existing surfacing
   filter — zone suppression, hidden/sub-display, unknown/0.0) observes the
   detection into its entity, emits the entity event and shows it to the alert
   rules now or after the grace window. Each rule alerts once per entity.
   ``_evaluate_call`` is the one place that decides how a rule sees a call.
3. ``list_entities`` for ``GET /api/v1/entities``.

A maintenance task expires entities and steps them back (track expiry,
uncertainty growth, staleness). Its clock is event time advanced by wall time
since the last detection, so replayed bundles (past timestamps) age correctly.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable

from minimappr.core.assembly_track_resolution import resolve_detection_track
from minimappr.core.bird_entity_absorption_geometry import forget_fixes_since
from minimappr.core.bird_entity_model import BirdEntityRecord, Vec3
from minimappr.core.bird_entity_projection import bird_entity_event_payload, bird_entity_to_model
from minimappr.core.bird_entity_registry import (
    BirdEntityChange,
    BirdEntityObservation,
    BirdEntityRegistry,
)
from minimappr.core.entity_reporting_config import EntityReportingConfig
from minimappr.core.entity_reporting_policy import EntityReportingPolicy
from minimappr.core.entity_rule_evidence import call_located_by_report
from minimappr.core.heard_call_evidence import HeardCall, HeardCallEvidence
from minimappr.core.notification_grace_window import NotificationGraceWindow
from minimappr.core.reporting_fusion import ReportingDecision
from minimappr.core.track_perched_relocation import RelocationRevert
from minimappr.models import BirdEntityListResponse, DetectionEvent, TrackState

_logger = logging.getLogger(__name__)

LiveCallback = Callable[[dict], Awaitable[None]]
# (detection, track, used-up rule ids, the call's own evidence): see
# ``notification_grace_window.EvaluateCallCallback``.
FireRulesCallback = Callable[[DetectionEvent, TrackState | None, set[str], HeardCallEvidence | None], Awaitable[None]]
ZoneSuppressionCheck = Callable[[DetectionEvent], bool]


class EntityReportingCoordinator:
    def __init__(
        self,
        *,
        config: EntityReportingConfig,
        storage: Any,
        node_registry: Any,
        tracker: Any,
        live_callback: LiveCallback,
        coordinate_frame_getter: Callable[[], Any],
        fire_rules: FireRulesCallback,
        canonical_label: Callable[[str], str] | None = None,
        wall_clock_ns: Callable[[], int] = time.time_ns,
        registry: BirdEntityRegistry | None = None,
        suppressed_by_zone: ZoneSuppressionCheck | None = None,
    ) -> None:
        self._config = config
        self._fire_rules = fire_rules
        self._suppressed_by_zone = suppressed_by_zone or (lambda detection: False)
        # The latest surfaced fix per entity: where its unlocalized calls are placed for rules.
        self._located_report_by_entity_id: dict[str, DetectionEvent] = {}
        self._node_registry = node_registry
        self._tracker = tracker
        self._live_callback = live_callback
        self._coordinate_frame_getter = coordinate_frame_getter
        self._canonical_label = canonical_label or (lambda label: label)
        self._wall_clock_ns = wall_clock_ns
        self.registry = registry or BirdEntityRegistry(config)
        self.policy = EntityReportingPolicy(
            storage=storage, registry=self.registry, canonical_label=self._canonical_label
        )
        self.grace_window = NotificationGraceWindow(
            grace_seconds=config.notification_grace_seconds, evaluate_call=self._evaluate_call
        )
        self._last_event_time_ns: int | None = None
        self._wall_ns_at_last_event: int = 0
        self._maintenance_task: asyncio.Task | None = None
        self.event_counts: dict[str, int] = {}
        self.relocation_revert_fixes_released = 0
        # Field Mode S-fixes integration: the entity follows its bound track's
        # perched hops, so it must also hear when the tracker undoes one.
        add_listener = getattr(tracker, "add_relocation_revert_listener", None)
        if config.absorption_covariance_gate_enabled and callable(add_listener):
            add_listener(self._on_relocation_reverted)

    @property
    def config(self) -> EntityReportingConfig:
        return self._config

    def applies_to(self, label_category: str | None) -> bool:
        return self._config.applies_to(label_category)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        if self._maintenance_task is None:
            self._maintenance_task = asyncio.create_task(self._maintenance_loop(), name="entity-maintenance")

    async def stop(self) -> None:
        task, self._maintenance_task = self._maintenance_task, None
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await self.grace_window.stop()

    async def _maintenance_loop(self) -> None:
        while True:
            await asyncio.sleep(self._config.maintenance_interval_seconds)
            try:
                await self.maintain_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - keep the loop alive; log loudly
                _logger.exception("entity maintenance failed")

    # ------------------------------------------------------------------
    # Seams
    # ------------------------------------------------------------------

    async def decide(
        self,
        *,
        event_time_ns: int,
        source_node_id: str | None,
        label: str,
        reporting_modality: str,
        spatial_display_mode: str,
        branch_details: dict[str, Any],
        localization_position_m: Vec3 | None,
        below_display_threshold: bool,
        localization_position_covariance_m2: list[list[float]] | None = None,
        localization_range_projection_mode: str | None = None,
    ) -> ReportingDecision:
        self._note_event_time(event_time_ns)
        node_positions = await self._node_positions()
        decision, change = await self.policy.decide(
            event_time_ns=event_time_ns,
            source_node_id=source_node_id,
            reporting_node_position_m=node_positions.get(source_node_id or ""),
            label=label,
            reporting_modality=reporting_modality,
            spatial_display_mode=spatial_display_mode,
            branch_details=branch_details,
            localization_position_m=localization_position_m,
            below_display_threshold=below_display_threshold,
            localization_position_covariance_m2=localization_position_covariance_m2,
            localization_range_projection_mode=localization_range_projection_mode,
        )
        if change is not None:
            await self._emit(change)
        return decision

    async def feed_absorbed_bout_to_tracker(self, *, entity_id: str, **resolve_kwargs: Any) -> TrackState | None:
        """An absorbed (unpositioned) bout skips assembly, but the tracker still
        gets it: W2 partial binding updates the bound track's species belief and
        nudges its position. Same decision function assembly uses."""
        if self._tracker is None:
            return None
        resolution = await resolve_detection_track(
            tracker=self._tracker,
            registry=self._node_registry,
            spatial_display_mode="node_only",
            suppressed_by_zone=False,
            **resolve_kwargs,
        )
        track = resolution.track
        entity = self.registry.get(entity_id)
        if track is not None and entity is not None and entity.track_id == track.id:
            self.registry.refresh_species_from_track(entity, track)
        return track

    async def on_detection_surfaced(
        self,
        *,
        detection: DetectionEvent,
        track: TrackState | None,
        entity_id: str | None,
        evidence: HeardCallEvidence | None = None,
    ) -> None:
        """Observe a surfaced detection and show it to the alert rules (grace-aware)."""
        self._note_event_time(detection.timestamp_ns)
        node_positions = await self._node_positions()
        observation = BirdEntityObservation(
            event_time_ns=detection.timestamp_ns,
            label=self._canonical_label(detection.label),
            confidence=float(detection.label_confidence),
            label_category=detection.label_category,
            spatial_display_mode=detection.spatial_display_mode,
            reporting_node_id=detection.source_node_id,
            reporting_node_position_m=node_positions.get(detection.source_node_id or ""),
            detection_position_m=tuple(detection.position_m),  # type: ignore[arg-type]
            detection_covariance_m2=detection.position_covariance_m2,
            detection_id=detection.id,
            track=track,
        )
        change = self.registry.observe(observation, preferred_entity_id=entity_id)
        entity = change.entity
        if change.uses_observed_fix and _is_localized(detection):
            self._located_report_by_entity_id[entity.entity_id] = detection
        await self._emit(change)
        await self._show_to_rules(entity, HeardCall(detection, evidence), track)

    async def on_call_absorbed(
        self,
        *,
        detection: DetectionEvent,
        track: TrackState | None,
        entity_id: str,
        evidence: HeardCallEvidence | None = None,
    ) -> None:
        """An absorbed call can still be the first one a rule accepts (louder, or a new label)."""
        entity = self.registry.get(entity_id)
        if entity is None:
            return
        # Only the entity's own track is known to be stored, which an alert row needs.
        entity_track = track if track is not None and track.id == entity.track_id else None
        if _is_localized(detection):
            # Bearing evidence: absorbed because the animal's own fix is the better one.
            detection = self._at_known_position(entity, detection)
        await self._show_to_rules(entity, HeardCall(detection, evidence), entity_track)

    async def _show_to_rules(self, entity: BirdEntityRecord, call: HeardCall, track: TrackState | None) -> None:
        grace = self.grace_window
        detection = call.detection
        placed = detection if _is_localized(detection) else self._at_known_position(entity, detection)
        if not (entity.is_spatial and _is_localized(placed)):
            await grace.hold_or_fire(entity.entity_id, call, track)
        elif not await grace.release_for_spatial(entity.entity_id, call, track):
            await grace.notify_now(entity.entity_id, call, track)

    async def _evaluate_call(
        self, entity_id: str, call: HeardCall, track: TrackState | None, used_up_rule_ids: set[str]
    ) -> None:
        """Show one call to the rules as its animal stands now.

        Calls of one entity arrive from several tasks. Nothing is awaited between
        reading the entity and evaluating, so no other call can come in between
        and no lock is needed that a slow alert action could hold.
        """
        entity = self.registry.get(entity_id)
        detection = call.detection
        if entity is not None and not _is_localized(detection):
            detection = self._at_known_position(entity, detection)
        # Checked here because the call may have moved into another zone, or carry
        # another label than the report whose zone check already passed.
        if self._suppressed_by_zone(detection):
            return
        await self._fire_rules(detection, track, used_up_rule_ids, call.evidence)

    def _at_known_position(self, entity: BirdEntityRecord, call: DetectionEvent) -> DetectionEvent:
        report = self._located_report_by_entity_id.get(entity.entity_id)
        if report is None or not entity.is_spatial:
            return call
        return call_located_by_report(call=call, report=report)

    async def maintain_once(self, now_ns: int | None = None) -> list[BirdEntityChange]:
        if now_ns is None:
            if self._last_event_time_ns is None:
                return []
            now_ns = self._last_event_time_ns + (self._wall_clock_ns() - self._wall_ns_at_last_event)
        visible_tracks = None
        if self._tracker is not None:
            visible_tracks = {track.id: track for track in await self._tracker.snapshot()}
        changes = self.registry.maintain(now_ns, visible_tracks)
        for change in changes:
            if change.kind == "expired":
                self.grace_window.forget(change.entity.entity_id)
            await self._emit(change)
        live_entities = self.registry.entities()
        self.grace_window.retain_only({entity.entity_id for entity in live_entities})
        # An entity that stepped back lost its position; a later one needs a new fix.
        located_entity_ids = {entity.entity_id for entity in live_entities if entity.is_spatial}
        for entity_id in self._located_report_by_entity_id.keys() - located_entity_ids:
            del self._located_report_by_entity_id[entity_id]
        return changes

    async def list_entities(self) -> BirdEntityListResponse:
        local_to_geo = self._local_to_geo()
        return BirdEntityListResponse(
            enabled=True,
            generated_ns=self._wall_clock_ns(),
            entities=[
                bird_entity_to_model(
                    entity,
                    local_to_geo=local_to_geo,
                    sigma_multiplier=self._config.uncertainty_sigma_multiplier,
                )
                for entity in self.registry.entities()
            ],
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _on_relocation_reverted(self, revert: RelocationRevert) -> None:
        """The track's post-hop fixes were another bird: release them from its entity
        so they no longer contradict this bird's own fixes (concurrency check)."""
        entity = self.registry.entity_for_track(revert.track_id)
        if entity is None:
            return
        self.relocation_revert_fixes_released += forget_fixes_since(entity, revert.hop_time_ns)
        report = self._located_report_by_entity_id.get(entity.entity_id)
        if report is not None and report.timestamp_ns >= revert.hop_time_ns:
            del self._located_report_by_entity_id[entity.entity_id]

    def _note_event_time(self, event_time_ns: int) -> None:
        if self._last_event_time_ns is None or event_time_ns >= self._last_event_time_ns:
            self._last_event_time_ns = int(event_time_ns)
            self._wall_ns_at_last_event = self._wall_clock_ns()

    async def _node_positions(self) -> dict[str, Vec3]:
        if self._node_registry is None:
            return {}
        nodes = await self._node_registry.list_nodes()
        return {
            node.spec.id: tuple(float(v) for v in node.spec.position_m[:3])  # type: ignore[misc]
            for node in nodes
            if node.spec.position_m is not None
        }

    def _local_to_geo(self):
        frame = self._coordinate_frame_getter() if self._coordinate_frame_getter else None
        return getattr(frame, "local_to_geo", None)

    async def _emit(self, change: BirdEntityChange) -> None:
        self.event_counts[change.kind] = self.event_counts.get(change.kind, 0) + 1
        payload = bird_entity_event_payload(
            change,
            local_to_geo=self._local_to_geo(),
            sigma_multiplier=self._config.uncertainty_sigma_multiplier,
            server_time_ns=self._wall_clock_ns(),
        )
        await self._live_callback(payload)


def _is_localized(detection: DetectionEvent) -> bool:
    return detection.reporting_modality == "localized"


def build_entity_reporting_coordinator(
    *,
    settings: Any,
    storage: Any,
    node_registry: Any,
    tracker: Any,
    live_callback: LiveCallback,
    coordinate_frame_getter: Callable[[], Any],
    fire_rules: FireRulesCallback,
    taxonomy_provider: Any = None,
    suppressed_by_zone: ZoneSuppressionCheck | None = None,
) -> EntityReportingCoordinator | None:
    """None unless ``entity_reporting_enabled`` is literally True (flag off = legacy path)."""
    if getattr(settings, "entity_reporting_enabled", False) is not True:
        return None
    resolver = getattr(taxonomy_provider, "canonical_label", None)
    return EntityReportingCoordinator(
        config=settings.entity_reporting_config(),
        storage=storage,
        node_registry=node_registry,
        tracker=tracker,
        live_callback=live_callback,
        coordinate_frame_getter=coordinate_frame_getter,
        fire_rules=fire_rules,
        canonical_label=(lambda label: str(resolver(label))) if callable(resolver) else None,
        suppressed_by_zone=suppressed_by_zone,
    )
