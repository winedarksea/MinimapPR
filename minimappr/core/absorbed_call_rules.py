"""Alert rules for calls that an entity's existing report absorbed.

Such a call is only merged into the stored row: it is not stored, broadcast or
published again. It can still be the first call an alert rule accepts (louder,
or a better label), so it meets the rules, and nothing else.

These calls have their own bounded queue and worker. They never take a slot from
a surfaced detection in the rules queue, and classification never waits for
them: when the queue is full the call gives way and the drop is counted. Only
offline replay, where every stage waits instead of dropping, waits here too.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from minimappr.classifiers.coyote_score import coyote_score_from_features
from minimappr.core.fusion_stage_carriers import LocalizedCandidate
from minimappr.core.heard_call_evidence import HeardCallEvidence
from minimappr.models import DetectionEvent, TrackState

if TYPE_CHECKING:
    from minimappr.core.classification_orchestrator import ClassifiedResult
    from minimappr.core.entity_reporting_coordinator import EntityReportingCoordinator
    from minimappr.core.fusion_node import FusionNode

ABSORBED_CALL_QUEUE_FULL_DROP_REASON = "absorbed_call_queue_full"
ABSORBED_CALL_ABANDONED_DROP_REASON = "absorbed_call_abandoned_at_shutdown"


@dataclass(frozen=True, slots=True)
class _AbsorbedCall:
    candidate_id: str
    detection: DetectionEvent
    track: TrackState | None
    entity_id: str
    evidence: HeardCallEvidence


class AbsorbedCallRuleQueue:
    def __init__(
        self, host: "FusionNode", *, entity_reporting: "EntityReportingCoordinator", max_queued_calls: int
    ) -> None:
        self._host = host
        self._entity_reporting = entity_reporting
        self._queue: asyncio.Queue[_AbsorbedCall] = asyncio.Queue(maxsize=max_queued_calls)
        self._worker: asyncio.Task | None = None

    @property
    def queued_call_count(self) -> int:
        return self._queue.qsize()

    @property
    def max_queued_calls(self) -> int:
        return self._queue.maxsize

    @property
    def busy(self) -> bool:
        """True while a call is queued or being evaluated."""
        return self._queue._unfinished_tasks > 0

    def start(self) -> None:
        if self._worker is None:
            self._worker = asyncio.create_task(self._work(), name="fusion-absorbed-call-rules")

    async def join(self) -> None:
        await self._queue.join()

    async def stop(self, *, drain_timeout_seconds: float) -> None:
        worker, self._worker = self._worker, None
        if worker is None:
            return
        try:
            await asyncio.wait_for(self._queue.join(), timeout=drain_timeout_seconds)
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
            while not self._queue.empty():
                self._record_drop(self._queue.get_nowait(), ABSORBED_CALL_ABANDONED_DROP_REASON)
                self._queue.task_done()

    async def submit(
        self,
        *,
        product: LocalizedCandidate,
        classified: "ClassifiedResult",
        report: DetectionEvent,
        entity_id: str,
        track: TrackState | None,
        source_node_id: str | None,
        reporting_modality: str,
        spatial_display_mode: str,
        position_m: tuple[float, float, float],
        position_covariance_m2: list[list[float]] | None,
        audio_quality: dict[str, Any],
    ) -> None:
        host = self._host
        event_time_ns = product.candidate.event_time_ns
        position_geo = host.coordinate_frame.local_to_geo(position_m)
        zone_ids = await host.zone_matcher.match_geo_point(
            lat=position_geo.lat, lon=position_geo.lon, now_ns=event_time_ns
        )
        # Where the call itself was heard, under the id of the stored row an alert must link to.
        detection = report.model_copy(
            update={
                "timestamp_ns": event_time_ns,
                "source_type": product.candidate.source_type,
                "source_node_id": source_node_id,
                "reporting_modality": reporting_modality,
                "spatial_display_mode": spatial_display_mode,
                "position_m": position_m,
                "position_geo": position_geo,
                "position_covariance_m2": position_covariance_m2,
                "zone_ids": zone_ids,
                "label": classified.classification.label,
                "label_id": classified.label_id,
                "label_category": classified.label_category,
                "iff_category": classified.iff_category,
                "label_confidence": classified.classification.confidence,
                "candidate_score": coyote_score_from_features(classified.classification.features),
            }
        )
        # Nothing stores this call: its audio exists only here, until the rules have seen it.
        evidence = host.alert_evidence.capture(
            product=product,
            classified=classified,
            reporting_modality=reporting_modality,
            spatial_display_mode=spatial_display_mode,
            position_m=position_m,
            source_node_id=source_node_id,
            audio_quality=audio_quality,
            # Judged where the call was heard; the rules may place it at its animal, in another zone.
            suppressed_by_zone=host._suppressed_by_loaded_zones(detection),
        )
        call = _AbsorbedCall(
            candidate_id=product.candidate.id, detection=detection, track=track, entity_id=entity_id, evidence=evidence
        )
        if host.fusion_config.offline_replay_mode:
            await self._queue.put(call)
            return
        try:
            self._queue.put_nowait(call)
        except asyncio.QueueFull:
            self._record_drop(call, ABSORBED_CALL_QUEUE_FULL_DROP_REASON)

    def _record_drop(self, call: _AbsorbedCall, reason: str) -> None:
        self._host._record_silent_drop(
            stage="rules",
            reason=reason,
            candidate_id=call.candidate_id,
            event_time_ns=call.detection.timestamp_ns,
            source_node_id=call.detection.source_node_id,
        )

    async def _work(self) -> None:
        while True:
            call = await self._queue.get()
            try:
                await self._evaluate(call)
            except asyncio.CancelledError:  # only ``stop`` cancels, after its drain time ran out
                self._record_drop(call, ABSORBED_CALL_ABANDONED_DROP_REASON)
                raise
            except Exception as exc:  # noqa: BLE001 - recorded; the next call must still be evaluated
                self._host._metrics.rules_failures += 1
                self._host._record_worker_exception(stage="rules", exc=exc)
            finally:
                self._queue.task_done()

    async def _evaluate(self, call: _AbsorbedCall) -> None:
        # The same filter surfaced detections pass before they reach the rules.
        if call.detection.label == "unknown" and call.detection.label_confidence == 0.0:
            return
        await self._host.zone_matcher.refresh_if_due(now_ns=call.detection.timestamp_ns)
        await self._entity_reporting.on_call_absorbed(
            detection=call.detection, track=call.track, entity_id=call.entity_id, evidence=call.evidence
        )
