"""Give a sidecar render's labels to the onset clusters it heard (use-case plan 1F).

Python direct ingest classifies each onset cluster's own window and attributes
its labels (``onset_cluster_attribution_stage.py``). On the sidecar path the
clusters arrive as event-only solves (one ``localization_result`` each,
``api/rust_onset_cluster_manifest.py``) and a later survey render carries the
audio and its labels. This collaborator, flag ``onset_attribution_enabled``
(default off), mirrors the Python flow on that render:

1. the render's labels, time-bound (``core/time_bound_label_fanout.py``), bind to
   the clusters this render's node classifies whose onsets fall in each label's
   span;
2. each bound cluster gets the render clip cut to its labels' span and the best
   bound label, then ``OnsetClusterAttributor.attribute`` (the same code Python
   direct runs) with evidence measured on the render audio: siblings with an
   onset in that span are interferers, masked for the LOCO rerun;
3. with ``onset_window_label_reconciliation_enabled`` the window's siblings,
   all available at once here, are reconciled
   (``reconcile_window_classifications``).

Only the render node's band SNR exists on this path, so the SNR-gradient tier
never settles a contested cluster (no cross-node spreading fit): LOCO decides
or the cluster stays unlabelled. Event and continuous-source clips
(``clip_kind = event`` / ``continuous``) bind to their own solve and never
come here. A render whose labels bind no cluster is
reported exactly as before; one whose top label binds no cluster also keeps
its own detection.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from minimappr.api.classifier_render_clip_contract import ClassifierClipKind
from minimappr.classifiers.embedding_codec import strip_compact_embeddings
from minimappr.api.rust_dsp_manifests import LocalizedClassifierRenderRequest
from minimappr.api.rust_onset_cluster_manifest import (
    OnsetClusterSolve,
    OnsetClusterWindowRegistry,
    onset_cluster_solve_from_request,
)
from minimappr.core.bounded_recent_ids import BoundedRecentIds
from minimappr.core.localized_render_handoff_hooks import HandoffSolveGeometry
from minimappr.core.onset_cluster_attribution import ClusterAttributionContext
from minimappr.core.onset_cluster_attribution_evidence import ClusterAttributionEvidence, ClusterOnsetArrival
from minimappr.core.onset_cluster_echo_checks import node_band_snr_db
from minimappr.core.onset_detection import SubbandHistory, build_subband_history
from minimappr.core.onset_window_label_reconciliation import reconcile_window_classifications
from minimappr.core.time_bound_label_fanout import (
    OnsetBindingTarget,
    TimeBoundLabel,
    bind_labels_to_targets,
    bound_span_seconds,
    classification_for_bound_labels,
    time_bound_labels_from_classification,
)
from minimappr.models import NodeSpec

if TYPE_CHECKING:  # pragma: no cover - import cycle guard
    from minimappr.core.classification import ClassifiedResult
    from minimappr.core.fusion_stage_carriers import LocalizedCandidate
    from minimappr.core.onset_cluster_attribution_stage import OnsetClusterAttributor

NANOSECONDS_PER_SECOND = 1_000_000_000
ONSET_CLUSTER_FEATURE_KEY = "onset_cluster"
# Stored in feature_summary; part of the canonical-row unique index (storage/db.py),
# so two clusters' rows of one label and window never collide.
REPORT_WINDOW_DISCRIMINATOR_FEATURE_KEY = "report_window_discriminator"


@dataclass(slots=True)
class PlacedOnsetClusterSolve:
    """An onset-cluster solve after the handoff placed and gated it (``observe_event_solve``)."""

    cluster: OnsetClusterSolve
    node: NodeSpec
    geometry: HandoffSolveGeometry
    localized_product: "LocalizedCandidate"
    capability_tier: str
    rust_extra_features: dict[str, Any]

    @property
    def solve_id(self) -> str:
        return self.cluster.solve_id

    @property
    def position_m(self) -> np.ndarray:
        return np.asarray(self.localized_product.localization_branch.localization_position_m, dtype=np.float64)


@dataclass(slots=True)
class RenderLabelAssignment:
    """One detection a render yields: on a cluster's solve, or (``placed is None``) its own."""

    placed: PlacedOnsetClusterSolve | None
    classified: "ClassifiedResult"


@dataclass(frozen=True, slots=True)
class SidecarAttributionSettings:
    attribution_enabled: bool
    window_reconciliation_enabled: bool
    min_secondary_label_confidence: float
    max_remembered_solves: int
    subband_count: int
    subband_hop_seconds: float
    subband_band_min_hz: float
    subband_band_max_hz: float
    snr_frame_seconds: float
    shared_onset_max_lag_seconds: float
    loco_lookback_seconds: float

    @classmethod
    def from_settings(cls, settings: Any) -> "SidecarAttributionSettings":
        onset = settings.onset_srp_clustering_config()
        return cls(
            attribution_enabled=bool(settings.onset_attribution_enabled),
            window_reconciliation_enabled=bool(
                settings.onset_attribution_enabled and settings.onset_window_label_reconciliation_enabled
            ),
            min_secondary_label_confidence=float(settings.detection_min_confidence),
            # Same bound the handoff uses to remember processed solve ids.
            max_remembered_solves=int(settings.position_observation_solve_id_memory_max_entries),
            subband_count=onset.subband_count,
            subband_hop_seconds=onset.hop_seconds,
            subband_band_min_hz=onset.band_min_hz,
            subband_band_max_hz=onset.band_max_hz,
            snr_frame_seconds=onset.frame_seconds,
            shared_onset_max_lag_seconds=onset.echo_max_lag_seconds,
            loco_lookback_seconds=float(settings.onset_attribution_loco_mask_max_seconds),
        )


@dataclass(frozen=True, slots=True)
class _RenderClip:
    payload: LocalizedClassifierRenderRequest
    audio: np.ndarray
    start_ns: int

    @property
    def sample_rate_hz(self) -> int:
        return int(self.payload.sample_rate_hz)

    @property
    def duration_seconds(self) -> float:
        return self.audio.size / self.sample_rate_hz

    def seconds_of(self, time_ns: int) -> float:
        return (time_ns - self.start_ns) / NANOSECONDS_PER_SECOND

    def sample_of(self, time_ns: int) -> int:
        return int(round(self.seconds_of(time_ns) * self.sample_rate_hz))


def render_clip_start_ns(payload: LocalizedClassifierRenderRequest) -> int | None:
    """Packet time of the render clip's first sample (``clip_start_ns``, else ``render_start_ns``)."""
    return payload.clip_start_ns if payload.clip_start_ns is not None else payload.render_start_ns


class SidecarOnsetClusterAttribution:
    def __init__(
        self,
        config: SidecarAttributionSettings,
        *,
        attributor_provider: Callable[[], "OnsetClusterAttributor | None"],
        relabel: Callable[..., Any],
    ) -> None:
        """``attributor_provider`` returns the attributor bound to the current
        orchestrator; ``relabel`` is ``ClassificationOrchestrator.relabel_classified_result``
        (looked up per call by the caller, so a replaced orchestrator applies)."""
        self.config = config
        self._attributor_provider = attributor_provider
        self._relabel = relabel
        self._windows = OnsetClusterWindowRegistry(config.max_remembered_solves)
        self._placed_by_solve_id: OrderedDict[str, PlacedOnsetClusterSolve] = OrderedDict()
        # A cluster is labelled by the first render that covers it (survey renders overlap).
        self._labelled_solve_ids = BoundedRecentIds(config.max_remembered_solves)

    @property
    def enabled(self) -> bool:
        return self.config.attribution_enabled

    def note_placed_event_solve(
        self,
        *,
        payload: LocalizedClassifierRenderRequest,
        node: NodeSpec,
        geometry: HandoffSolveGeometry,
        localized_product: "LocalizedCandidate",
        capability_tier: str,
        rust_extra_features: dict[str, Any],
    ) -> bool:
        """Remember a placed onset-cluster event solve; False when it is not one (or off)."""
        if not self.enabled or localized_product.localization_branch is None:
            return False
        cluster = onset_cluster_solve_from_request(payload)
        if cluster is None:
            return False
        self._windows.record(cluster)
        self._placed_by_solve_id[cluster.solve_id] = PlacedOnsetClusterSolve(
            cluster=cluster,
            node=node,
            geometry=geometry,
            localized_product=localized_product,
            capability_tier=capability_tier,
            rust_extra_features=dict(rust_extra_features),
        )
        while len(self._placed_by_solve_id) > self.config.max_remembered_solves:
            self._placed_by_solve_id.popitem(last=False)
        return True

    async def assign_render_labels(
        self,
        payload: LocalizedClassifierRenderRequest,
        classified: "ClassifiedResult",
        normalized_audio: np.ndarray,
    ) -> list[RenderLabelAssignment] | None:
        """The render's detections, one per labelled cluster (plus its own when its
        top label bound no cluster); ``None`` = report the render as before."""
        if not self.enabled or payload.clip_kind is not ClassifierClipKind.SURVEY:
            return None
        clip_start_ns = render_clip_start_ns(payload)
        if clip_start_ns is None or payload.sample_rate_hz <= 0 or normalized_audio.size == 0:
            return None
        clip = _RenderClip(payload=payload, audio=np.asarray(normalized_audio, dtype=np.float32), start_ns=clip_start_ns)
        clip_end_ns = clip_start_ns + int(round(clip.duration_seconds * NANOSECONDS_PER_SECOND))
        placed = [
            self._placed_by_solve_id[cluster.solve_id]
            for cluster in self._windows.clusters_with_onset_in(
                clip_start_ns, clip_end_ns, classifying_node_id=payload.node.id
            )
            if cluster.solve_id in self._placed_by_solve_id
        ]
        if not placed:
            return None
        labels = time_bound_labels_from_classification(
            classified.classification,
            clip_duration_seconds=clip.duration_seconds,
            min_secondary_confidence=self.config.min_secondary_label_confidence,
        )
        fanout = bind_labels_to_targets(
            labels, [OnsetBindingTarget(p.solve_id, (clip.seconds_of(p.cluster.onset_time_ns),)) for p in placed]
        )
        if not fanout.bound_by_target:
            return None
        history_holder: list[SubbandHistory | None] = []
        assignments: list[RenderLabelAssignment] = []
        for target in placed:
            bound = fanout.bound_by_target.get(target.solve_id)
            if not bound or not self._labelled_solve_ids.add_if_new(target.solve_id):
                continue
            cluster_classified = await self._cluster_classification(clip, classified, target, bound, placed, history_holder)
            assignments.append(RenderLabelAssignment(placed=target, classified=cluster_classified))
        if self.config.window_reconciliation_enabled:
            assignments = _reconciled_by_window(assignments)
        if not fanout.targets_of(classified.classification.label):
            assignments.append(RenderLabelAssignment(placed=None, classified=classified))
        return assignments

    async def _cluster_classification(
        self,
        clip: _RenderClip,
        classified: "ClassifiedResult",
        target: PlacedOnsetClusterSolve,
        bound: Sequence[TimeBoundLabel],
        siblings: Sequence[PlacedOnsetClusterSolve],
        history_holder: list[SubbandHistory | None],
    ) -> "ClassifiedResult":
        span_start_s, span_end_s = bound_span_seconds(bound)
        start_sample = max(0, int(math.floor(span_start_s * clip.sample_rate_hz)))
        end_sample = min(clip.audio.size, max(start_sample + 1, int(math.ceil(span_end_s * clip.sample_rate_hz))))
        attributed = classification_for_bound_labels(classified.classification, bound)
        # The embedding describes the whole survey clip, not this cluster's
        # span: inherited, it makes every sibling snippet a ~1.0 "similar" match.
        strip_compact_embeddings(attributed.features)
        onset = target.cluster.onset_cluster
        attributed.features[ONSET_CLUSTER_FEATURE_KEY] = {
            "solve_id": target.solve_id,
            "cluster_id": onset.cluster_id,
            "analysis_window_id": onset.analysis_window_id,
            "cluster_index": onset.cluster_index,
            "sibling_cluster_count": onset.sibling_cluster_count,
        }
        attributed.features[REPORT_WINDOW_DISCRIMINATOR_FEATURE_KEY] = onset.cluster_id
        event_time_ns = target.localized_product.candidate.event_time_ns
        cluster_classified = await self._relabel(classified, attributed, event_time_ns=event_time_ns)
        cluster_classified = dataclasses.replace(
            cluster_classified, classification_signal=clip.audio[start_sample:end_sample].copy()
        )
        attributor = self._attributor_provider()
        if attributor is None:
            return cluster_classified
        context = await self._attribution_context(clip, target, siblings, start_sample, end_sample, history_holder)
        return await attributor.attribute(cluster_classified, context, event_time_ns=event_time_ns)

    async def _attribution_context(
        self,
        clip: _RenderClip,
        target: PlacedOnsetClusterSolve,
        siblings: Sequence[PlacedOnsetClusterSolve],
        start_sample: int,
        end_sample: int,
        history_holder: list[SubbandHistory | None],
    ) -> ClusterAttributionContext:
        """Evidence on the render's own node, sample indices relative to the cut clip."""
        lookback_samples = int(round(self.config.loco_lookback_seconds * clip.sample_rate_hz))
        contested = any(
            sibling is not target and start_sample - lookback_samples <= clip.sample_of(sibling.cluster.onset_time_ns) < end_sample
            for sibling in siblings
        )
        history = await self._render_history(clip, history_holder) if contested else None
        node_id = clip.payload.node.id
        node_position = None if clip.payload.node.position_m is None else np.asarray(clip.payload.node.position_m, float)
        evidence = {
            index: self._cluster_evidence(clip, sibling, node_id, node_position, start_sample, history)
            for index, sibling in enumerate(siblings)
        }
        return ClusterAttributionContext(
            window_id=target.cluster.analysis_window_id,
            target_index=list(siblings).index(target),
            cluster_evidence=evidence,
            classifying_node_id=node_id,
            classification_start_sample=0,
            classification_end_sample=end_sample - start_sample,
            sample_rate_hz=clip.sample_rate_hz,
            shared_onset_max_lag_samples=int(round(self.config.shared_onset_max_lag_seconds * clip.sample_rate_hz)),
        )

    def _cluster_evidence(
        self,
        clip: _RenderClip,
        cluster: PlacedOnsetClusterSolve,
        node_id: str,
        node_position: np.ndarray | None,
        cut_start_sample: int,
        history: SubbandHistory | None,
    ) -> ClusterAttributionEvidence:
        onset = cluster.cluster.onset_cluster
        onset_sample = clip.sample_of(onset.onset_time_ns)
        snr_by_node: dict[str, float] = {}
        if history is not None:
            snr = node_band_snr_db(
                history,
                start_sample=onset_sample,
                frame_samples=int(round(self.config.snr_frame_seconds * clip.sample_rate_hz)),
                band_min_hz=onset.band_min_hz,
                band_max_hz=onset.band_max_hz,
            )
            if snr is not None:
                snr_by_node[node_id] = snr
        distances = {} if node_position is None else {node_id: float(np.linalg.norm(cluster.position_m - node_position))}
        return ClusterAttributionEvidence(
            node_band_snr_db=snr_by_node,
            node_distances_m=distances,
            node_onset_arrivals={
                node_id: (ClusterOnsetArrival(onset_sample - cut_start_sample, onset.band_min_hz, onset.band_max_hz),)
            },
            fitted_source_level_db=None,
            spreading_residual_db=None,
        )

    async def _render_history(self, clip: _RenderClip, history_holder: list[SubbandHistory | None]) -> SubbandHistory:
        """One sub-band history per render (STFT of the whole clip, off the event loop)."""
        if not history_holder:
            history_holder.append(
                await asyncio.to_thread(
                    build_subband_history,
                    clip.audio,
                    sample_rate_hz=clip.sample_rate_hz,
                    hop_seconds=self.config.subband_hop_seconds,
                    band_min_hz=self.config.subband_band_min_hz,
                    band_max_hz=self.config.subband_band_max_hz,
                    band_count=self.config.subband_count,
                )
            )
        return history_holder[0]


def _reconciled_by_window(assignments: list[RenderLabelAssignment]) -> list[RenderLabelAssignment]:
    """Closeout B2's window rule over each analysis window's siblings in this render."""
    by_window: dict[str, list[int]] = {}
    for position, assignment in enumerate(assignments):
        by_window.setdefault(assignment.placed.cluster.analysis_window_id, []).append(position)
    reconciled = list(assignments)
    for positions in by_window.values():
        if len(positions) < 2:
            continue
        results, _ = reconcile_window_classifications([assignments[p].classified for p in positions])
        for position, result in zip(positions, results):
            reconciled[position] = RenderLabelAssignment(placed=assignments[position].placed, classified=result)
    return reconciled
