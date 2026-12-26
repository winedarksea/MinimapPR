"""Detection assembly — builds DetectionEvent records, writes audio snippets,
and persists detections, pings, and track updates to storage.

Extracted from FusionNode to isolate the detection-building logic as an
independently testable component.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable
from typing import Any

import numpy as np

from minimappr.classifiers.birdnet_threshold_set import birdnet_model_version_for_classification_features
from minimappr.classifiers.coyote_score import coyote_score_from_features, without_coyote_scores
from minimappr.classifiers.embedding_codec import QuantizedEmbedding, pop_compact_embedding
from minimappr.core.amplitude_range import received_level_db_from_rms
from minimappr.core.assembly_track_resolution import resolve_detection_track
from minimappr.core.coyote_candidate_config import DEFAULT_COYOTE_CANDIDATE_MIN_SCORE
from minimappr.core.entity_canonical_row_position import persisted_row_position
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.handoff_spatial_status import (
    CLASSIFICATION_AUDIO_MODALITY_FEATURE_KEY,
    LOCALIZATION_SOLVE_BEARING_FEATURE_KEY,
)
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.non_event_audio import DEFAULT_NON_EVENT_ANIMAL_MIN_SCORE, is_non_event
from minimappr.audio_processing.chain import NodePreprocessorFactory
from minimappr.core.retention import RetentionPolicy
from minimappr.core.snippet_orphan_sweep import discard_unreferenced_snippet_file
from minimappr.core.zones import ZoneMatcher
from minimappr.interfaces import StorageBackend
from minimappr.models import (
    DetectionEvent,
    LabelId,
    RetentionTier,
    TrackState,
    spatial_display_mode_for_detection,
)
from minimappr.utils.audio import rms, write_wav_mono

logger = logging.getLogger(__name__)


def carried_over_feature_summary(existing_detection: dict[str, Any] | None) -> dict[str, Any]:
    """Features a merged row inherits from the row it replaces.

    The merged row takes the new solve's position, so the earlier solve's bearing
    (origin + direction) would draw its ray against the wrong point; it is dropped
    and only the new solve's own bearing, if any, arrives via its features. Likewise
    the coyote score is one call's: a new call without one must not borrow it.
    """

    if existing_detection is None or not isinstance(existing_detection.get("feature_summary"), dict):
        return {}
    carried = without_coyote_scores(existing_detection["feature_summary"])
    carried.pop(LOCALIZATION_SOLVE_BEARING_FEATURE_KEY, None)
    return carried


@dataclass(slots=True)
class AssemblyResult:
    """Result of assembling and persisting a detection."""

    detection: DetectionEvent
    track: TrackState | None
    suppressed_by_zone: bool
    suppression_reasons: list[str]
    # Field Mode W2-tracker: sub-display result / hidden tentative track.
    below_display_threshold: bool = False
    hidden_track_id: str | None = None


def _collapse_long_exact_zero_runs(
    signal,
    *,
    sample_rate_hz: int,
    min_gap_seconds: float = 0.03,
    crossfade_seconds: float = 0.005,
):
    """Remove long exact-zero spans that represent uncovered buffer gaps.

    Coverage holes are inserted as literal zeros by the audio buffer. Compacting
    long zero runs for snippet rendering avoids playback dropouts. Boundaries
    are briefly faded around removed holes so snippets do not splice unrelated
    waveform phases with a hard step.
    """
    arr = np.asarray(signal, dtype=np.float32).reshape(-1)
    if arr.size == 0 or sample_rate_hz <= 0:
        return arr

    zero_mask = arr == 0.0
    if not bool(np.any(zero_mask)):
        return arr

    min_gap_samples = max(1, int(round(min_gap_seconds * float(sample_rate_hz))))
    if min_gap_samples <= 1:
        return arr

    # Zero-run edges from the mask's transitions (vectorised: a per-sample
    # Python loop cost ~100 ms on a 30 s, 48 kHz snippet).
    padded_mask = np.concatenate(([False], zero_mask, [False])).astype(np.int8)
    transitions = np.diff(padded_mask)
    run_starts = np.flatnonzero(transitions == 1)
    run_ends = np.flatnonzero(transitions == -1)
    long_runs = (run_ends - run_starts) >= min_gap_samples
    removed_run_starts = [int(start) for start in run_starts[long_runs]]
    keep_mask = np.ones(arr.size, dtype=np.bool_)
    for run_start, run_end in zip(removed_run_starts, run_ends[long_runs]):
        keep_mask[run_start:int(run_end)] = False

    compacted = arr[keep_mask]
    if compacted.size == 0:
        return arr
    fade_samples = int(round(crossfade_seconds * float(sample_rate_hz)))
    if fade_samples < 2 or not removed_run_starts:
        return compacted

    kept_prefix_counts = np.cumsum(keep_mask, dtype=np.int64)
    for run_start in removed_run_starts:
        boundary = int(kept_prefix_counts[run_start - 1]) if run_start > 0 else 0
        fade_len = min(fade_samples, boundary, compacted.size - boundary)
        if fade_len < 2:
            continue
        fade_out = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        compacted[boundary - fade_len:boundary] *= fade_out
        compacted[boundary:boundary + fade_len] *= fade_in
    return compacted


# Per-classifier labels that represent a non-detection: audio is never
# materialized for these. Positive classes (drone, coyote, house sparrow, ...)
# keep their snippet. BirdNET's "unknown" is exactly parallel to the drone
# head's negatives -- it means "no bird here" and accounted for 82% of BirdNET
# snippets on the live box.
_NEGATIVE_LABELS_BY_CLASSIFIER: dict[str, frozenset[str]] = {
    "drone_head": frozenset({"unknown", "ambient", "no_drone"}),
    "birdnet": frozenset({"unknown"}),
}


def _extract_compact_embedding(classification_features: dict[str, Any]) -> tuple[dict[str, Any], QuantizedEmbedding | None]:
    """Single extraction point: a copy of the features without the compact
    embedding (so it never reaches feature_summary_json or live broadcasts),
    plus the decoded embedding for the similarity table."""
    features = dict(classification_features)
    try:
        return features, pop_compact_embedding(features)
    except ValueError as exc:
        # A bad embedding must never cost the detection itself.
        logger.warning("Dropping malformed compact embedding: %s", exc)
        return features, None


def _classifier_retains_audio(classifier_source: str, label: str) -> bool:
    """Whether a classification result should keep its audio snippet.

    Only per-classifier negative labels are discarded; every positive class is
    retained, including sub-threshold but genuinely labelled results (they are
    the review corpus). Classifiers without a negative-label set always retain.

    A chained head can attribute the result to the upstream member -- e.g. a
    ``drone_head:ambient`` label with ``winner_member == "yamnet"``. The label
    prefix names the classifier that actually produced the label, so it takes
    precedence over the winner when the two disagree.
    """
    normalized = label.strip().lower()
    prefix, _, suffix = normalized.partition(":")
    negatives = _NEGATIVE_LABELS_BY_CLASSIFIER.get(prefix)
    if suffix and negatives is not None:
        return suffix.strip() not in negatives
    negatives = _NEGATIVE_LABELS_BY_CLASSIFIER.get(classifier_source)
    if negatives is None:
        return True
    return normalized not in negatives


def audio_classifier_source(classification_features: dict[str, Any]) -> str:
    return str(classification_features.get("winner_member") or "yamnet").strip().lower()


class DetectionAssembler:
    """Assembles DetectionEvent records from classification output.

    Responsibilities:
      - Zone matching and suppression evaluation
      - Track association (delegates to TrackManager)
      - SPL computation with per-node gain offset
      - Retention tier determination (delegates to RetentionPolicy)
      - Feature summary composition
      - Audio snippet writing
      - Storage persistence (detection, ping, track, track_update)
    """

    def __init__(
        self,
        *,
        storage: StorageBackend,
        coordinate_frame: LocalCoordinateFrame,
        zone_matcher: ZoneMatcher,
        registry: NodeRegistry,
        preprocessor_factory: NodePreprocessorFactory,
        retention_policy: RetentionPolicy,
        snippet_dir: Path | str,
        snippet_retention_seconds: float,
        classifier_audio_retention_seconds: dict[str, float] | None = None,
        snippet_max_age_resolver: Callable[[dict[str, Any]], int | None] | None = None,
        event_stale_seconds: float,
        coyote_candidate_min_score: Callable[[], float] = lambda: DEFAULT_COYOTE_CANDIDATE_MIN_SCORE,
        non_event_animal_min_score: Callable[[], float] = lambda: DEFAULT_NON_EVENT_ANIMAL_MIN_SCORE,
    ) -> None:
        self._storage = storage
        self._coyote_candidate_min_score = coyote_candidate_min_score
        self._non_event_animal_min_score = non_event_animal_min_score
        self._coordinate_frame = coordinate_frame
        self._zone_matcher = zone_matcher
        self._registry = registry
        self._preprocessor_factory = preprocessor_factory
        self._retention_policy = retention_policy
        self._snippet_dir = Path(snippet_dir)
        self._snippet_retention_seconds = snippet_retention_seconds
        self._classifier_audio_retention_seconds = classifier_audio_retention_seconds or {}
        self._snippet_max_age_resolver = snippet_max_age_resolver
        self._event_stale_seconds = event_stale_seconds

    def _resolve_audio_retention_seconds(
        self,
        *,
        classifier_source: str,
        label: str,
        confidence: float,
        retention_tier: str,
        birdnet_model_version: str,
    ) -> float | None:
        """Snippet lifetime in seconds; ``None`` means keep indefinitely.

        Prefers the shared retention policy so the ``snippet_expires_ns`` shown
        in the UI matches what the cleanup pass will actually enforce. The one
        thing it cannot know is alert promotion -- alerts are raised downstream
        of assembly -- so an alerting detection's recorded expiry is a floor:
        the cleanup pass will extend it to the alert bucket.
        """

        if self._snippet_max_age_resolver is None:
            return self._classifier_audio_retention_seconds.get(
                classifier_source, self._snippet_retention_seconds
            )
        return self._snippet_max_age_resolver({
            "label": label,
            "classifier": classifier_source,
            "retention_tier": retention_tier,
            "confidence": confidence,
            "trigger_source": None,
            "review_state": "unreviewed",
            "label_source": None,
            "birdnet_model_version": birdnet_model_version,
        })

    def audio_is_never_stored(
        self,
        *,
        label: str,
        scores: dict[str, float],
        classification_features: dict[str, Any],
        retention_tier: str,
        keeps_non_events: bool = False,
    ) -> bool:
        """Every rule but the retention policy file that keeps a call's audio off the disk.

        Alert evidence (``alert_evidence.py``) asks this too, so a new rule belongs here. It
        reads the policy file itself, because the one loaded for detections is that of the start.
        ``keeps_non_events``: for a sample that has to hold them (``non_event_audio.py``).
        """
        if retention_tier in {"ephemeral", "experiment"}:
            return True
        # An explicit zero global retention is a privacy/storage opt-out for all
        # classifier outputs; per-classifier defaults must not override it.
        if self._snippet_retention_seconds <= 0:
            return True
        if not keeps_non_events and is_non_event(
            label,
            scores,
            classification_features,
            coyote_candidate_min_score=self._coyote_candidate_min_score(),
            animal_min_score=self._non_event_animal_min_score(),
        ):
            return True
        # Classifiers report a negative label ("unknown"/"ambient"/"no_drone")
        # for non-detections. Never materialize an audio file for those; positive
        # classes (drone, coyote, ...) keep their audio. Metadata remains available.
        return not _classifier_retains_audio(audio_classifier_source(classification_features), label)

    def audio_lifetime_seconds(
        self,
        *,
        label: str,
        confidence: float,
        scores: dict[str, float],
        classification_features: dict[str, Any],
        retention_tier: str,
    ) -> float | None:
        """How long a call's audio may be stored: 0 = never write it, ``None`` = no limit."""
        if self.audio_is_never_stored(
            label=label, scores=scores, classification_features=classification_features, retention_tier=retention_tier
        ):
            return 0
        return self._resolve_audio_retention_seconds(
            classifier_source=audio_classifier_source(classification_features),
            label=label,
            confidence=confidence,
            retention_tier=retention_tier,
            birdnet_model_version=birdnet_model_version_for_classification_features(classification_features),
        )

    def replace_coordinate_frame(self, coordinate_frame: LocalCoordinateFrame) -> None:
        self._coordinate_frame = coordinate_frame

    async def assemble(
        self,
        *,
        # Localization data
        localization_position_m: tuple[float, float, float],
        localization_confidence: float,
        localization_gdop: float,
        localization_position_covariance_m2: list[list[float]] | None,
        localization_range_observability: float | None,
        localization_residual_rms_seconds: float | None,
        localization_range_projection_mode: str | None,
        reference_sensor: str,
        tdoa_s: dict[str, float],
        selected_sensor_ids: list[str],
        reference_signal,
        capability_tier: str,
        localization_method: str,
        environment: dict[str, Any],
        # Classification data
        classification_label: str,
        classification_confidence: float,
        classification_scores: dict[str, float],
        classification_features: dict[str, Any],
        classification_path: str,
        omni_confidence: float,
        beamformed_classification_confidence: float | None,
        beamformed_classification_label: str | None,
        beamforming_error: str | None,
        classification_signal,
        label_category: str,
        iff_category: str,
        label_id: LabelId | None,
        report_window_start_ns: int | None,
        report_window_end_ns: int | None,
        reporting_modality: str,
        branch_evidence: dict[str, Any] | None,
        # Event metadata
        event_time_ns: int,
        source_type: str,
        time_quality,
        source_observation_ids: list[str],
        sample_rate_hz: int,
        audio_quality: dict[str, Any] | None = None,
        # Gap-concealed copy of ``classification_signal`` for the snippet (None: store it as classified).
        listening_signal=None,
        existing_detection: dict[str, Any] | None = None,
        persist_mode: str = "insert",
        # Field Mode S-fixes tracking: entity rows carry the track's fused position.
        persist_fused_track_position: bool = False,
        # Tracker
        tracker,
        # P5: the solve's position already reached the tracker through this pipeline.
        solve_id: str | None = None,
        position_observations=None,
        # Storage batch context
        storage_batch_ctx,
        # Plan 2F: partial constraints from multi-node bearing fusion (None: none ran).
        bearing_partial_constraints: list | None = None,
    ) -> AssemblyResult:
        """Build a DetectionEvent, persist it, and return the result."""
        classification_features, compact_embedding = _extract_compact_embedding(classification_features)
        detection_geo = self._coordinate_frame.local_to_geo(localization_position_m)

        # -- zone matching -----------------------------------------------------
        zone_ids = await self._zone_matcher.match_geo_point(
            lat=detection_geo.lat,
            lon=detection_geo.lon,
            now_ns=event_time_ns,
        )
        suppressed_by_zone, suppression_reasons = await self._zone_matcher.evaluate_detection_policies(
            zone_ids=zone_ids,
            label=classification_label,
            label_category=label_category,
            now_ns=event_time_ns,
        )

        # -- feature summary ---------------------------------------------------
        feature_summary = carried_over_feature_summary(existing_detection)
        feature_summary.update(classification_features)
        feature_summary["capability_tier"] = capability_tier
        feature_summary["localization_method"] = localization_method
        if localization_range_observability is not None:
            feature_summary["localization_range_observability"] = localization_range_observability
        if localization_residual_rms_seconds is not None:
            feature_summary["localization_residual_rms_seconds"] = localization_residual_rms_seconds
        if localization_range_projection_mode is not None:
            feature_summary["localization_range_projection_mode"] = localization_range_projection_mode
        geo_uncertainty = self._coordinate_frame.local_covariance_to_geo_uncertainty(
            localization_position_covariance_m2
        )
        if geo_uncertainty is not None:
            feature_summary["position_geo_uncertainty"] = geo_uncertainty
        feature_summary["classification_path"] = classification_path
        feature_summary["omni_confidence"] = omni_confidence
        feature_summary["environment"] = environment
        feature_summary["branch_evidence"] = branch_evidence or {}
        if audio_quality is not None:
            feature_summary["audio_quality"] = audio_quality
        if beamformed_classification_confidence is not None:
            feature_summary["beamformed_confidence"] = beamformed_classification_confidence
            feature_summary["beamformed_label"] = beamformed_classification_label
        if beamforming_error:
            feature_summary["beamforming_error"] = beamforming_error
        if suppression_reasons:
            feature_summary["zone_suppression"] = suppression_reasons
        spatial_display_mode = spatial_display_mode_for_detection(
            reporting_modality=reporting_modality,
            feature_summary=feature_summary,
        )

        # -- track update ------------------------------------------------------
        source_node_id = await self._registry.node_id_for_sensor(reference_sensor)
        track_resolution = await resolve_detection_track(
            tracker=tracker,
            registry=self._registry,
            spatial_display_mode=spatial_display_mode,
            suppressed_by_zone=suppressed_by_zone,
            capability_tier=capability_tier,
            event_time_ns=event_time_ns,
            localization_position_m=localization_position_m,
            localization_position_covariance_m2=localization_position_covariance_m2,
            classification_label=classification_label,
            classification_confidence=classification_confidence,
            classification_scores=classification_scores,
            classification_features=classification_features,
            label_category=label_category,
            iff_category=iff_category,
            label_id=label_id,
            selected_sensor_ids=selected_sensor_ids,
            source_node_id=source_node_id,
            reference_sensor=reference_sensor,
            tdoa_s=tdoa_s,
            environment=environment,
            solve_id=solve_id,
            position_observations=position_observations,
            bearing_partial_constraints=bearing_partial_constraints,
        )
        track: TrackState | None = track_resolution.track
        if track is not None:
            track.position_geo = self._coordinate_frame.local_to_geo(track.position_m)
        if track_resolution.partially_bound:
            feature_summary["partial_constraint_bound"] = True
        row_position = persisted_row_position(
            use_fused_track_position=persist_fused_track_position and not suppressed_by_zone,
            track=track,
            raw_position_m=localization_position_m,
            raw_covariance_m2=localization_position_covariance_m2,
        )
        if row_position.raw_fix_features:
            feature_summary.update(row_position.raw_fix_features)
            detection_geo = self._coordinate_frame.local_to_geo(row_position.position_m)
            fused_geo_uncertainty = self._coordinate_frame.local_covariance_to_geo_uncertainty(row_position.covariance_m2)
            if fused_geo_uncertainty is not None:
                feature_summary["position_geo_uncertainty"] = fused_geo_uncertainty

        # -- observation ID resolution ----------------------------------------
        latest_observation_ids = await self._registry.latest_observation_ids(selected_sensor_ids)
        all_observation_ids = list(
            dict.fromkeys([*source_observation_ids, *latest_observation_ids])
        )
        if existing_detection is not None:
            all_observation_ids = list(
                dict.fromkeys([*existing_detection.get("source_observation_ids", []), *all_observation_ids])
            )
        # -- received level (dB relative to full scale, NOT SPL) ---------------
        gain_offset_db = await self._registry.gain_offset_db_for_sensor(reference_sensor)
        digital_trim_db = self._preprocessor_factory.fixed_gain_db_for_sensor(reference_sensor)
        received_level_db = received_level_db_from_rms(
            rms(reference_signal),
            gain_offset_db - digital_trim_db,
        )

        # -- retention ---------------------------------------------------------
        retention_tier = self._retention_policy.tier_for_detection(
            label=classification_label,
            label_category=label_category,
            confidence=classification_confidence,
            suppressed_by_zone=suppressed_by_zone,
        )

        # -- build DetectionEvent ----------------------------------------------
        tor_ns = time.time_ns()
        stale_ns = event_time_ns + int(self._event_stale_seconds * 1_000_000_000)

        detection = DetectionEvent(
            id=(
                existing_detection["id"]
                if existing_detection is not None and isinstance(existing_detection.get("id"), str)
                else f"det-{uuid.uuid4().hex[:12]}"
            ),
            source_type=source_type,
            source_node_id=source_node_id,
            timestamp_ns=event_time_ns,
            toa_ns=event_time_ns,
            tor_ns=tor_ns,
            time_quality=time_quality,
            stale_ns=stale_ns,
            report_window_start_ns=report_window_start_ns,
            report_window_end_ns=report_window_end_ns,
            reporting_modality=reporting_modality,
            spatial_display_mode=spatial_display_mode,
            position_m=row_position.position_m,
            position_geo=detection_geo,
            position_covariance_m2=(
                row_position.covariance_m2
                if row_position.covariance_m2 is not None
                else (track.position_covariance_m2 if track is not None else None)
            ),
            confidence=localization_confidence,
            gdop=localization_gdop,
            label_id=label_id,
            label=classification_label,
            label_category=label_category,
            iff_category=iff_category,
            label_confidence=classification_confidence,
            candidate_score=coyote_score_from_features(classification_features),
            received_level_db=received_level_db,
            track_id=track.id if track is not None and not suppressed_by_zone else None,
            source_sensors=sorted(selected_sensor_ids),
            source_observation_ids=all_observation_ids,
            zone_ids=zone_ids,
            reference_sensor=reference_sensor,
            tdoa_s=tdoa_s,
            classifier_scores=classification_scores,
            feature_summary=feature_summary,
            retention_tier=RetentionTier(retention_tier),
            snippet_path=None,
        )

        # -- snippet writing ---------------------------------------------------
        snippet_path: str | None = None
        snippet_expires_ns: int | None = None
        classifier_audio_retention_seconds = self.audio_lifetime_seconds(
            label=classification_label,
            confidence=classification_confidence,
            scores=classification_scores,
            classification_features=classification_features,
            retention_tier=retention_tier,
        )
        # A sub-display result is never shown alone, so its audio never lands.
        if track_resolution.below_display_threshold:
            classifier_audio_retention_seconds = 0
        keeps_audio = (
            classifier_audio_retention_seconds is None
            or classifier_audio_retention_seconds > 0
        )
        if keeps_audio:
            snippet_signal = classification_signal if listening_signal is None else listening_signal
            if isinstance(audio_quality, dict):
                missing_ratio = float(audio_quality.get("missing_ratio") or 0.0)
                if missing_ratio > 0.05:
                    snippet_signal = _collapse_long_exact_zero_runs(
                        snippet_signal,
                        sample_rate_hz=sample_rate_hz,
                    )
            snippet_file = self._snippet_dir / f"{detection.id}.wav"
            await asyncio.to_thread(
                write_wav_mono, snippet_file, snippet_signal, sample_rate_hz
            )
            snippet_path = str(snippet_file)
            snippet_expires_ns = (
                None
                if classifier_audio_retention_seconds is None
                else event_time_ns + int(classifier_audio_retention_seconds * 1_000_000_000)
            )
            detection.snippet_path = snippet_path

        # A merged row usually keeps its earlier audio when the new call stores none. Under
        # a new label that never has audio, that file would belong to nothing.
        drops_earlier_audio = (
            persist_mode == "update"
            and existing_detection is not None
            and existing_detection.get("label") != classification_label
            and self.audio_is_never_stored(
                label=classification_label,
                scores=classification_scores,
                classification_features=classification_features,
                retention_tier=retention_tier,
            )
        )

        # -- storage persistence -----------------------------------------------
        persists_detection = track_resolution.persists_detection
        # The WAV lands before its row; a failed or no-op write must not leave it
        # behind unreferenced. In update mode the existing row may already point
        # at this same path (same detection id), and then the file is its audio.
        snippet_owned_by_existing_row = (
            existing_detection is not None
            and snippet_path is not None
            and existing_detection.get("snippet_path") == snippet_path
        )
        detection_row_written = False
        try:
            async with storage_batch_ctx():
                if track is not None and not suppressed_by_zone:
                    await self._storage.upsert_track(track)

                detection_row_written = persists_detection
                if persists_detection and persist_mode == "update":
                    # An upgrade whose row vanished (retention) must not insert an
                    # orphan embedding: the FK would fail the whole batch.
                    detection_row_written = await self._storage.update_detection(
                        detection=detection,
                        snippet_path=snippet_path,
                        snippet_expires_ns=snippet_expires_ns,
                        retention_tier=retention_tier,
                    )
                elif persists_detection:
                    await self._storage.insert_detection(
                        detection=detection,
                        snippet_path=snippet_path,
                        snippet_expires_ns=snippet_expires_ns,
                        retention_tier=retention_tier,
                    )
                    await self._storage.insert_ping(
                        timestamp_ns=detection.timestamp_ns,
                        ping_type="acoustic",
                        label=detection.label,
                        label_id=detection.label_id,
                        received_level_db=detection.received_level_db,
                        position_m=detection.position_m,
                        position_geo=detection.position_geo,
                        source_detection_id=detection.id,
                        source_observation_id=(
                            detection.source_observation_ids[0]
                            if detection.source_observation_ids
                            else None
                        ),
                        source_track_id=detection.track_id,
                        retention_tier=retention_tier,
                        metadata={
                            "label_category": detection.label_category,
                            "confidence": detection.label_confidence,
                            "zone_ids": detection.zone_ids,
                            "capability_tier": capability_tier,
                        },
                    )
                # Embeddings live only as long as a kept snippet (expire with it), and
                # always describe the snippet's current audio: an upgrade that rewrites
                # the WAV without a vector clears the previous one.
                if detection_row_written and snippet_path is not None and compact_embedding is None:
                    if persist_mode == "update":  # a fresh insert has no prior vector
                        await self._storage.delete_detection_embedding(detection.id)
                elif detection_row_written and snippet_path is not None:
                    await self._storage.upsert_detection_embedding(
                        detection_id=detection.id,
                        embedding=compact_embedding,
                        modality=str(
                            classification_features.get(CLASSIFICATION_AUDIO_MODALITY_FEATURE_KEY)
                            or reporting_modality
                        ),
                        created_ns=event_time_ns,
                    )
                if track is not None and not suppressed_by_zone:
                    await self._storage.insert_track_update(
                        track=track,
                        timestamp_ns=event_time_ns,
                        event_id=detection.event_id,
                        update_type="detection",
                        detection_id=detection.id,
                        observation_ids=all_observation_ids,
                        metadata={
                            "gdop": detection.gdop,
                            "reference_sensor": detection.reference_sensor,
                            "capability_tier": capability_tier,
                        },
                    )
        except BaseException:
            if snippet_path is not None and not snippet_owned_by_existing_row:
                discard_unreferenced_snippet_file(snippet_path)
            raise
        if drops_earlier_audio and detection_row_written:
            await self._storage.release_detection_snippet(detection.id)
        if snippet_path is not None and not detection_row_written:
            # Update of a row retention already removed: nothing references the file.
            discard_unreferenced_snippet_file(snippet_path)

        return AssemblyResult(
            detection=detection,
            track=track,
            suppressed_by_zone=suppressed_by_zone,
            suppression_reasons=suppression_reasons,
            below_display_threshold=track_resolution.below_display_threshold,
            hidden_track_id=track_resolution.hidden_track_id,
        )
