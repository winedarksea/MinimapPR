"""S6 attribution -> extraction -> STT stage over a scene's VAD utterances (the production S3/S5 chain).

Every utterance the S1 scanner emitted runs through ``SpeechUtterancePipeline.process_utterance_rows``
- the same code the live pipeline's worker calls - with:

* attribution: the production ``TrackOverlapSpeechTrackAttributor`` fed by
  :class:`GroundTruthTrackActivitySource`, which injects one track per scene source (talkers
  *and* the piano: a live tracker would track it too). Modes (``ATTRIBUTION_MODES``):
  ``track_position`` (solved positions), ``node_bearing`` (range-unobserved bearing rays; the
  steered extractors then use the nominal single-node distance) and ``node_only`` (no tracks).
* extraction: the registry methods (``clearest_channel`` from S3, ``delay_and_sum_beam`` /
  ``lcmv_beam`` from S5) reading clips from the scanner's buffer via ``PinnedBufferClipAudioFetcher``.
* STT: any C3 ``SpeechToTextEngine`` (Moonshine for WER; a stub when the model is absent).

Transcript rows are collected in memory instead of SQLite (storage is not under test).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np

from minimappr.config import Settings
from minimappr.core.speech_beam_extractors import SpeechBeamExtractorDependencies, register_speech_beam_extractors
from minimappr.core.speech_contracts import (
    SpeechExtractionMethod,
    SpeechToTextEngine,
    SpeechToTextResult,
    SpeechUtterance,
    TrackAttribution,
)
from minimappr.core.speech_extraction import (
    CachingSpeechExtractorResolver,
    PinnedBufferClipAudioFetcher,
    SpeechExtractorBuildContext,
)
from minimappr.core.speech_node_array_geometry import RegistrySpeechNodeArrayGeometryProvider
from minimappr.core.speech_node_only_attribution import NodeOnlySpeechTrackAttributor
from minimappr.core.speech_track_activity_sources import SpeechTrackActivityCandidate
from minimappr.core.speech_track_attribution import (
    SpeechTrackAttributionSet,
    TrackOverlapSpeechTrackAttributor,
    merge_activity_intervals,
)
from minimappr.core.speech_utterance_pipeline import SpeechUtterancePipeline
from minimappr.models import NodeOrientation, TranscriptRecord
from minimappr.object_render.types import ActivityInterval
from minimappr.sim.speech_scenario_scenes import NANOSECONDS_PER_SECOND, RenderedSpeechScene, SceneSource
from minimappr.sim.speech_scenario_vad_stage import SceneVadStageResult

ATTRIBUTION_MODE_TRACK_POSITION = "track_position"
ATTRIBUTION_MODE_NODE_BEARING = "node_bearing"
ATTRIBUTION_MODE_NODE_ONLY = "node_only"
ATTRIBUTION_MODES = (ATTRIBUTION_MODE_TRACK_POSITION, ATTRIBUTION_MODE_NODE_BEARING, ATTRIBUTION_MODE_NODE_ONLY)
EXTRACTION_METHODS = tuple(method.value for method in SpeechExtractionMethod)
TRACK_ID_PREFIX = "track-"
GROUND_TRUTH_ACTIVITY_SOURCE = "s6_scene_ground_truth"


def track_id_for_source(source_id: str) -> str:
    return f"{TRACK_ID_PREFIX}{source_id}"


def source_id_for_track(track_id: str | None) -> str | None:
    if track_id is None:
        return None
    return track_id[len(TRACK_ID_PREFIX) :] if track_id.startswith(TRACK_ID_PREFIX) else track_id


@dataclass(frozen=True, slots=True)
class _SceneSensorDescriptor:
    sensor_id: str
    node_id: str
    position_m: np.ndarray


class SceneNodeRegistry:
    """``NodeRegistry`` stand-in: the scene's one unrotated tetra with its surveyed capsules."""

    def __init__(self, scene: RenderedSpeechScene) -> None:
        self._node_id = scene.node_id
        self._descriptors = [
            _SceneSensorDescriptor(sensor_id, scene.node_id, position)
            for sensor_id, position in zip(scene.channel_sensor_ids, scene.sensor_positions_site_m)
        ]
        self._runtime = SimpleNamespace(
            spec=SimpleNamespace(id=scene.node_id, orientation=NodeOrientation()), sensor_ids=list(scene.channel_sensor_ids)
        )

    async def sensors_for_node(self, node_id: str):
        return list(self._descriptors) if node_id == self._node_id else []

    async def list_nodes(self):
        return [self._runtime]


class _IdentityCoordinateFrame:
    def local_to_geo(self, position_m):
        return SimpleNamespace(lat=float(position_m[0]), lon=float(position_m[1]))


class _NoZoneMatcher:
    """The room scenes define no zones; zone tagging is covered by the S3/S5 unit tests."""

    async def match_geo_point(self, lat: float, lon: float, now_ns=None):
        return []

    def zone_polygons_geo(self):
        return []

    async def read(self):
        return self


class GroundTruthTrackActivitySource:
    """One track per scene source, active where the source is: a talker's voiced spans merged
    across gaps shorter than ``activity_merge_gap_seconds`` (what M8's activity recorder does
    with ``track_activity_merge_gap_seconds``), any other source over its whole emission."""

    source_name = GROUND_TRUTH_ACTIVITY_SOURCE

    def __init__(
        self, *, sources: tuple[SceneSource, ...], scene_start_ns: int, activity_merge_gap_seconds: float, positioned: bool
    ) -> None:
        self._positioned = positioned
        self._activity: list[tuple[SceneSource, tuple[ActivityInterval, ...]]] = []
        gap_ns = int(activity_merge_gap_seconds * NANOSECONDS_PER_SECOND)

        def to_ns(seconds: float) -> int:
            return scene_start_ns + int(round(seconds * NANOSECONDS_PER_SECOND))

        for source in sources:
            spans = source.voiced_spans_s if source.is_talker else ((source.emission_start_s, source.emission_end_s),)
            widened = [ActivityInterval(to_ns(start), to_ns(end) + gap_ns) for start, end in spans]
            merged = tuple(ActivityInterval(item.start_ns, item.end_ns - gap_ns) for item in merge_activity_intervals(widened))
            self._activity.append((source, merged))

    async def candidates(self, *, node_id: str, start_ns: int, end_ns: int) -> list[SpeechTrackActivityCandidate]:
        found = []
        for source, intervals in self._activity:
            if not any(interval.overlaps(start_ns, end_ns) for interval in intervals):
                continue
            found.append(
                SpeechTrackActivityCandidate(
                    track_id=track_id_for_source(source.source_id),
                    activity_intervals=intervals,
                    position_site_m=source.position_site_m if self._positioned else None,
                    # The true position lies on the node->source ray: a valid range-unobserved ray point.
                    bearing_ray_point_site_m=None if self._positioned else source.position_site_m,
                    activity_source=self.source_name,
                    label_category=source.label_category,
                )
            )
        return found


class FixedTextSpeechToTextEngine:
    """Stub engine for runs without the Moonshine model: rows are made, WER is not scored."""

    engine_name = "s6_fixed_text_stub"

    def transcribe(self, samples, sample_rate_hz, *, language):
        return SpeechToTextResult(text="(stub)", confidence=0.5, language=language, engine=self.engine_name)


class AttributionRecordingAttributor:
    """Delegates to the production attributor and keeps every attribution set it returned, so
    attribution is scored on what the attributor decided (rows can vanish later: an empty STT
    result makes no row)."""

    def __init__(self, inner: TrackOverlapSpeechTrackAttributor) -> None:
        self._inner = inner
        self.attribution_sets: list[tuple[SpeechUtterance, SpeechTrackAttributionSet]] = []

    async def attribute(self, utterance: SpeechUtterance) -> TrackAttribution:
        return (await self.attribute_all(utterance)).attributions[0]

    async def attribute_all(self, utterance: SpeechUtterance, **kwargs: Any) -> SpeechTrackAttributionSet:
        attribution_set = await self._inner.attribute_all(utterance, **kwargs)
        self.attribution_sets.append((utterance, attribution_set))
        return attribution_set

    def stats(self) -> dict[str, int]:
        return self._inner.stats()


class _CollectingTranscriptStore:
    def __init__(self) -> None:
        self.records: list[TranscriptRecord] = []

    async def insert_transcript_record(self, record: TranscriptRecord) -> str:
        self.records.append(record)
        return record.id


@dataclass(slots=True, eq=False)
class ChainRunResult:
    attribution_mode: str
    extraction_method: str
    # Pipeline order: rows of one utterance strongest attribution first.
    records: list[TranscriptRecord]
    attribution_sets: list[tuple[SpeechUtterance, SpeechTrackAttributionSet]] = field(default_factory=list)
    counters: dict[str, int] = field(default_factory=dict)
    attribution_counters: dict[str, int] = field(default_factory=dict)


def build_scene_attributor(
    scene: RenderedSpeechScene, vad_stage: SceneVadStageResult, settings: Settings, attribution_mode: str
) -> TrackOverlapSpeechTrackAttributor:
    if attribution_mode not in ATTRIBUTION_MODES:
        raise ValueError(f"unknown attribution mode {attribution_mode!r}; expected one of {ATTRIBUTION_MODES}")
    registry = SceneNodeRegistry(scene)
    frame = _IdentityCoordinateFrame()
    zone_matcher = _NoZoneMatcher()
    sources = ()
    if attribution_mode != ATTRIBUTION_MODE_NODE_ONLY:
        sources = (
            GroundTruthTrackActivitySource(
                sources=scene.sources,
                scene_start_ns=vad_stage.scene_start_ns,
                activity_merge_gap_seconds=settings.source_trajectory_config().activity_merge_gap_seconds,
                positioned=attribution_mode == ATTRIBUTION_MODE_TRACK_POSITION,
            ),
        )
    return TrackOverlapSpeechTrackAttributor(
        activity_sources=sources,
        node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=registry),
        node_only_attributor=NodeOnlySpeechTrackAttributor(registry=registry, coordinate_frame_getter=lambda: frame, zone_matcher=zone_matcher),
        zone_matcher=zone_matcher,
        coordinate_frame_getter=lambda: frame,
        speech_config_provider=settings.speech_config,
        recent_solves_getter=lambda: None,
    )


def register_scene_beam_extractors(scene: RenderedSpeechScene, settings: Settings) -> None:
    """S5 registration with the scene's geometry (same call the production factory makes)."""
    register_speech_beam_extractors(
        SpeechBeamExtractorDependencies(
            node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=SceneNodeRegistry(scene)),
            object_recording_config_provider=settings.object_recording_config,
        )
    )


async def run_chain_over_utterances(
    scene: RenderedSpeechScene,
    vad_stage: SceneVadStageResult,
    *,
    attribution_mode: str,
    extraction_method: str,
    stt_engine: SpeechToTextEngine,
    settings_factory: Callable[..., Settings] = Settings,
) -> ChainRunResult:
    """One (attribution mode, extraction method) pass over every utterance of the scene.

    Pins stay with the caller (``release_scene_pins``): several passes read the same buffer.
    """
    settings = settings_factory(stt_enabled=True, speech_extraction_method=extraction_method)
    register_scene_beam_extractors(scene, settings)
    attributor = AttributionRecordingAttributor(build_scene_attributor(scene, vad_stage, settings, attribution_mode))
    store = _CollectingTranscriptStore()
    pipeline = SpeechUtterancePipeline(
        speech_config_provider=settings.speech_config,
        attributor=attributor,
        extractor_resolver=CachingSpeechExtractorResolver(
            SpeechExtractorBuildContext(audio_fetcher=PinnedBufferClipAudioFetcher(vad_stage.buffer))
        ),
        stt_engine_factory=lambda: stt_engine,
        storage=store,
        buffer=vad_stage.buffer,
    )
    for utterance in vad_stage.utterances:
        await pipeline.process_utterance_rows(dataclasses.replace(utterance, buffer_pin_id=None))
    return ChainRunResult(
        attribution_mode=attribution_mode,
        extraction_method=extraction_method,
        records=list(store.records),
        attribution_sets=list(attributor.attribution_sets),
        counters=pipeline.counters(),
        attribution_counters=attributor.stats(),
    )


def release_scene_pins(vad_stage: SceneVadStageResult) -> None:
    for utterance in vad_stage.utterances:
        if utterance.buffer_pin_id is not None:
            vad_stage.buffer.unpin(utterance.buffer_pin_id)


def chain_run_summary_counters(result: ChainRunResult) -> dict[str, Any]:
    return {"pipeline": dict(result.counters), "attribution": dict(result.attribution_counters)}
