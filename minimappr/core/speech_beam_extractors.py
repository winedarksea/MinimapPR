"""Steered speech extractors (S5) registered into S3's extraction registry.

* ``delay_and_sum_beam``: distortionless near-field delay-and-sum towards the
  attributed track (frequency-domain, whole clip; the steering point is fixed
  for one utterance).
* ``lcmv_beam``: R4's ``LcmvMultiSourceExtractor`` with the attributed track as
  target and every other attributed track of the same utterance (that has a
  direction) as an interferer to null.

Both need a direction: ``track_position`` (steer at the solved position, near
field) or ``node_bearing`` (steer along the bearing at the configured nominal
distance, ``object_recording_single_node_nominal_distance_m``). An attribution
without one raises :class:`SpeechExtractionDirectionUnavailableError`; there is
no fallback to the reference microphone (that is ``clearest_channel``, chosen
explicitly in Settings).

Numeric work runs in a worker thread; only the buffer fetch awaits on the loop.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from minimappr.core.object_recording_config import ObjectRecordingConfig
from minimappr.core.speech_contracts import (
    AttributionTier,
    ExtractedSpeechAudio,
    SpeechExtractionMethod,
    SpeechUtterance,
    TrackAttribution,
)
from minimappr.core.speech_extraction import (
    SpeechClipAudio,
    SpeechClipAudioFetcher,
    SpeechExtractorBuildContext,
    register_speech_extractor,
)
from minimappr.core.speech_node_array_geometry import SpeechNodeArrayGeometry
from minimappr.object_render.extractor_tuning import LcmvExtractorTuning
from minimappr.object_render.listener_frame_trajectories import (
    TimedNodeLocalBearing,
    TimedSitePosition,
    node_local_position_of_sample,
    source_trajectory_from_node_local_bearings,
    source_trajectory_from_site_positions,
)
from minimappr.object_render.multi_source_extractor import LcmvMultiSourceExtractor
from minimappr.object_render.steering_vectors import ArraySteeringGeometry
from minimappr.object_render.types import ActivityInterval, SourceTrajectory, TrajectoryOrigin

UNATTRIBUTED_SOURCE_ID = "speech-target"


class SpeechExtractionDirectionUnavailableError(RuntimeError):
    """A steered extraction method was asked to extract an attribution with no direction."""


@dataclass(frozen=True, slots=True)
class SpeechExtractionScene:
    """One row's extraction: the target attribution and the utterance's other attributions."""

    target: TrackAttribution
    interferers: tuple[TrackAttribution, ...] = ()
    activity_intervals_by_track_id: Mapping[str, tuple[ActivityInterval, ...]] = field(default_factory=dict)
    # Interferers the capture policy skipped: nulled before all others and over the
    # whole clip, not just their tracked activity, so activity gaps cannot leak them.
    must_null_track_ids: frozenset[str] = frozenset()


@runtime_checkable
class SceneAwareSpeechExtractor(Protocol):
    """Extractors that use the other tracks of the utterance (the pipeline calls
    ``extract_in_scene`` when an extractor has it, else plain ``extract``)."""

    method: SpeechExtractionMethod

    async def extract_in_scene(self, utterance: SpeechUtterance, scene: SpeechExtractionScene) -> ExtractedSpeechAudio: ...


@dataclass(frozen=True, slots=True)
class SpeechBeamExtractorDependencies:
    """``node_geometry_provider.geometry_for(node_id, sensor_ids)`` ->
    ``SpeechNodeArrayGeometry``; ``object_recording_config_provider`` gives the
    (PATCH-able) extraction config and nominal single-node distance."""

    node_geometry_provider: Any
    object_recording_config_provider: Callable[[], ObjectRecordingConfig]
    tuning: LcmvExtractorTuning = LcmvExtractorTuning()


def _source_id(attribution: TrackAttribution) -> str:
    return attribution.track_id or UNATTRIBUTED_SOURCE_ID


def has_steering_direction(attribution: TrackAttribution) -> bool:
    if attribution.tier is AttributionTier.TRACK_POSITION:
        return attribution.position_m is not None
    if attribution.tier is AttributionTier.NODE_BEARING:
        return attribution.bearing_azimuth_deg is not None and attribution.bearing_elevation_deg is not None
    return False


def steering_trajectory(
    attribution: TrackAttribution,
    *,
    geometry: SpeechNodeArrayGeometry,
    time_ns: int,
    activity_intervals: tuple[ActivityInterval, ...],
    object_recording_config: ObjectRecordingConfig,
) -> SourceTrajectory:
    """Single-sample trajectory in the node-local frame (the R4 extractor's input form)."""
    common = dict(
        source_id=_source_id(attribution),
        track_id=attribution.track_id,
        origin=TrajectoryOrigin.LIVE_TRACK,
        activity_intervals=activity_intervals,
        node_pose=geometry.node_pose,
    )
    if attribution.tier is AttributionTier.TRACK_POSITION and attribution.position_m is not None:
        return source_trajectory_from_site_positions(
            positions=[TimedSitePosition(time_ns=time_ns, position_site_m=attribution.position_m)], **common
        )
    if has_steering_direction(attribution):
        return source_trajectory_from_node_local_bearings(
            bearings=[
                TimedNodeLocalBearing(
                    time_ns=time_ns,
                    azimuth_deg=float(attribution.bearing_azimuth_deg),
                    elevation_deg=float(attribution.bearing_elevation_deg),
                )
            ],
            object_recording_config=object_recording_config,
            **common,
        )
    raise SpeechExtractionDirectionUnavailableError(
        f"attribution tier {attribution.tier.value!r} (track {attribution.track_id!r}) has no direction to steer at"
    )


def delay_and_sum_toward(
    channels: NDArray[np.float32],
    sample_rate_hz: int,
    microphone_positions_node_local_m: NDArray[np.float64],
    steering_point_node_local_m: NDArray[np.float64],
    speed_of_sound_mps: float,
) -> NDArray[np.float32]:
    """Distortionless (``w^H d = 1``) near-field delay-and-sum; output = centroid pressure."""
    channel_count, sample_count = channels.shape
    aperture_m = float(np.max(np.linalg.norm(microphone_positions_node_local_m - microphone_positions_node_local_m.mean(axis=0), axis=1)))
    # Zero padding at least as long as the largest inter-capsule delay keeps the
    # frequency-domain shift from wrapping signal around the clip edges.
    padding = int(math.ceil(2.0 * aperture_m / speed_of_sound_mps * sample_rate_hz)) + 1
    fft_size = sample_count + padding
    spectra = np.fft.rfft(channels.astype(np.float64), n=fft_size, axis=1)  # (M, F)
    frequencies_hz = np.fft.rfftfreq(fft_size, d=1.0 / float(sample_rate_hz))
    steering = ArraySteeringGeometry(microphone_positions_node_local_m, frequencies_hz, speed_of_sound_mps).steering(
        steering_point_node_local_m[None, :]
    )[0]  # (F, M)
    weights = steering / np.sum(np.abs(steering) ** 2, axis=1, keepdims=True)
    output_spectrum = np.sum(np.conj(weights) * spectra.T, axis=1)
    return np.fft.irfft(output_spectrum, n=fft_size)[:sample_count].astype(np.float32)


class _SteeredSpeechExtractorBase:
    method: SpeechExtractionMethod

    def __init__(self, *, audio_fetcher: SpeechClipAudioFetcher, dependencies: SpeechBeamExtractorDependencies) -> None:
        self._audio_fetcher = audio_fetcher
        self._dependencies = dependencies

    async def extract(self, utterance: SpeechUtterance, attribution: TrackAttribution) -> ExtractedSpeechAudio:
        return await self.extract_in_scene(utterance, SpeechExtractionScene(target=attribution))

    async def extract_in_scene(self, utterance: SpeechUtterance, scene: SpeechExtractionScene) -> ExtractedSpeechAudio:
        # Checked before touching the buffer so a direction-less row costs nothing.
        if not has_steering_direction(scene.target):
            raise SpeechExtractionDirectionUnavailableError(
                f"{self.method.value} needs a track_position or node_bearing attribution, got "
                f"{scene.target.tier.value!r} for track {scene.target.track_id!r}"
            )
        clip = await self._audio_fetcher.fetch(utterance)
        geometry = await self._dependencies.node_geometry_provider.geometry_for(utterance.node_id, clip.sensor_ids)
        config = self._dependencies.object_recording_config_provider()
        samples, notes, nulled_track_ids = await asyncio.to_thread(
            self._extract_blocking, utterance, scene, clip, geometry, config
        )
        return ExtractedSpeechAudio(
            samples=np.ascontiguousarray(samples, dtype=np.float32),
            sample_rate_hz=clip.sample_rate_hz,
            start_ns=clip.start_ns,
            method=self.method,
            notes=notes,
            nulled_track_ids=nulled_track_ids,
        )

    def _extract_blocking(
        self, utterance, scene, clip, geometry, config
    ) -> tuple[NDArray[np.float32], tuple[str, ...], tuple[str, ...]]:
        """Returns (samples, notes, ids of tracks nulled in every output frame)."""
        raise NotImplementedError

    @staticmethod
    def _utterance_midpoint_ns(utterance: SpeechUtterance) -> int:
        return (utterance.utterance_start_ns + utterance.utterance_end_ns) // 2


class DelayAndSumBeamSpeechExtractor(_SteeredSpeechExtractorBase):
    method = SpeechExtractionMethod.DELAY_AND_SUM_BEAM

    def _extract_blocking(self, utterance, scene, clip: SpeechClipAudio, geometry: SpeechNodeArrayGeometry, config):
        trajectory = steering_trajectory(
            scene.target,
            geometry=geometry,
            time_ns=self._utterance_midpoint_ns(utterance),
            activity_intervals=(),
            object_recording_config=config,
        )
        sample = trajectory.samples[0]
        samples = delay_and_sum_toward(
            clip.channels,
            clip.sample_rate_hz,
            geometry.microphone_positions_node_local_m,
            node_local_position_of_sample(sample),
            self._dependencies.tuning.speed_of_sound_mps,
        )
        note = (
            f"delay_and_sum:{scene.target.tier.value} az={sample.node_local_azimuth_deg:.1f} "
            f"el={sample.node_local_elevation_deg:.1f} distance_m={sample.node_local_distance_m:.2f} "
            f"distance_observed={sample.distance_observed}"
        )
        return samples, (note,), ()  # delay-and-sum steers only; it nulls nothing


class LcmvBeamSpeechExtractor(_SteeredSpeechExtractorBase):
    method = SpeechExtractionMethod.LCMV_BEAM

    def _extract_blocking(self, utterance, scene, clip: SpeechClipAudio, geometry: SpeechNodeArrayGeometry, config):
        midpoint_ns = self._utterance_midpoint_ns(utterance)
        clip_end_ns = utterance.clip_end_ns
        # The voiced span is the best evidence of target activity; the rolls are
        # target-silent frames for its noise covariance.
        target = steering_trajectory(
            scene.target,
            geometry=geometry,
            time_ns=midpoint_ns,
            activity_intervals=(ActivityInterval(utterance.utterance_start_ns, utterance.utterance_end_ns),),
            object_recording_config=config,
        )
        trajectories = [target]
        notes = []
        for interferer in scene.interferers:
            if not has_steering_direction(interferer):
                notes.append(f"interferer_without_direction:{interferer.track_id}")
                continue
            whole_clip = (ActivityInterval(clip.start_ns, clip_end_ns),)
            if interferer.track_id in scene.must_null_track_ids:
                clipped = whole_clip
            else:
                known = scene.activity_intervals_by_track_id.get(interferer.track_id or "", ())
                clipped = tuple(
                    ActivityInterval(max(item.start_ns, clip.start_ns), min(item.end_ns, clip_end_ns))
                    for item in known
                    if item.overlaps(clip.start_ns, clip_end_ns)
                ) or whole_clip
            trajectories.append(
                steering_trajectory(
                    interferer, geometry=geometry, time_ns=midpoint_ns, activity_intervals=clipped, object_recording_config=config
                )
            )
        result = LcmvMultiSourceExtractor(config.extraction, self._dependencies.tuning).extract(
            node_id=utterance.node_id,
            microphone_signals=clip.channels,
            sample_rate_hz=clip.sample_rate_hz,
            start_time_ns=clip.start_ns,
            microphone_positions_node_local_m=geometry.microphone_positions_node_local_m,
            trajectories=tuple(trajectories),
            must_null_source_ids=frozenset(
                trajectory.source_id for trajectory in trajectories[1:] if trajectory.track_id in scene.must_null_track_ids
            ),
        )
        summary = result.report.stems[0]
        notes.insert(
            0,
            f"lcmv:{scene.target.tier.value} covariance_tier={summary.covariance_tier.value} "
            f"nulled={','.join(summary.nulled_source_ids) or '-'} "
            f"nulled_every_frame={','.join(summary.every_output_frame_nulled_source_ids) or '-'} "
            f"dropped_nulls={','.join(f'{item.interferer_source_id}:{item.reason.value}' for item in summary.dropped_nulls) or '-'}",
        )
        # The pipeline keeps a clip with a policy-skipped talker on the strength of this list, so one
        # frame without the null keeps the talker off it.
        nulled_source_ids = set(summary.every_output_frame_nulled_source_ids)
        nulled_track_ids = tuple(
            trajectory.track_id
            for trajectory in trajectories[1:]
            if trajectory.track_id is not None and trajectory.source_id in nulled_source_ids
        )
        return result.stems[0].samples, tuple(notes), nulled_track_ids


def register_speech_beam_extractors(dependencies: SpeechBeamExtractorDependencies) -> None:
    """Register both steered methods (called by the speech pipeline factory)."""

    def _delay_and_sum(context: SpeechExtractorBuildContext) -> DelayAndSumBeamSpeechExtractor:
        return DelayAndSumBeamSpeechExtractor(audio_fetcher=context.audio_fetcher, dependencies=dependencies)

    def _lcmv(context: SpeechExtractorBuildContext) -> LcmvBeamSpeechExtractor:
        return LcmvBeamSpeechExtractor(audio_fetcher=context.audio_fetcher, dependencies=dependencies)

    register_speech_extractor(SpeechExtractionMethod.DELAY_AND_SUM_BEAM, _delay_and_sum)
    register_speech_extractor(SpeechExtractionMethod.LCMV_BEAM, _lcmv)


def register_speech_beam_extractors_for_host(host: Any) -> None:
    """Production wiring from a ``FusionNode`` (used by ``build_speech_pipeline``)."""
    from minimappr.core.speech_node_array_geometry import RegistrySpeechNodeArrayGeometryProvider

    register_speech_beam_extractors(
        SpeechBeamExtractorDependencies(
            node_geometry_provider=RegistrySpeechNodeArrayGeometryProvider(registry=host.registry),
            object_recording_config_provider=host.settings.object_recording_config,
        )
    )
