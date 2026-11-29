"""Which source trajectories a recording render uses, chosen by an explicit policy.

* ``OfflineOnsetLocalizerTrajectoryProvider`` (default): M7's offline localizer
  re-run over the node's whole render audio (``localize_offline_node_sources``)
  plus cross-span linking (``link_offline_source_tracks``); every confirmed
  track becomes a bearing-only ``SourceTrajectory``
  (``TrajectoryOrigin.OFFLINE_ONSET_LOCALIZER``, nominal distance flagged
  unobserved). It needs no live solver and no storage.
* ``live_track``: R8's ``LiveTrackSourceTrajectoryProvider`` (positions solved
  live during the recording, M8's stored trajectory points).

``RecordingTrajectorySourcePolicy`` picks one; the result's ``provider_kind`` is
the provider actually used and its notes say why, so the manifest records the
choice. Finding nothing is a result, not a reason to try something else, except
under ``live_track_else_offline``, where that fallback *is* the configured
policy and is recorded as such. Zero trajectories means zero objects: the bed is
then the plain A-to-B of the capture.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from minimappr.config import OnsetSrpClusteringConfig
from minimappr.core.offline_multi_source_localization import (
    OfflineMultiSourceLocalizationConfig,
    localize_offline_node_sources,
)
from minimappr.core.offline_source_track_linking import OfflineSourceTrackLinkingConfig, link_offline_source_tracks
from minimappr.object_render.listener_frame_trajectories import (
    NodePose,
    source_trajectory_from_node_local_bearings,
)
from minimappr.object_render.types import TrajectoryOrigin
from minimappr.recording_render.trajectories import (
    LiveTrackSourceTrajectoryProvider,
    SourceTrajectoryProvider,
    TrajectoryProviderResult,
    TrajectoryRequest,
)
from minimappr.spatial_audio.geometry import SPEED_OF_SOUND_MPS

logger = logging.getLogger(__name__)

PROVIDER_KIND_OFFLINE_ONSET_LOCALIZER = TrajectoryOrigin.OFFLINE_ONSET_LOCALIZER.value
POSITION_TIER_NODE_LOCAL_BEARINGS = "offline_node_local_bearings"
ACTIVITY_TIER_BAND_SNR_FOLLOWED = "offline_band_snr_followed"


class RecordingTrajectorySourcePolicy(StrEnum):
    OFFLINE_ONSET_LOCALIZER = "offline_onset_localizer"
    LIVE_TRACK = "live_track"
    LIVE_TRACK_ELSE_OFFLINE = "live_track_else_offline"


@dataclass(frozen=True, slots=True)
class OfflineTrajectoryProviderConfig:
    """``audio_block_sample_count``: block size fed to the localizer (100 ms at 48 kHz, M7's
    acceptance setting). ``sound_speed_mps``: the localizer's propagation speed (the
    render has no live weather reading). ``unposed_node_origin_m``: a node without a site
    pose still renders (its listener frame is its own body frame); the pose used then
    puts it here, and a note says so."""

    audio_block_sample_count: int = 4800
    sound_speed_mps: float = SPEED_OF_SOUND_MPS
    unposed_node_origin_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    localization: OfflineMultiSourceLocalizationConfig = field(default_factory=OfflineMultiSourceLocalizationConfig)
    linking: OfflineSourceTrackLinkingConfig = field(default_factory=OfflineSourceTrackLinkingConfig)

    def __post_init__(self) -> None:
        if self.audio_block_sample_count <= 0:
            raise ValueError("audio_block_sample_count must be positive")
        if not self.sound_speed_mps > 0.0:
            raise ValueError("sound_speed_mps must be > 0")


class OfflineOnsetLocalizerTrajectoryProvider:
    """M7 offline localizer + linking over the request's node audio -> bearing-only trajectories."""

    provider_kind = PROVIDER_KIND_OFFLINE_ONSET_LOCALIZER

    def __init__(
        self,
        base_onset_clustering_config: OnsetSrpClusteringConfig,
        config: OfflineTrajectoryProviderConfig | None = None,
    ) -> None:
        self._base_onset_clustering_config = base_onset_clustering_config
        self._config = config or OfflineTrajectoryProviderConfig()

    async def source_trajectories(self, request: TrajectoryRequest) -> TrajectoryProviderResult:
        if request.node_audio is None or request.microphone_positions_node_local_m is None:
            raise ValueError("the offline localizer needs the node's render audio and capsule geometry")
        if request.object_recording_config is None:
            raise ValueError("the offline localizer needs the ObjectRecordingConfig (nominal distance)")
        return await asyncio.to_thread(self._localize, request)

    def _localize(self, request: TrajectoryRequest) -> TrajectoryProviderResult:
        audio = request.node_audio
        notes: list[str] = []
        try:
            localization = localize_offline_node_sources(
                node_id=request.node_id,
                audio_blocks=audio.audio_blocks(self._config.audio_block_sample_count),
                microphone_positions_node_local_m=np.asarray(request.microphone_positions_node_local_m, dtype=np.float64),
                sample_rate_hz=audio.sample_rate_hz,
                sound_speed_mps=self._config.sound_speed_mps,
                base_onset_clustering_config=self._base_onset_clustering_config,
                config=self._config.localization,
            )
        except ValueError as exc:
            return TrajectoryProviderResult(self.provider_kind, (), notes=(f"offline localizer found no sources: {exc}",))
        linking = link_offline_source_tracks(localization, self._config.linking)
        node_pose = request.node_pose
        if node_pose is None:
            node_pose = NodePose(request.node_id, self._config.unposed_node_origin_m, None)
            notes.append(f"node {request.node_id!r} has no site pose: bearings stay in its body frame")
        trajectories = []
        track_sources: dict[str, dict[str, str]] = {}
        for track in linking.confirmed_tracks:
            trajectories.append(
                source_trajectory_from_node_local_bearings(
                    source_id=track.track_id,
                    track_id=None,
                    origin=TrajectoryOrigin.OFFLINE_ONSET_LOCALIZER,
                    bearings=track.bearings,
                    activity_intervals=track.activity_intervals,
                    node_pose=node_pose,
                    object_recording_config=request.object_recording_config,
                )
            )
            track_sources[track.track_id] = {
                "positions": POSITION_TIER_NODE_LOCAL_BEARINGS,
                "activity": ACTIVITY_TIER_BAND_SNR_FOLLOWED,
            }
        notes.append(
            f"offline localizer: {len(localization.detections)} detections over {len(localization.span_reports)} spans, "
            f"{len(linking.confirmed_tracks)} confirmed / {len(linking.rejected_tracks)} rejected tracks, "
            f"cpu rtf {localization.cpu_real_time_factor:.3f}"
        )
        if not trajectories:
            notes.append("offline localizer confirmed no sources: zero objects, bed is the plain A-to-B capture")
        return TrajectoryProviderResult(self.provider_kind, tuple(trajectories), track_sources, tuple(notes))


class PolicySelectedTrajectoryProvider:
    """Applies ``RecordingTrajectorySourcePolicy``; the result names the provider used and why."""

    def __init__(
        self,
        policy: RecordingTrajectorySourcePolicy,
        *,
        offline_provider: SourceTrajectoryProvider,
        live_provider: SourceTrajectoryProvider,
    ) -> None:
        self.policy = RecordingTrajectorySourcePolicy(policy)
        self._offline_provider = offline_provider
        self._live_provider = live_provider

    @property
    def provider_kind(self) -> str:
        return f"policy:{self.policy.value}"

    async def source_trajectories(self, request: TrajectoryRequest) -> TrajectoryProviderResult:
        policy_note = f"trajectory policy {self.policy.value}"
        if self.policy is RecordingTrajectorySourcePolicy.OFFLINE_ONSET_LOCALIZER:
            return _with_note(await self._offline_provider.source_trajectories(request), policy_note)
        live = await self._live_provider.source_trajectories(request)
        if self.policy is RecordingTrajectorySourcePolicy.LIVE_TRACK or live.trajectories:
            return _with_note(live, policy_note)
        offline = await self._offline_provider.source_trajectories(request)
        return _with_note(
            offline,
            policy_note,
            "no renderable live tracks: offline localizer used as configured",
            *(f"live: {note}" for note in live.notes),
        )


def build_recording_trajectory_provider(
    policy: RecordingTrajectorySourcePolicy | str,
    *,
    storage: Any,
    base_onset_clustering_config: OnsetSrpClusteringConfig,
    offline_config: OfflineTrajectoryProviderConfig | None = None,
) -> PolicySelectedTrajectoryProvider:
    return PolicySelectedTrajectoryProvider(
        RecordingTrajectorySourcePolicy(policy),
        offline_provider=OfflineOnsetLocalizerTrajectoryProvider(base_onset_clustering_config, offline_config),
        live_provider=LiveTrackSourceTrajectoryProvider(storage),
    )


def _with_note(result: TrajectoryProviderResult, *notes: str) -> TrajectoryProviderResult:
    return TrajectoryProviderResult(
        result.provider_kind, result.trajectories, dict(result.track_sources), tuple(notes) + tuple(result.notes)
    )
