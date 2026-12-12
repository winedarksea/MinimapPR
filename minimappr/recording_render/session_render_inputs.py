"""Resolve what a session render needs before any DSP: audio, geometry, trajectories.

The listener is the session's recording node (``stream_key``; the re-render
route passes it as ``listener_node_id``). Other nodes are rendered only from the
raw store (the in-memory mirror holds the listener node only), each placed on
the listener's render window by packet timestamps.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from minimappr.core.object_recording_config import ObjectRecordingConfig
from minimappr.core.source_trajectory import SourceTrajectoryPoint
from minimappr.object_render.cross_node_alignment import NodeTimeQualitySummary
from minimappr.recording_render.multi_node_object_render import RenderNodeInputs
from minimappr.recording_render.node_render_audio import NodeRenderAudio
from minimappr.recording_render.node_render_geometry import resolve_node_render_geometry
from minimappr.recording_render.raw_store_audio_source import read_node_audio_from_raw_store
from minimappr.recording_render.trajectories import (
    SourceTrajectoryProvider,
    TrajectoryProviderResult,
    TrajectoryRequest,
)
from minimappr.recording_store.raw_store_reader import RawRecordingStoreReader


async def render_node_inputs(
    db_storage: Any, audio: NodeRenderAudio, time_quality: NodeTimeQualitySummary | None
) -> RenderNodeInputs:
    geometry = await resolve_node_render_geometry(db_storage, audio.node_id, audio.channel_count)
    return RenderNodeInputs(audio=audio, geometry=geometry, time_quality=time_quality)


async def load_other_raw_store_nodes(
    db_storage: Any,
    raw_store_path: Path,
    *,
    listener_raw_node_id: str,
    node_ids: tuple[str, ...] | None,
    start_time_ns: int,
    end_time_ns: int,
    scratch_dir: Path,
) -> list[RenderNodeInputs]:
    """Every other node in the raw store (or in ``node_ids``) on the listener's render window."""
    available = RawRecordingStoreReader(Path(raw_store_path)).node_ids()
    wanted = [node for node in (node_ids or tuple(available)) if node != listener_raw_node_id and node in available]
    inputs = []
    for node_id in wanted:
        audio, time_quality = await asyncio.to_thread(
            read_node_audio_from_raw_store,
            raw_store_path,
            node_id,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            scratch_dir=scratch_dir,
        )
        inputs.append(await render_node_inputs(db_storage, audio, time_quality))
    return inputs


async def listener_trajectories(
    provider: SourceTrajectoryProvider,
    listener: RenderNodeInputs,
    *,
    start_time_ns: int,
    end_time_ns: int,
    config: ObjectRecordingConfig,
) -> TrajectoryProviderResult:
    return await provider.source_trajectories(
        TrajectoryRequest(
            node_id=listener.node_id,
            node_pose=listener.geometry.node_pose,
            start_time_ns=start_time_ns,
            end_time_ns=end_time_ns,
            object_recording_config=config,
            node_audio=listener.audio,
            microphone_positions_node_local_m=listener.geometry.microphone_positions_node_local_m,
        )
    )


async def site_points_for_tracks(
    db_storage: Any,
    trajectories: Sequence[Any],  # SourceTrajectory
    *,
    start_time_ns: int,
    end_time_ns: int,
) -> dict[str, tuple[SourceTrajectoryPoint, ...]]:
    """Stored site-ENU solves of every live track the trajectories link to, grouped by track id.

    Offline-only sources (no ``track_id``) and a render without storage (CLI) have none.
    """
    track_ids = sorted({trajectory.track_id for trajectory in trajectories if trajectory.track_id})
    if db_storage is None or not track_ids:
        return {}
    points = await db_storage.query_source_trajectory_points(
        start_ns=start_time_ns, end_ns=end_time_ns, track_ids=track_ids
    )
    grouped: dict[str, list[SourceTrajectoryPoint]] = defaultdict(list)
    for point in points:
        grouped[point.track_id].append(point)
    return {track_id: tuple(track_points) for track_id, track_points in grouped.items()}
