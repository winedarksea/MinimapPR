"""Shared builders for tests/test_recording_render_pipeline_integration*.py.

Scenes use the extractor's own nominal manifold (``object_render_simulation``)
with the node posed in the site frame (optionally rotated): each source sits at a
site position, is rotated into the node body frame with ``world_to_node_local``
and rendered at the capsules. The capture is written through the R6 raw store as
GPS-stamped 960-sample frames, exactly what a live session leaves behind, and the
pipeline renders it back from there.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from minimappr.config import Settings
from minimappr.core.capture_session import CaptureSessionRecord, CaptureState
from minimappr.core.cross_node_beamform import world_to_node_local
from minimappr.models import NodeOrientation
from minimappr.object_render.listener_frame_trajectories import (
    NodePose,
    TimedSitePosition,
    polar_from_cartesian,
    source_trajectory_from_site_positions,
)
from minimappr.object_render.types import ActivityInterval, SourceTrajectory, TrajectoryOrigin
from minimappr.recording_render.object_recording_exports import ObjectRecordingExportConfig
from minimappr.recording_render.object_recording_session_render import ObjectRecordingRenderSettings
from minimappr.recording_render.pipeline import IamfPipeline
from minimappr.recording_render.third_order_scene_export import ThirdOrderSceneExportConfig
from minimappr.recording_render.trajectories import InjectedSourceTrajectoryProvider
from minimappr.recording_store.raw_store_writer import RawRecordingStoreWriter
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M
from tests.object_render_simulation import CENTRED_POSITIONS_M, band_limited_noise, render_source_to_microphones
from tests.recording_store_test_support import FRAME_SAMPLES, append_node_frame, sensor_ids_for_node

SAMPLE_RATE_HZ = 48_000
SESSION_START_NS = 1_763_700_000_000_000_000
NANOSECONDS_PER_SECOND = 1_000_000_000
SENSOR_NOISE_RMS = 3e-4
SOURCE_RMS = 0.05


@dataclass(frozen=True)
class SyntheticSource:
    source_id: str
    site_position_m: tuple[float, float, float]
    active_spans_s: tuple[tuple[float, float], ...]
    band_hz: tuple[float, float] = (500.0, 6000.0)
    label: str | None = None


@dataclass(frozen=True)
class SyntheticNode:
    node_id: str
    position_site_m: tuple[float, float, float]
    yaw_deg: float = 0.0

    @property
    def pose(self) -> NodePose:
        orientation = NodeOrientation(yaw_deg=self.yaw_deg) if self.yaw_deg else None
        return NodePose(self.node_id, self.position_site_m, orientation)

    def node_row(self) -> dict:
        return {
            "position_m": list(self.position_site_m),
            "orientation": {"yaw_deg": self.yaw_deg},
            "sensor_offsets_m": SIRITH_MIC_POSITIONS_M.tolist(),
        }

    def node_local_position(self, site_position_m) -> np.ndarray:
        pose = self.pose
        return np.asarray(world_to_node_local(site_position_m, np.asarray(pose.position_site_m), pose.orientation))

    def centroid_relative_position(self, site_position_m) -> np.ndarray:
        """Source position seen from the capsule centroid, body frame (what the capsules physically hear)."""
        return self.node_local_position(site_position_m) - SIRITH_MIC_POSITIONS_M.mean(axis=0)

    def centroid_distance_m(self, site_position_m) -> float:
        return float(np.linalg.norm(self.centroid_relative_position(site_position_m)))

    def listener_direction_deg(self, site_position_m) -> tuple[float, float]:
        azimuth, elevation, _ = polar_from_cartesian(self.node_local_position(site_position_m))
        return azimuth, elevation


def dry_source_signals(sources, duration_s: float, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sample_count = int(round(duration_s * SAMPLE_RATE_HZ))
    signals = {}
    for source in sources:
        noise = band_limited_noise(rng, sample_count, *source.band_hz) * SOURCE_RMS
        gate = np.zeros(sample_count)
        for start_s, end_s in source.active_spans_s:
            gate[int(start_s * SAMPLE_RATE_HZ) : int(end_s * SAMPLE_RATE_HZ)] = 1.0
        signals[source.source_id] = noise * gate
    return signals


def render_node_capture(
    node: SyntheticNode,
    sources,
    dry: dict[str, np.ndarray],
    *,
    seed: int,
    delays_s: dict[str, float] | None = None,
) -> np.ndarray:
    """(4, n) capsule signals at ``node``; ``delays_s`` adds a per-source bulk propagation delay."""
    rng = np.random.default_rng(seed + 1000)
    sample_count = next(iter(dry.values())).size
    capture = rng.standard_normal((SIRITH_MIC_POSITIONS_M.shape[0], sample_count)) * SENSOR_NOISE_RMS
    for source in sources:
        signal = dry[source.source_id]
        if delays_s:
            signal = fractional_delay(signal, delays_s[source.source_id] * SAMPLE_RATE_HZ)
        capture += render_source_to_microphones(signal, node.centroid_relative_position(source.site_position_m), CENTRED_POSITIONS_M)
    return capture.astype(np.float32)


def fractional_delay(signal: np.ndarray, delay_samples: float) -> np.ndarray:
    fft_size = 1 << int(np.ceil(np.log2(signal.size + abs(delay_samples) + 4096)))
    spectrum = np.fft.rfft(signal, n=fft_size)
    frequencies = np.fft.rfftfreq(fft_size)
    return np.fft.irfft(spectrum * np.exp(-2j * np.pi * frequencies * delay_samples), n=fft_size)[: signal.size]


def write_raw_store(
    raw_store_path: Path,
    captures: dict[str, np.ndarray],
    *,
    lost_frames: dict[str, set[int]] | None = None,
    start_time_ns: int = SESSION_START_NS,
) -> None:
    """Every node's capture as PCM16 960-sample GPS-stamped frames through the real writer."""
    node_channels = {node_id: sensor_ids_for_node(node_id, capture.shape[0]) for node_id, capture in captures.items()}
    writer = RawRecordingStoreWriter(session_id=raw_store_path.name, session_directory=raw_store_path, node_channel_map=node_channels)
    writer.start()
    for node_id, capture in captures.items():
        for slot in range(capture.shape[1] // FRAME_SAMPLES):
            if lost_frames and slot in lost_frames.get(node_id, set()):
                continue
            start_ns = start_time_ns + slot * FRAME_SAMPLES * NANOSECONDS_PER_SECOND // SAMPLE_RATE_HZ
            frame = capture[:, slot * FRAME_SAMPLES : (slot + 1) * FRAME_SAMPLES]
            append_node_frame(writer, node_channels[node_id], start_ns, frame, time_quality="gps_locked")
    status = writer.close(timeout_seconds=120)
    assert status.state.value == "closed", status


def site_positioned_trajectory(node: SyntheticNode, source: SyntheticSource, end_s: float) -> SourceTrajectory:
    """What a live multi-node track gives the renderer: an observed site position, posed into the node frame."""
    positions = [
        TimedSitePosition(SESSION_START_NS, source.site_position_m, True),
        TimedSitePosition(SESSION_START_NS + int(end_s * NANOSECONDS_PER_SECOND), source.site_position_m, True),
    ]
    activity = tuple(
        ActivityInterval(SESSION_START_NS + int(a * NANOSECONDS_PER_SECOND), SESSION_START_NS + int(b * NANOSECONDS_PER_SECOND))
        for a, b in source.active_spans_s
    )
    return source_trajectory_from_site_positions(
        source_id=source.source_id, track_id=source.source_id, origin=TrajectoryOrigin.LIVE_TRACK,
        positions=positions, activity_intervals=activity, node_pose=node.pose, label=source.label,
    )


@dataclass
class FakeRecordingStorage:
    """Storage stub: node rows, no live tracks, one optional session row."""

    node_rows: dict[str, dict] = field(default_factory=dict)
    session_rows: dict[str, dict] = field(default_factory=dict)
    registered_artifacts: list[dict] = field(default_factory=list)

    async def get_node_by_id(self, node_id: str):
        return self.node_rows.get(node_id)

    async def get_capture_session(self, session_id: str):
        return self.session_rows.get(session_id)

    async def query_source_trajectory_points(self, *, start_ns, end_ns, track_ids=None, limit=100_000):
        return []

    async def query_track_activity_intervals(self, *, start_ns, end_ns, track_ids=None, limit=100_000):
        return []

    async def query_tracks_in_window(self, start_ns, end_ns):
        return []

    async def insert_large_artifact_for_session(self, **kwargs):
        self.registered_artifacts.append(kwargs)


def deterministic_render_settings(**exports_overrides) -> ObjectRecordingRenderSettings:
    third_order = ThirdOrderSceneExportConfig(dither_seed=0)
    exports = ObjectRecordingExportConfig(third_order=third_order)
    if exports_overrides:
        exports = replace(exports, **exports_overrides)
    return ObjectRecordingRenderSettings(exports=exports)


def build_pipeline(
    storage, *, trajectories=None, settings: Settings | None = None, render_settings=None, sidecar_url: str | None = None
) -> IamfPipeline:
    settings = settings or Settings()
    return IamfPipeline(
        sidecar_url=sidecar_url,
        db_storage=storage,
        object_recording_config=settings.object_recording_config(),
        onset_clustering_config=settings.onset_srp_clustering_config(),
        trajectory_provider=None if trajectories is None else InjectedSourceTrajectoryProvider(trajectories),
        render_settings=render_settings or deterministic_render_settings(),
    )


def raw_store_session_record(
    session_id: str, node_id: str, work_dir: Path, raw_store_path: Path, duration_s: float, *, start_time_ns: int = SESSION_START_NS
) -> CaptureSessionRecord:
    return CaptureSessionRecord(
        session_id=session_id, state=CaptureState.PROCESSING, stream_key=node_id, range_lease_id=None,
        start_time_ns=start_time_ns, end_time_ns=start_time_ns + int(duration_s * NANOSECONDS_PER_SECOND),
        first_frame_pts_ns=None, work_dir=work_dir, video_path=None, ambix_path=None, iamf_path=None,
        youtube_path=None, error=None, include_video=False, raw_store_path=raw_store_path,
        render_audio_source="raw_store",
    )
