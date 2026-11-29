"""Drive a simulated scene through a production-shaped recording session, then download it.

Path (as close to a live box as a test gets):
  minimappr-sim ``render-bundle --stems`` scene
  -> 960-sample GPS-stamped frames appended per sensor into the live ``MultiSensorBuffer``
  -> ``CaptureSessionManager`` built by ``runtime_bootstrap._build_capture_manager`` (real SQLite
     ``Storage``, raw-store write-through, R13 ``IamfPipeline`` with the configured offline
     localizer trajectory source) -> stop -> post-processing render -> session row persisted
  -> every export downloaded through the recording routes (``TestClient``).
Ground-truth renders re-render the same session from its stored raw audio with injected
trajectories (``IamfPipeline.rerender``), so both trajectory sources score the same capture.

Rotated node: the sim renders unrotated nodes only, so a rotation is declared instead: the node
row carries ``yaw_deg`` and body-frame capsule offsets ``R^T o`` (site offsets ``o``). The physical
capture is unchanged and every downstream stage sees a node yawed by ``yaw_deg``.
"""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import soundfile

from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.capture_session import CaptureStartRequest, CaptureState
from minimappr.models import NodeCapability, NodeOrientation, NodeSpec, NodeType
from minimappr.object_render.types import (
    ActivityInterval,
    RecordingRenderRequest,
    RecordingRenderResult,
    SourceDirectionSample,
    SourceTrajectory,
    TrajectoryOrigin,
)
from minimappr.recording_render.trajectories import InjectedSourceTrajectoryProvider
from minimappr.sim.separation.recording_export_scoring import SceneSourceTruth, build_scene_source_truths
from minimappr.sim.separation.separation_scene_catalog import scene_by_id
from minimappr.sim.separation.separation_scene_rendering import RenderedSeparationScene, load_rendered_scene, render_scene_bundle
from minimappr.spatial_audio.geometry import orientation_rotation_matrix
from tests.recording_render_integration_support import FakeRecordingStorage

FRAME_SAMPLES = 960
NANOSECONDS_PER_SECOND = 1_000_000_000
REFERENCE_CHANNEL = 0
SCENE_RENDER_TIMEOUT_SECONDS = 180.0
LIVE_BUFFER_SECONDS = 32.0
SESSION_CAP_HEADROOM_SECONDS = 60.0
TERMINAL_WAIT_SECONDS = 600.0
TIME_QUALITY_GPS = "gps_locked"
# The replay outruns real time; keep the raw-store writer queue inside its bound (live pace never fills it).
WRITER_QUEUE_HIGH_WATER_SENSOR_FRAMES = 4000
WRITER_QUEUE_CHECK_EVERY_SLOTS = 200
WRITER_QUEUE_DRAIN_SLEEP_SECONDS = 0.01
DOWNLOAD_FORMATS = ("adm", "ambix", "iamf", "stems", "trajectories", "raw")


@dataclass(frozen=True)
class QualificationScene:
    """One scene as a node hears it: PCM16-exact capture, frame-truncated, plus its truth."""

    scene_id: str
    rendered: RenderedSeparationScene
    capture: np.ndarray  # float32 (4, n), n a multiple of FRAME_SAMPLES
    sample_rate_hz: int
    audio_start_ns: int
    node_id: str
    node_position_site_m: tuple[float, float, float]
    node_orientation: NodeOrientation | None
    body_frame_microphone_offsets_m: np.ndarray
    truths: dict[str, SceneSourceTruth]

    @property
    def ground_truth(self):
        return self.rendered.ground_truth

    @property
    def duration_s(self) -> float:
        return self.capture.shape[1] / self.sample_rate_hz

    def node_row(self) -> dict:
        orientation = self.node_orientation or NodeOrientation()
        return {
            "position_m": list(self.node_position_site_m),
            "orientation": orientation.model_dump(),
            "sensor_offsets_m": self.body_frame_microphone_offsets_m.tolist(),
        }


def load_qualification_scene(
    scene_id: str,
    cache_directory: Path,
    sim_binary: Path,
    *,
    yaw_deg: float = 0.0,
    lone_source_id: str | None = None,
) -> QualificationScene:
    """Render (cached) and load a catalog scene; ``lone_source_id`` keeps one source + ambient only."""
    scene = scene_by_id(scene_id)
    bundle_path = render_scene_bundle(scene, cache_directory, sim_binary, SCENE_RENDER_TIMEOUT_SECONDS)
    rendered = load_rendered_scene(bundle_path, scene, REFERENCE_CHANNEL)
    with zipfile.ZipFile(bundle_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
    node = next(entry for entry in manifest["nodes"] if entry["node_id"] == scene.node_id)
    mixture = rendered.mixture
    if lone_source_id is not None:
        bundle = rendered.ground_truth.stem_bundle
        mixture = bundle.source_stem(scene.node_id, lone_source_id) + bundle.residual_stem(scene.node_id)
        rendered = replace(rendered, ground_truth=replace(rendered.ground_truth, scored_source_ids=(lone_source_id,)))
    usable = mixture.shape[1] - mixture.shape[1] % FRAME_SAMPLES
    # PCM16-exact, as the node would have sent it.
    capture = (np.round(np.clip(mixture[:, :usable], -1.0, 1.0 - 2**-15) * 32768.0) / 32768.0).astype(np.float32)
    orientation = NodeOrientation(yaw_deg=yaw_deg) if yaw_deg else None
    site_offsets = np.asarray(node["sensor_offsets_m"], dtype=np.float64)
    return QualificationScene(
        scene_id=scene_id if lone_source_id is None else f"{scene_id}:{lone_source_id}_alone",
        rendered=rendered,
        capture=capture,
        sample_rate_hz=rendered.ground_truth.sample_rate_hz,
        audio_start_ns=int(node["audio_start_time_ns"]),
        node_id=scene.node_id,
        node_position_site_m=tuple(float(v) for v in node["position_m"]),
        node_orientation=orientation,
        body_frame_microphone_offsets_m=site_offsets @ orientation_rotation_matrix(orientation),
        truths=build_scene_source_truths(rendered.ground_truth, orientation),
    )


def ground_truth_source_trajectories(scene: QualificationScene) -> list[SourceTrajectory]:
    """Truth as an observed (live-track style) trajectory in the node/listener frame."""
    from minimappr.sim.separation.spatial_direction_metrics import azimuth_elevation_deg_from_direction_vectors

    trajectories = []
    for source_id, truth in scene.truths.items():
        azimuth, elevation = azimuth_elevation_deg_from_direction_vectors(truth.listener_positions_m)
        distance = np.linalg.norm(truth.listener_positions_m, axis=1)
        to_ns = lambda seconds: scene.audio_start_ns + int(round(seconds * NANOSECONDS_PER_SECOND))
        samples = tuple(
            SourceDirectionSample(to_ns(t), float(a), float(e), float(d), float(a), float(e), float(d), True)
            for t, a, e, d in zip(truth.times_s, azimuth, elevation, distance, strict=True)
        )
        intervals = tuple(ActivityInterval(to_ns(start), to_ns(end)) for start, end in truth.activity_intervals_s)
        trajectories.append(
            SourceTrajectory(source_id, source_id, scene.node_id, TrajectoryOrigin.LIVE_TRACK, samples, intervals)
        )
    return trajectories


@dataclass
class ReplayedSession:
    session_id: str
    db_path: Path
    settings: Settings
    state: str
    error: str | None
    stop_reason: str | None
    render_status: dict[str, str]
    render_errors: dict[str, str]
    render_audio_source: str | None
    object_count: int | None
    manifest_path: Path | None
    raw_store_path: Path | None
    work_dir: Path
    start_time_ns: int
    end_time_ns: int
    youtube_path: Path | None = None
    feed_seconds: float = 0.0
    render_seconds: float = 0.0


class _SceneClock:
    """Wall clock the capture manager stamps start/stop with: the scene's audio timeline."""

    def __init__(self, now_ns: int) -> None:
        self.now_ns = now_ns

    def __call__(self) -> int:
        return self.now_ns


def recording_settings(workspace: Path, duration_s: float, **overrides) -> Settings:
    return Settings(
        object_recording_raw_root_dir=workspace / "recordings_raw",
        large_artifact_dir=workspace / "artifacts",
        capture_final_tracks_settle_seconds=0.0,
        object_recording_max_duration_seconds=max(300.0, duration_s + SESSION_CAP_HEADROOM_SECONDS),
        **overrides,
    )


async def register_scene_node(storage, node_id: str, node_row: dict) -> None:
    spec = NodeSpec(
        id=node_id, node_type=NodeType.SIRITH_TETRA, position_m=tuple(node_row["position_m"]),
        sensor_offsets_m=[tuple(offset) for offset in node_row["sensor_offsets_m"]],
        orientation=NodeOrientation(**node_row["orientation"]),
        capabilities=[NodeCapability.AUDIO, NodeCapability.ARRAY_LOCALIZATION],
    )
    await storage.upsert_node(spec, last_seen_ns=0)


async def record_session(
    *,
    workspace: Path,
    node_id: str,
    node_row: dict,
    audio_start_ns: int,
    sample_rate_hz: int,
    frame_source,
    duration_s: float,
    settings: Settings,
    terminal_wait_seconds: float = TERMINAL_WAIT_SECONDS,
) -> ReplayedSession:
    """Start a recording, feed ``frame_source`` (yields (slot, (4, FRAME_SAMPLES) float32 | None=lost)), stop, render."""
    from minimappr.api.live import LiveEventHub
    from minimappr.runtime_bootstrap import _build_capture_manager
    from minimappr.storage.db import Storage

    db_path = workspace / "minimappr.sqlite"
    storage = Storage(db_path)
    await storage.initialize()
    try:
        await register_scene_node(storage, node_id, node_row)
        live_buffer = MultiSensorBuffer(max_duration_seconds=LIVE_BUFFER_SECONDS)
        manager = _build_capture_manager(
            settings, live_hub=LiveEventHub(), sidecar_url=None, storage=storage, multi_sensor_buffer=live_buffer
        )
        clock = _SceneClock(audio_start_ns)
        manager._wall_clock_ns = clock  # packet time stands in for wall time (GPS-locked node)
        sensor_ids = [f"{node_id}:mic{index}" for index in range(len(node_row["sensor_offsets_m"]))]
        record = await manager.start(CaptureStartRequest(
            stream_key=node_id, work_dir=workspace / "captures", multi_sensor_buffer=live_buffer,
            channel_sensor_ids=sensor_ids, max_duration_s=settings.object_recording_max_duration_seconds,
            record_video=False,
        ))
        if record.state is not CaptureState.RECORDING:
            raise RuntimeError(f"recording did not start: {record.error}")
        loop = asyncio.get_running_loop()
        fed_at = loop.time()
        for slot, frame in frame_source:
            if slot % WRITER_QUEUE_CHECK_EVERY_SLOTS == 0 and record.raw_store_writer is not None:
                while record.raw_store_writer.status().queued_sensor_frames > WRITER_QUEUE_HIGH_WATER_SENSOR_FRAMES:
                    await asyncio.sleep(WRITER_QUEUE_DRAIN_SLEEP_SECONDS)
            if frame is None:
                continue
            start_ns = audio_start_ns + slot * FRAME_SAMPLES * NANOSECONDS_PER_SECOND // sample_rate_hz
            for channel, sensor_id in enumerate(sensor_ids):
                await live_buffer.append(
                    sensor_id, sample_rate_hz, start_ns, frame[channel], start_sample_index=slot * FRAME_SAMPLES,
                    time_quality=TIME_QUALITY_GPS, sequence=slot,
                )
        clock.now_ns = audio_start_ns + int(round(duration_s * NANOSECONDS_PER_SECOND))
        stopped_at = loop.time()
        await manager.stop(record.session_id)
        deadline = stopped_at + terminal_wait_seconds
        while record.state not in (CaptureState.COMPLETED, CaptureState.FAILED):
            if loop.time() > deadline:
                raise TimeoutError(f"session {record.session_id} still {record.state}")
            await asyncio.sleep(0.05)
        render_seconds = loop.time() - stopped_at
        await asyncio.sleep(0.1)  # let the final session-update callback persist the row
        return ReplayedSession(
            session_id=record.session_id, db_path=db_path, settings=settings, state=record.state.value,
            error=record.error, stop_reason=record.stop_reason, render_status=dict(record.render_status),
            render_errors=dict(record.render_errors), render_audio_source=record.render_audio_source,
            object_count=record.object_count, manifest_path=record.manifest_path,
            raw_store_path=record.raw_store_path, work_dir=record.work_dir, start_time_ns=record.start_time_ns,
            end_time_ns=record.end_time_ns, youtube_path=record.youtube_path,
            feed_seconds=stopped_at - fed_at, render_seconds=render_seconds,
        )
    finally:
        await storage.close()


def scene_frames(capture: np.ndarray):
    for slot in range(capture.shape[1] // FRAME_SAMPLES):
        yield slot, capture[:, slot * FRAME_SAMPLES : (slot + 1) * FRAME_SAMPLES]


def replay_scene_through_recording_session(scene: QualificationScene, workspace: Path) -> ReplayedSession:
    workspace.mkdir(parents=True, exist_ok=True)
    return asyncio.run(record_session(
        workspace=workspace, node_id=scene.node_id, node_row=scene.node_row(), audio_start_ns=scene.audio_start_ns,
        sample_rate_hz=scene.sample_rate_hz, frame_source=scene_frames(scene.capture), duration_s=scene.duration_s,
        settings=recording_settings(workspace, scene.duration_s),
    ))


@dataclass
class DownloadedExports:
    directory: Path
    status_codes: dict[str, int] = field(default_factory=dict)
    paths: dict[str, Path] = field(default_factory=dict)
    stems_archive_names: list[str] = field(default_factory=list)
    raw_archive_names: list[str] = field(default_factory=list)
    trajectories: dict = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)

    def object_source_ids(self) -> list[str]:
        return [document["source_id"] for document in self.trajectories.get("objects", [])]

    def stems(self) -> dict[str, np.ndarray]:
        """Exported stems by object source id (from the downloaded zip)."""
        return load_stems_from_directory(self.directory / "stems", self.object_source_ids())

    def residual_bed(self) -> np.ndarray:
        return load_residual_bed_from_directory(self.directory / "stems")

    def ambix(self) -> np.ndarray:
        return soundfile.read(str(self.paths["ambix"]), dtype="float64", always_2d=True)[0].T


def download_recording_exports(session: ReplayedSession, directory: Path) -> DownloadedExports:
    """Every object-recording format (and the legacy MP4) through the HTTP routes."""
    from fastapi.testclient import TestClient

    from tests.recording_export_test_support import build_recording_test_app

    directory.mkdir(parents=True, exist_ok=True)
    downloads = DownloadedExports(directory)
    sid = session.session_id
    with TestClient(build_recording_test_app(session.db_path, session.settings)) as client:
        downloads.manifest = client.get(f"/api/v1/recordings/{sid}/manifest").json()
        for export_format in (*DOWNLOAD_FORMATS, "video"):
            url = f"/api/v1/recordings/{sid}/download" + (f"/{export_format}" if export_format != "video" else "")
            response = client.get(url, params={"format": "video"} if export_format == "video" else None)
            downloads.status_codes[export_format] = response.status_code
            if response.status_code != 200:
                continue
            if export_format in ("stems", "raw"):
                with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
                    names = archive.namelist()
                    if export_format == "stems":
                        archive.extractall(directory / "stems")
                (downloads.stems_archive_names if export_format == "stems" else downloads.raw_archive_names).extend(names)
            elif export_format == "trajectories":
                downloads.trajectories = response.json()
            else:
                suffix = {"adm": "_adm.wav", "ambix": "_ambix_3oa.wav", "video": "_audio_iamf.mp4"}.get(export_format)
                if export_format == "iamf":
                    disposition = response.headers.get("content-disposition", "")
                    suffix = ".mp4" if disposition.rstrip('"').endswith(".mp4") else ".iamf"
                path = directory / f"{sid}{suffix}"
                path.write_bytes(response.content)
                downloads.paths[export_format] = path
    return downloads


def load_stems_from_directory(directory: Path, source_ids) -> dict[str, np.ndarray]:
    """Stem WAVs (any depth under ``directory``) by object source id (R12 file naming)."""
    from minimappr.recording_render.artifacts import stem_file_name

    stems = {}
    for source_id in source_ids:
        (path,) = sorted(Path(directory).rglob(stem_file_name(source_id)))
        stems[source_id] = soundfile.read(str(path), dtype="float64")[0]
    return stems


def load_residual_bed_from_directory(directory: Path) -> np.ndarray:
    (path,) = sorted(Path(directory).rglob("*_residual_bed_foa.wav"))
    return soundfile.read(str(path), dtype="float64", always_2d=True)[0].T


def rerender_from_raw(
    scene: QualificationScene,
    session: ReplayedSession,
    work_dir: Path,
    *,
    trajectories: list[SourceTrajectory],
    export_formats: tuple[str, ...] = ("adm", "ambix", "stems", "trajectories"),
) -> tuple[RecordingRenderResult, Path]:
    """Re-render the stored raw audio with injected trajectories; returns (result, exports dir)."""
    from minimappr.recording_render.pipeline import IamfPipeline

    pipeline = IamfPipeline(
        sidecar_url=None, db_storage=FakeRecordingStorage(node_rows={scene.node_id: scene.node_row()}),
        object_recording_config=session.settings.object_recording_config(),
        onset_clustering_config=session.settings.onset_srp_clustering_config(),
        trajectory_provider=InjectedSourceTrajectoryProvider(trajectories),
    )
    request = RecordingRenderRequest(
        session_id=session.session_id, listener_node_id=scene.node_id, node_ids=(scene.node_id,),
        start_time_ns=session.start_time_ns, end_time_ns=session.end_time_ns, raw_store_path=session.raw_store_path,
        work_dir=work_dir, export_formats=export_formats, render_backend="python",
        config=session.settings.object_recording_config(), is_rerender=True,
    )
    result = pipeline.render(request)
    return result, work_dir / "object_exports"
