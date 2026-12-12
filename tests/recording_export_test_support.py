"""Fake rendered object-recording session (artifacts + manifest + DB row) for export tests.

Builds every export on disk through the real writers (stems, trajectory files,
manifest), seeds the ``capture_sessions`` row on its own event loop before the
TestClient starts (see reference_testclient_storage_seeding), and serves the
recording router from a minimal app whose lifespan owns the Storage.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from fastapi import FastAPI

from minimappr.api.recording_routes import recording_router
from minimappr.config import Settings
from minimappr.core.capture_session import CaptureSessionRecord, CaptureState
from minimappr.core.object_recording_config import (
    EXPORT_FORMAT_ADM,
    EXPORT_FORMAT_AMBIX,
    EXPORT_FORMAT_IAMF,
    EXPORT_FORMAT_STEMS,
    EXPORT_FORMAT_TRAJECTORIES,
)
from minimappr.core.source_trajectory import SourceTrajectoryPoint
from minimappr.object_render.listener_frame_trajectory_resampling import resample_trajectory_to_block_times
from minimappr.object_render.types import (
    ActivityInterval,
    CovarianceTier,
    DroppedNull,
    DroppedNullReason,
    ExtractedStem,
    RenderedArtifact,
    RenderStatus,
    SourceDirectionSample,
    SourceTrajectory,
    StemExtractionSummary,
    TrajectoryOrigin,
)
from minimappr.recording_render.artifacts import (
    manifest_artifact_entry,
    manifest_object_entry,
    write_object_stem_wav,
)
from minimappr.recording_render.object_trajectory_files import write_object_trajectory_file
from minimappr.recording_render.rendered_object_scene import RenderedObjectScene, SceneObject
from minimappr.recording_render.session_manifest import (
    ManifestBedInfo,
    ManifestListenerPose,
    ManifestRawStoreReference,
    SessionManifest,
    config_snapshot_from_object_recording_config,
    session_manifest_path,
    write_session_manifest,
)
from minimappr.recording_store.raw_store_status import RAW_STORE_MANIFEST_KIND, RAW_STORE_MANIFEST_SCHEMA_VERSION
from minimappr.storage.db import Storage

SESSION_START_NS = 1_700_000_000_000_000_000
SESSION_END_NS = SESSION_START_NS + 2_000_000_000
SAMPLE_RATE_HZ = 48_000
NODE_ID = "node-a"


@dataclass
class FakeRenderedSession:
    session_id: str
    db_path: Path
    artifacts_dir: Path
    manifest_path: Path
    raw_store_path: Path
    record: CaptureSessionRecord
    manifest: SessionManifest
    stem_paths: dict[str, Path] = field(default_factory=dict)


def fake_trajectory(source_id: str, azimuth_deg: float) -> SourceTrajectory:
    samples = tuple(
        SourceDirectionSample(
            time_ns=SESSION_START_NS + index * 100_000_000,
            node_local_azimuth_deg=azimuth_deg,
            node_local_elevation_deg=5.0,
            node_local_distance_m=10.0,
            listener_azimuth_deg=azimuth_deg,
            listener_elevation_deg=5.0,
            listener_distance_m=10.0,
            distance_observed=False,
        )
        for index in range(5)
    )
    return SourceTrajectory(
        source_id=source_id,
        track_id=f"track-{source_id}",
        node_id=NODE_ID,
        origin=TrajectoryOrigin.OFFLINE_ONSET_LOCALIZER,
        samples=samples,
        activity_intervals=(ActivityInterval(SESSION_START_NS, SESSION_START_NS + 500_000_000),),
        label="robin",
        label_category="bird",
    )


def _stem(source_id: str, frequency_hz: float) -> ExtractedStem:
    time_s = np.arange(SAMPLE_RATE_HZ // 10) / SAMPLE_RATE_HZ
    return ExtractedStem(
        source_id=source_id,
        track_id=f"track-{source_id}",
        node_id=NODE_ID,
        samples=(0.25 * np.sin(2 * np.pi * frequency_hz * time_s)).astype(np.float32),
        sample_rate_hz=SAMPLE_RATE_HZ,
        start_time_ns=SESSION_START_NS,
        covariance_tier=CovarianceTier.TARGET_SILENT_FRAMES,
        nulled_source_ids=(),
        dropped_nulls=(),
    )


def _summary(source_id: str, *, dropped: bool) -> StemExtractionSummary:
    dropped_nulls = (
        (DroppedNull("src-1", DroppedNullReason.TOO_CLOSE_TO_TARGET, 4.0, 12),) if dropped else ()
    )
    return StemExtractionSummary(
        source_id=source_id,
        covariance_tier=CovarianceTier.SPATIALLY_WHITE if dropped else CovarianceTier.TARGET_SILENT_FRAMES,
        target_silent_frame_count=40,
        target_active_frame_count=60,
        diagonal_loading_trace_relative=1e-3,
        nulled_source_ids=() if dropped else ("src-2",),
        dropped_nulls=dropped_nulls,
    )


def write_raw_store(raw_store_path: Path, *, audio_bytes: int = 4096) -> None:
    (raw_store_path / "audio").mkdir(parents=True, exist_ok=True)
    (raw_store_path / "frame_timing").mkdir(parents=True, exist_ok=True)
    (raw_store_path / "audio" / f"{NODE_ID}.wav").write_bytes(b"\x01" * audio_bytes)
    (raw_store_path / "frame_timing" / f"{NODE_ID}.jsonl").write_text('{"frame": 0}\n')
    (raw_store_path / "manifest.json").write_text(
        json.dumps(
            {
                "kind": RAW_STORE_MANIFEST_KIND,
                "schema_version": RAW_STORE_MANIFEST_SCHEMA_VERSION,
                "session_id": raw_store_path.name,
                "nodes": [{"node_id": NODE_ID}],
            }
        )
    )


def build_fake_rendered_session(
    tmp_path: Path,
    *,
    session_id: str = "rec-1",
    iamf_suffix: str = ".iamf",
    failed_formats: dict[str, str] | None = None,
    raw_audio_bytes: int = 4096,
) -> FakeRenderedSession:
    """All formats completed except ``failed_formats`` (format -> error)."""
    failed_formats = failed_formats or {}
    artifacts_dir = tmp_path / "artifacts"
    raw_store_path = tmp_path / "raw" / session_id
    write_raw_store(raw_store_path, audio_bytes=raw_audio_bytes)
    artifacts_dir.mkdir(parents=True)
    (artifacts_dir / f"{session_id}_adm.wav").write_bytes(b"RIFF-adm")
    (artifacts_dir / f"{session_id}_ambix_3oa.wav").write_bytes(b"RIFF-ambix")
    (artifacts_dir / f"{session_id}_audio{iamf_suffix}").write_bytes(b"iamf")
    stems_dir = artifacts_dir / f"{session_id}_stems"
    trajectories_dir = artifacts_dir / f"{session_id}_trajectories"

    objects, stem_paths = [], {}
    for index, (source_id, azimuth) in enumerate((("src-1", 30.0), ("src-2", -60.0))):
        trajectory = fake_trajectory(source_id, azimuth)
        stem_path = write_object_stem_wav(_stem(source_id, 500.0 * (index + 1)), stems_dir)
        site_points = (
            SourceTrajectoryPoint(
                track_id=trajectory.track_id, time_ns=SESSION_START_NS, x_m=1.0, y_m=2.0, z_m=0.5,
                horizontal_major_std_m=0.3, vertical_std_m=0.4, covariance_m2=None,
                reporting_node_id=NODE_ID, contributing_node_ids=(NODE_ID,), solve_id="solve-1",
                solve_origin="live", capability_tier="single_node",
            ),
        )
        trajectory_path = write_object_trajectory_file(trajectory, trajectories_dir, site_points)
        stem_paths[source_id] = stem_path
        objects.append(
            manifest_object_entry(
                trajectory, manifest_dir=artifacts_dir, stem_summary=_summary(source_id, dropped=index == 1),
                stem_file=stem_path, trajectory_file=trajectory_path,
            )
        )

    format_paths = {
        EXPORT_FORMAT_ADM: artifacts_dir / f"{session_id}_adm.wav",
        EXPORT_FORMAT_AMBIX: artifacts_dir / f"{session_id}_ambix_3oa.wav",
        EXPORT_FORMAT_IAMF: artifacts_dir / f"{session_id}_audio{iamf_suffix}",
        EXPORT_FORMAT_STEMS: stems_dir,
        EXPORT_FORMAT_TRAJECTORIES: trajectories_dir,
    }
    rendered = [
        RenderedArtifact(name, RenderStatus.FAILED, None, failed_formats[name])
        if name in failed_formats
        else RenderedArtifact(name, RenderStatus.COMPLETED, path)
        for name, path in format_paths.items()
    ]
    settings = Settings()
    manifest = SessionManifest(
        session_id=session_id,
        created_ns=SESSION_END_NS,
        start_time_ns=SESSION_START_NS,
        end_time_ns=SESSION_END_NS,
        node_ids=(NODE_ID,),
        listener_pose=ManifestListenerPose(listener_id=NODE_ID, position_site_m=(0.0, 0.0, 1.5), yaw_deg=10.0),
        render_backend="python",
        is_rerender=False,
        config_snapshot=config_snapshot_from_object_recording_config(settings.object_recording_config()),
        objects=tuple(objects),
        bed=ManifestBedInfo(ambisonic_order=1, channel_count=4, mixdown_ambisonic_order=3, residual_bed_mic_domain=True),
        artifacts={entry.export_format: manifest_artifact_entry(entry, artifacts_dir) for entry in rendered},
        raw_store=ManifestRawStoreReference(path=str(raw_store_path), node_ids=(NODE_ID,)),
    )
    manifest_path = write_session_manifest(manifest, session_manifest_path(artifacts_dir, session_id))
    record = CaptureSessionRecord(
        session_id=session_id, state=CaptureState.COMPLETED, stream_key=NODE_ID, range_lease_id=None,
        start_time_ns=SESSION_START_NS, end_time_ns=SESSION_END_NS, first_frame_pts_ns=None,
        work_dir=tmp_path / "captures" / session_id, video_path=None, ambix_path=None, iamf_path=None,
        youtube_path=None, error=None, raw_store_path=raw_store_path, manifest_path=manifest_path,
        render_status=manifest.render_status_by_format(), render_errors=manifest.render_errors_by_format(),
        object_count=len(objects), render_backend="python",
    )
    return FakeRenderedSession(
        session_id=session_id, db_path=tmp_path / "recordings.sqlite", artifacts_dir=artifacts_dir,
        manifest_path=manifest_path, raw_store_path=raw_store_path, record=record, manifest=manifest,
        stem_paths=stem_paths,
    )


def seed_capture_sessions(db_path: Path, *records: CaptureSessionRecord) -> None:
    async def _seed() -> None:
        storage = Storage(db_path)
        await storage.initialize()
        try:
            for record in records:
                await storage.upsert_capture_session(record)
        finally:
            await storage.close()

    asyncio.run(_seed())


def read_capture_session_row(db_path: Path, session_id: str) -> dict | None:
    async def _read() -> dict | None:
        storage = Storage(db_path)
        await storage.initialize()
        try:
            return await storage.get_capture_session(session_id)
        finally:
            await storage.close()

    return asyncio.run(_read())


class _NoLiveSessions:
    def get(self, session_id: str) -> None:
        return None


def build_recording_test_app(db_path: Path, settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def _lifespan(app: FastAPI):
        app.state.storage = Storage(db_path)
        await app.state.storage.initialize()
        try:
            yield
        finally:
            await app.state.storage.close()

    app = FastAPI(lifespan=_lifespan)
    app.state.settings = settings or Settings()
    app.state.capture_manager = _NoLiveSessions()
    app.include_router(recording_router)
    return app


# ── Rendered object scenes (visual / trajectory export tests) ────────────────

SCENE_SAMPLE_RATE_HZ = 48_000
SCENE_SECONDS = 1.0
BLOCK_SAMPLES = 4_800  # 0.1 s


def build_test_scene_object(source_id: str, azimuth_deg: float, active_s: tuple[float, float]) -> SceneObject:
    active = ActivityInterval(
        SESSION_START_NS + int(active_s[0] * 1e9), SESSION_START_NS + int(active_s[1] * 1e9)
    )
    base = fake_trajectory(source_id, azimuth_deg)
    # Direction samples every 0.1 s over the whole scene (the fixture's cover only its first 0.5 s).
    samples = tuple(
        replace(base.samples[0], time_ns=SESSION_START_NS + index * 100_000_000)
        for index in range(int(SCENE_SECONDS * 10) + 1)
    )
    trajectory = replace(base, samples=samples, activity_intervals=(active,))
    block_count = int(SCENE_SECONDS * SCENE_SAMPLE_RATE_HZ) // BLOCK_SAMPLES
    block_times = SESSION_START_NS + np.arange(block_count, dtype=np.int64) * (BLOCK_SAMPLES * 10**9 // SCENE_SAMPLE_RATE_HZ)
    return SceneObject(
        stem=_stem(source_id, 500.0),
        trajectory=trajectory,
        block_directions=resample_trajectory_to_block_times(trajectory, block_times, activity_fade_ms=0.0),
        stem_summary=None,
    )


def build_test_scene(*objects: SceneObject, session_id: str = "rec-1") -> RenderedObjectScene:
    return RenderedObjectScene(
        session_id=session_id,
        listener_node_id=NODE_ID,
        sample_rate_hz=SCENE_SAMPLE_RATE_HZ,
        start_time_ns=SESSION_START_NS,
        bed_first_order=np.zeros((4, int(SCENE_SECONDS * SCENE_SAMPLE_RATE_HZ)), dtype=np.float32),
        objects=objects,
        direction_block_samples=BLOCK_SAMPLES,
    )
