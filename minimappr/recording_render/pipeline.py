"""Offline recording render orchestrator (``IamfPipeline``).

Executes the "studio render" background job for a completed capture session:

  1. Extract   - read the capture buffer for [start_ns, end_ns] at the capture
                 rate (dynamic, read from the recording source).
  2. Geometry  - registered capsule offsets + site pose of the recording node.
  3. Sources   - node-local trajectories from the injectable
                 ``SourceTrajectoryProvider`` (live tracks by default; R13 plugs
                 the offline localizer in, tests inject ground truth).
  4. Objects   - LCMV multi-source extraction: one stem per source (all kept),
                 microphone-domain residual, residual A-to-B bed
                 (``single_node_object_render``). Stems -> ``work_dir/stems/``.
  5. Scene     - interim first-order scene = residual bed + stems panned along
                 their listener-frame trajectories (R9/R13 replace this with the
                 third-order mixdown and ADM).
  6. Resample  - scene to OUTPUT_RATE_HZ; conform to the video duration.
  7. Measure   - BS.1770-4 loudness / true peak.
  8. Encode    - FFmpeg IAMF (4-stream ambisonic scene) + AmbiX WAV; mux video.
  9. Register  - promote finals into the artifacts dir; ``large_artifacts`` row.

The render summary (per-stem covariance tier, dropped nulls, direction
provenance, trajectory sources) is written to ``work_dir/object_render.json``
and returned from ``run`` for R12's session manifest.

Raw real-time audio never lands on disk on the live path; only this recording
render writes capture audio.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
from numpy.typing import NDArray

from minimappr.core.capture_session import CaptureSessionRecord
from minimappr.core.object_recording_config import (
    OBJECT_RENDER_BACKEND_PYTHON,
    ObjectExtractionConfig,
    ObjectRecordingConfig,
)
from minimappr.object_render.extractor_tuning import default_object_extraction_config
from minimappr.object_render.rust_sidecar_extractor_client import multi_source_extractor_for_backend
from minimappr.recording_render.ambisonic_bed import _encode_ambisonic_bed
from minimappr.recording_render.ambix_review_mux import _ambix_aac_mux
from minimappr.recording_render.artifacts import (
    promote_ambisonics_only_artifacts,
    promote_full_render_artifacts,
    register_session_artifact,
)
from minimappr.recording_render.audio_extraction import (
    _build_recording_source_inventory,
    extract_capture_audio,
)
from minimappr.recording_render.ffmpeg_iamf import _ffmpeg_mux, encode_session_iamf
from minimappr.recording_render.first_order_object_encoding import encode_objects_into_first_order_scene
from minimappr.recording_render.loudness import _measure_loudness
from minimappr.recording_render.node_render_geometry import resolve_node_render_geometry
from minimappr.recording_render.object_positions_sidecar import write_object_positions_sidecar
from minimappr.recording_render.render_types import OUTPUT_RATE_HZ
from minimappr.recording_render.sample_conform import (
    _conform_channels_to_sample_count,
    _normalize_channels_for_encode,
    _resample,
)
from minimappr.recording_render.sidecar_render_client import SidecarRenderClientMixin
from minimappr.recording_render.single_node_object_render import (
    DEFAULT_SINGLE_NODE_OBJECT_RENDER_SETTINGS,
    SingleNodeObjectRender,
    SingleNodeObjectRenderSettings,
    render_single_node_objects,
)
from minimappr.recording_render.trajectories import (
    LiveTrackSourceTrajectoryProvider,
    SourceTrajectoryProvider,
    TrajectoryProviderResult,
    TrajectoryRequest,
)
from minimappr.recording_render.video_duration_probe import _probe_video_target_sample_count
from minimappr.recording_render.wav_io import _write_wav, _write_wav_mono

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("data/artifacts")
STEMS_DIRECTORY_NAME = "stems"
OBJECT_RENDER_SUMMARY_FILE_NAME = "object_render.json"
SAFE_FILE_NAME_MAX_LENGTH = 80


@dataclass(frozen=True, slots=True, eq=False)
class SingleNodeRecordingRenderSummary:
    """What one session render produced (input to R12's manifest)."""

    session_id: str
    object_render: SingleNodeObjectRender
    trajectory_result: TrajectoryProviderResult
    stem_paths: dict[str, Path]
    summary_path: Path

    def payload(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "trajectory_provider": self.trajectory_result.provider_kind,
            "trajectory_sources": self.trajectory_result.track_sources,
            "trajectory_notes": list(self.trajectory_result.notes),
            "stem_paths": {source_id: str(path) for source_id, path in self.stem_paths.items()},
            **self.object_render.manifest_payload(),
        }


class IamfPipeline(SidecarRenderClientMixin):
    """Runs the full studio render for one capture session."""

    def __init__(
        self,
        sidecar_url: Optional[str],
        db_storage: "Any",  # minimappr.storage.db.Storage
        *,
        multi_sensor_buffer: Optional[Any] = None,  # minimappr.core.audio_buffer.MultiSensorBuffer
        executor: Optional[asyncio.AbstractEventLoop] = None,
        artifact_dir: Optional[Path] = None,
        iamf_ambi_profile: str = "parametric_v2",
        object_recording_config: ObjectRecordingConfig | None = None,
        trajectory_provider: SourceTrajectoryProvider | None = None,
        object_render_settings: SingleNodeObjectRenderSettings = DEFAULT_SINGLE_NODE_OBJECT_RENDER_SETTINGS,
    ) -> None:
        del executor  # accepted for construction compatibility; renders use the default executor
        self._sidecar_url = sidecar_url
        self._db = db_storage
        self._multi_sensor_buffer = multi_sensor_buffer
        self._artifact_dir = artifact_dir or ARTIFACTS_DIR
        self._http = httpx.AsyncClient(timeout=60.0) if sidecar_url else None
        # Profile of the ambisonics-only path (include_iamf=False). The object
        # path always A-to-B's the residual linearly so bed + objects stay additive.
        self._iamf_ambi_profile = iamf_ambi_profile
        self._object_recording_config = object_recording_config
        self._extraction_config: ObjectExtractionConfig = (
            object_recording_config.extraction if object_recording_config is not None else default_object_extraction_config()
        )
        # object_render_backend: rust_sidecar raises at render time if the sidecar is absent (no Python fallback).
        self._object_extractor = multi_source_extractor_for_backend(
            object_recording_config.render_backend if object_recording_config is not None else OBJECT_RENDER_BACKEND_PYTHON,
            self._extraction_config,
            sidecar_url=sidecar_url,
        )
        self._trajectory_provider = trajectory_provider or LiveTrackSourceTrajectoryProvider(db_storage)
        self._object_render_settings = object_render_settings

    async def run(self, record: CaptureSessionRecord) -> SingleNodeRecordingRenderSummary | None:
        """Execute all pipeline steps; returns the object render summary (None when IAMF is off)."""
        work_dir = record.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        if record.start_time_ns is None or record.end_time_ns is None:
            raise ValueError(f"session {record.session_id} has no start/end time")

        # Audio-only captures have no video first-frame timestamp; the capture
        # buffer start is then the render origin.
        start_ns = record.first_frame_pts_ns or record.start_time_ns
        end_ns = record.end_time_ns
        loop = asyncio.get_running_loop()
        tag = record.session_id[:8]

        logger.info("[%s] step 1: extracting audio", tag)
        raw_channels, capture_rate_hz, sync_diag = await self._extract_audio(record, start_ns, end_ns)
        for warning in sync_diag.get("coverage_warnings", []):
            logger.warning("[%s] audio extraction: %s", tag, warning)
        sync_diag["recording_sources"] = _recording_sources_diagnostics(
            record, raw_channels, capture_rate_hz, start_ns, end_ns
        )

        if not record.include_iamf:
            bed_full = await self._encode_ambisonic_bed(raw_channels, capture_rate_hz, work_dir)
            await self._run_ambisonics_only(record, bed_full, capture_rate_hz, sync_diag)
            return None

        logger.info("[%s] steps 2-3: node geometry + source trajectories", tag)
        geometry = await resolve_node_render_geometry(self._db, record.stream_key, int(raw_channels.shape[0]))
        trajectory_result = await self._trajectory_provider.source_trajectories(
            TrajectoryRequest(
                node_id=geometry.node_id,
                node_pose=geometry.node_pose,
                start_time_ns=start_ns,
                end_time_ns=end_ns,
                object_recording_config=self._object_recording_config,
            )
        )
        for note in trajectory_result.notes:
            logger.warning("[%s] trajectories: %s", tag, note)

        logger.info("[%s] step 4: extracting %d objects", tag, len(trajectory_result.trajectories))
        object_render = await loop.run_in_executor(
            None,
            partial(
                render_single_node_objects,
                node_id=geometry.node_id,
                microphone_signals=raw_channels,
                sample_rate_hz=capture_rate_hz,
                start_time_ns=start_ns,
                microphone_positions_node_local_m=geometry.microphone_positions_node_local_m,
                microphone_geometry_source=geometry.microphone_geometry_source,
                trajectories=trajectory_result.trajectories,
                extraction_config=self._extraction_config,
                settings=self._object_render_settings,
                extractor=self._object_extractor,
            ),
        )
        stem_paths = _write_stems(work_dir / STEMS_DIRECTORY_NAME, object_render)

        logger.info("[%s] step 5: first-order scene (residual bed + objects)", tag)
        scene_capture = await loop.run_in_executor(
            None,
            partial(
                encode_objects_into_first_order_scene,
                object_render.residual_bed_ambix,
                object_render.objects,
                sample_rate_hz=capture_rate_hz,
                start_time_ns=start_ns,
            ),
        )

        logger.info("[%s] step 6: resampling to %d Hz", tag, OUTPUT_RATE_HZ)
        scene = scene_capture
        if capture_rate_hz != OUTPUT_RATE_HZ:
            scene = await loop.run_in_executor(None, _resample, scene_capture, capture_rate_hz, OUTPUT_RATE_HZ)
        if record.video_path and record.video_path.exists():
            target_samples = await _probe_video_target_sample_count(record.video_path, OUTPUT_RATE_HZ)
            if target_samples is not None and target_samples > 0:
                scene = await loop.run_in_executor(None, _conform_channels_to_sample_count, scene, target_samples)
        scene = _normalize_channels_for_encode(scene)
        bed_path = work_dir / "bed.wav"
        _write_wav(bed_path, scene, OUTPUT_RATE_HZ)
        positions_path = work_dir / "iamf_positions.json"
        write_object_positions_sidecar(positions_path, object_render)

        logger.info("[%s] step 7: loudness measurement", tag)
        bed_loudness = await loop.run_in_executor(None, _measure_loudness, scene[0], OUTPUT_RATE_HZ)

        logger.info("[%s] step 8: IAMF encode", tag)
        iamf_path = work_dir / "audio.iamf"
        await encode_session_iamf(
            bed_loudness,
            [],
            bed_path=bed_path,
            object_path=None,
            positions_path=positions_path,
            output_iamf_path=iamf_path,
        )
        record.iamf_path = iamf_path
        ambix_path = work_dir / "ambix.wav"
        _write_wav(ambix_path, scene, OUTPUT_RATE_HZ)
        if record.video_path and record.video_path.exists():
            youtube_path = work_dir / "youtube_export.mp4"
            video_audio_offset_s = (sync_diag.get("actual_audio_start_ns", start_ns) - start_ns) / 1e9
            await _ffmpeg_mux(
                record.video_path, iamf_path, ambix_path, youtube_path, video_audio_offset_s=video_audio_offset_s
            )
            record.youtube_path = youtube_path
        else:
            logger.info("[%s] no video file; skipping mux", tag)
        bed_path.unlink(missing_ok=True)

        logger.info("[%s] step 9: registering artifacts", tag)
        summary = SingleNodeRecordingRenderSummary(
            session_id=record.session_id,
            object_render=object_render,
            trajectory_result=trajectory_result,
            stem_paths=stem_paths,
            summary_path=work_dir / OBJECT_RENDER_SUMMARY_FILE_NAME,
        )
        summary.summary_path.write_text(json.dumps(summary.payload(), indent=1), encoding="utf-8")
        promote_full_render_artifacts(
            record,
            self._artifact_dir,
            iamf_path=iamf_path,
            ambix_path=ambix_path,
            object_path=None,
            positions_path=positions_path,
        )
        await self._register_artifact(record, sync_diag)
        logger.info("[%s] pipeline complete (%d objects)", tag, len(object_render.objects))
        return summary

    async def _run_ambisonics_only(
        self,
        record: CaptureSessionRecord,
        bed_full: NDArray[np.float32],
        capture_rate_hz: int,
        sync_diag: dict,
    ) -> None:
        """IAMF disabled: write the AmbiX bed (+ optional AAC review MP4) only."""
        work_dir = record.work_dir
        loop = asyncio.get_running_loop()
        logger.info("[%s] IAMF disabled; writing ambisonics-only output", record.session_id[:8])
        if capture_rate_hz != OUTPUT_RATE_HZ:
            bed_full = await loop.run_in_executor(None, _resample, bed_full, capture_rate_hz, OUTPUT_RATE_HZ)
        bed_full = _normalize_channels_for_encode(bed_full)
        ambix_path = work_dir / "ambix.wav"
        _write_wav(ambix_path, bed_full, OUTPUT_RATE_HZ)
        if record.video_path and record.video_path.exists():
            logger.info("[%s] mux: ambisonics + video", record.session_id[:8])
            youtube_path = work_dir / "youtube_export.mp4"
            await _ambix_aac_mux(record.video_path, ambix_path, youtube_path, offset_s=0.0)
            record.youtube_path = youtube_path
        promote_ambisonics_only_artifacts(record, self._artifact_dir, ambix_path)
        await self._register_artifact(record, sync_diag)
        logger.info("[%s] ambisonics-only pipeline complete", record.session_id[:8])

    async def _extract_audio(
        self, record: CaptureSessionRecord, start_ns: int, end_ns: int
    ) -> tuple[NDArray[np.float32], int, dict]:
        """Return (channels, capture_rate_hz, sync_diagnostics) for [start_ns, end_ns]."""
        return await extract_capture_audio(record, self._multi_sensor_buffer, start_ns, end_ns)

    async def _encode_ambisonic_bed(
        self,
        raw_channels: NDArray[np.float32],
        capture_rate_hz: int,
        work_dir: Path,
    ) -> NDArray[np.float32]:
        """Ambisonics-only bed: Rust sidecar profile render when configured, else Python."""
        if self._http is not None:
            try:
                return await self._encode_ambisonic_bed_rust(raw_channels, capture_rate_hz, work_dir)
            except (httpx.HTTPError, KeyError, ValueError, OSError) as exc:
                logger.warning(
                    "ambisonics rust render failed; using the Python encoder: %s",
                    str(exc) or exc.__class__.__name__,
                )
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            None, _encode_ambisonic_bed, raw_channels, capture_rate_hz, self._iamf_ambi_profile
        )

    async def _register_artifact(self, record: CaptureSessionRecord, sync_diag: dict) -> None:
        await register_session_artifact(self._db, record, sync_diag)


def _recording_sources_diagnostics(
    record: CaptureSessionRecord,
    raw_channels: NDArray[np.float32],
    capture_rate_hz: int,
    start_ns: int,
    end_ns: int,
) -> list[dict[str, Any]]:
    inventory = _build_recording_source_inventory(
        record.stream_key,
        channel_count=int(raw_channels.shape[0]),
        sample_rate_hz=capture_rate_hz,
        n_samples=int(raw_channels.shape[1]),
        start_ns=start_ns,
        end_ns=end_ns,
    )
    return [
        {
            "stream_key": source.stream_key,
            "channel_count": source.channel_count,
            "sample_rate_hz": source.sample_rate_hz,
            "role": source.role,
            "coverage_ratio": source.coverage_ratio,
        }
        for source in inventory
    ]


def _safe_file_stem(source_id: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in source_id)
    return cleaned[:SAFE_FILE_NAME_MAX_LENGTH] or "source"


def _write_stems(stems_dir: Path, object_render: SingleNodeObjectRender) -> dict[str, Path]:
    """Every stem at the capture rate (kept on the server; R12 serves them)."""
    paths: dict[str, Path] = {}
    for rendered in object_render.objects:
        path = stems_dir / f"{_safe_file_stem(rendered.source_id)}.wav"
        if path in paths.values():
            raise ValueError(f"stem file name collision for source {rendered.source_id!r}: {path.name}")
        _write_wav_mono(path, rendered.stem.samples, object_render.sample_rate_hz)
        paths[rendered.source_id] = path
    return paths
