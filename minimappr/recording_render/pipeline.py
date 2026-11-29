"""IAMF post-processing pipeline orchestrator.

Executes the "studio render" background job for a completed capture session:

  1. Extract  — read the active IAMF recording buffer for [start_ns/end_ns];
                trim by TOA; zero-pad gaps; capture rate is read from the
                recording source (dynamic, not hardcoded).
  2. Matrix   — frequency-domain A-to-B conversion → bed_full.wav
  3. Isolate  — query DB for tracks; MVDR beamform each → object_{id}.wav
  4. Subtract — B_clean = B_full − Σ Y_obj·O (block-based, time-varying
                steering per SAMPLES_PER_FRAME-block) → bed.wav
  5. Resample — upsample bed + objects to OUTPUT_RATE_HZ with polyphase filter
  6. Measure  — BS.1770-4 integrated loudness + True Peak at OUTPUT_RATE_HZ
  7. Metadata — map MinimapPR position_m → listener-relative spherical coords
  8. Encode   — FFmpeg IAMF Opus stream groups → audio.iamf
  9. Multiplex— ffmpeg mux video + audio.iamf → youtube_export.mp4
                with IAMF stream groups preserved.
 10. Cleanup  — remove intermediate files on success
 11. Register — move final files to artifacts dir, insert large_artifacts row
                via insert_large_artifact_for_session with sync diagnostics.

TODO (requires Rust sidecar endpoint changes): Replace inline JSON channel
arrays in the MVDR JSON RPC with file-path-based IPC everywhere. Full
multiminute arrays saturate Pi RAM at ~150 MB of JSON for a 5-minute 16 kHz
capture.
Note that we never want the raw real-time audio path for MinimapPR writing to disk.
Only this record method is allowed to write to disk raw audio.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Optional

import httpx
import numpy as np
from numpy.typing import NDArray

from minimappr.core.capture_session import CaptureSessionRecord
from minimappr.core.iamf_object_slot import select_iamf_object_slot
from minimappr.core.recording_visual import render_recording_visual_mp4
from minimappr.recording_render.ambisonic_bed import (
    _encode_ambisonic_bed,
    _subtract_object_slot,
)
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
from minimappr.recording_render.loudness import _measure_loudness
from minimappr.recording_render.object_beamforming import ObjectBeamformingMixin
from minimappr.recording_render.object_positions_sidecar import (
    _write_iamf_positions_sidecar,
)
from minimappr.recording_render.render_types import (
    OUTPUT_RATE_HZ,
    SAMPLES_PER_FRAME,
    TrackTrajectory,
)
from minimappr.recording_render.sample_conform import (
    _conform_channels_to_sample_count,
    _conform_mono_to_sample_count,
    _normalize_channels_for_encode,
    _resample,
)
from minimappr.recording_render.sidecar_render_client import SidecarRenderClientMixin
from minimappr.recording_render.trajectories import query_track_trajectories
from minimappr.recording_render.trajectory_geometry import (
    _scale_trajectory_sample_offsets,
    _scale_trajectory_waypoints,
)
from minimappr.recording_render.video_duration_probe import (
    _probe_video_target_sample_count,
)
from minimappr.recording_render.wav_io import _write_wav, _write_wav_mono

logger = logging.getLogger(__name__)

ARTIFACTS_DIR = Path("data/artifacts")


class IamfPipeline(ObjectBeamformingMixin, SidecarRenderClientMixin):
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
        mvdr_diagonal_loading: float = 1e-3,
        iamf_object_band_split_enabled: bool = True,
    ) -> None:
        self._sidecar_url = sidecar_url
        self._db = db_storage
        self._multi_sensor_buffer = multi_sensor_buffer
        self._artifact_dir = artifact_dir or ARTIFACTS_DIR
        self._http = httpx.AsyncClient(timeout=60.0) if sidecar_url else None
        self._iamf_ambi_profile = iamf_ambi_profile
        # Object rendering intentionally uses the configured loading WITHOUT
        # the classifier ×10 recall widening — objects want selectivity.
        self._mvdr_diagonal_loading = mvdr_diagonal_loading
        self._iamf_object_band_split_enabled = iamf_object_band_split_enabled

    async def run(self, record: CaptureSessionRecord) -> None:
        """Execute all pipeline steps for the given session record."""
        work_dir = record.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)

        assert record.start_time_ns is not None
        assert record.end_time_ns is not None

        # Audio-only captures have no video first-frame timestamp. In that
        # case the capture buffer start is the correct render origin.
        start_ns = record.first_frame_pts_ns or record.start_time_ns
        end_ns = record.end_time_ns

        loop = asyncio.get_event_loop()

        # ── 1. Extract ────────────────────────────────────────────────────────
        logger.info("[%s] step 1: extracting audio", record.session_id[:8])
        raw_channels, capture_rate_hz, sync_diag = await self._extract_audio(
            record, start_ns, end_ns
        )
        # Log coverage warnings from the buffer extraction step.
        for warning in sync_diag.get("coverage_warnings", []):
            logger.warning("[%s] audio extraction: %s", record.session_id[:8], warning)
        source_inventory = _build_recording_source_inventory(
            record.stream_key,
            channel_count=int(raw_channels.shape[0]),
            sample_rate_hz=capture_rate_hz,
            n_samples=int(raw_channels.shape[1]),
            start_ns=start_ns,
            end_ns=end_ns,
        )
        sync_diag["recording_sources"] = [
            {
                "stream_key": source.stream_key,
                "channel_count": source.channel_count,
                "sample_rate_hz": source.sample_rate_hz,
                "role": source.role,
                "coverage_ratio": source.coverage_ratio,
            }
            for source in source_inventory
        ]

        # ── 2. A-to-B matrix ─────────────────────────────────────────────────
        logger.info(
            "[%s] step 2: A-to-B ambisonics profile=%s",
            record.session_id[:8],
            self._iamf_ambi_profile,
        )
        bed_full = await self._encode_ambisonic_bed(
            raw_channels,
            capture_rate_hz,
            work_dir,
        )

        # When IAMF encoding is disabled, produce ambisonics-only output.
        if not record.include_iamf:
            await self._run_ambisonics_only(record, bed_full, capture_rate_hz, sync_diag)
            return

        bed_full_path = work_dir / "bed_full.wav"
        _write_wav(bed_full_path, bed_full, capture_rate_hz)

        # ── 3. Object isolation (MVDR) ────────────────────────────────────────
        logger.info("[%s] step 3: MVDR object isolation", record.session_id[:8])
        n_capture_samples = raw_channels.shape[1]
        trajectories = await self._query_trajectories(
            start_ns, end_ns, n_capture_samples, capture_rate_hz
        )
        object_tracks: dict[str, NDArray[np.float32]] = {}
        registered_mic_positions = await self._registered_mic_positions(
            record.stream_key, int(raw_channels.shape[0])
        )
        for traj in trajectories:
            mono = await self._mvdr_beamform(
                raw_channels,
                traj,
                capture_rate_hz,
                mic_positions_m=registered_mic_positions,
                work_dir=work_dir,
            )
            obj_path = work_dir / f"object_{traj.track_id}.wav"
            _write_wav_mono(obj_path, mono, capture_rate_hz)
            object_tracks[traj.track_id] = mono

        # ── 4. Select one YouTube-compatible IAMF object slot ─────────────────
        logger.info("[%s] step 4: selecting IAMF object slot", record.session_id[:8])
        capture_samples_per_unit = max(
            1, int(round(capture_rate_hz * SAMPLES_PER_FRAME / OUTPUT_RATE_HZ))
        )
        capture_slot = select_iamf_object_slot(
            trajectories,
            object_tracks,
            n_capture_samples,
            capture_samples_per_unit,
            sample_rate_hz=capture_rate_hz,
        )

        selected_owner_ids = (
            {tid for tid in capture_slot.unit_track_ids if tid is not None}
            if capture_slot is not None
            else set()
        )
        selected_trajectories = (
            [traj for traj in trajectories if traj.track_id in selected_owner_ids]
            if capture_slot is not None
            else []
        )

        # ── 5. Spatial subtraction of only the active IAMF object slot ─────────
        logger.info("[%s] step 4: spatial subtraction", record.session_id[:8])
        bed_clean_capture = await loop.run_in_executor(
            None,
            _subtract_object_slot,
            bed_full,
            capture_slot,
            capture_samples_per_unit,
            n_capture_samples,
            capture_rate_hz,
        )
        bed_full_path.unlink(missing_ok=True)

        # ── 6. Resample bed + selected object candidates to OUTPUT_RATE_HZ ────
        logger.info("[%s] step 5: resampling to %d Hz", record.session_id[:8], OUTPUT_RATE_HZ)
        if capture_rate_hz != OUTPUT_RATE_HZ:
            bed_clean = await loop.run_in_executor(
                None, _resample, bed_clean_capture, capture_rate_hz, OUTPUT_RATE_HZ
            )
            resampled_objects: dict[str, NDArray[np.float32]] = {}
            for tid in selected_owner_ids:
                mono = object_tracks[tid]
                resampled_objects[tid] = await loop.run_in_executor(
                    None, _resample, mono[np.newaxis, :], capture_rate_hz, OUTPUT_RATE_HZ
                )
                resampled_objects[tid] = resampled_objects[tid][0]
        else:
            bed_clean = bed_clean_capture
            resampled_objects = {tid: object_tracks[tid] for tid in selected_owner_ids}

        # ── 7. Match exact video duration before metadata and encode ──────────
        logger.info("[%s] step 6: conforming audio duration", record.session_id[:8])
        output_trajectories = _scale_trajectory_waypoints(
            selected_trajectories, capture_rate_hz, OUTPUT_RATE_HZ
        )
        original_output_samples = int(bed_clean.shape[1])
        if record.video_path and record.video_path.exists():
            target_samples = await _probe_video_target_sample_count(
                record.video_path, OUTPUT_RATE_HZ
            )
            if target_samples is not None and target_samples > 0:
                bed_clean = await loop.run_in_executor(
                    None, _conform_channels_to_sample_count, bed_clean, target_samples
                )
                resampled_objects = {
                    tid: await loop.run_in_executor(
                        None,
                        _conform_mono_to_sample_count,
                        mono,
                        target_samples,
                    )
                    for tid, mono in resampled_objects.items()
                }
                output_trajectories = _scale_trajectory_sample_offsets(
                    output_trajectories,
                    original_output_samples,
                    target_samples,
                )

        bed_clean = _normalize_channels_for_encode(bed_clean)

        bed_path = work_dir / "bed.wav"
        _write_wav(bed_path, bed_clean, OUTPUT_RATE_HZ)

        # ── 8. IAMF metadata (waypoints in final OUTPUT_RATE_HZ domain) ───────
        logger.info("[%s] step 7: building IAMF metadata", record.session_id[:8])
        n_output_samples = bed_clean.shape[1]
        output_slot = select_iamf_object_slot(
            output_trajectories,
            resampled_objects,
            n_output_samples,
            SAMPLES_PER_FRAME,
            sample_rate_hz=OUTPUT_RATE_HZ,
        )
        positions_per_unit = output_slot.positions_per_unit if output_slot is not None else []
        object_path: Path | None = None
        if output_slot is not None:
            object_path = work_dir / "object_slot.wav"
            _write_wav_mono(object_path, output_slot.samples, OUTPUT_RATE_HZ)
            record.object_path = object_path
        positions_path = work_dir / "iamf_positions.json"
        _write_iamf_positions_sidecar(
            positions_path,
            positions_per_unit,
            output_slot,
            SAMPLES_PER_FRAME,
            OUTPUT_RATE_HZ,
        )
        visual_path = work_dir / "recording_visual.mp4"
        visual_ready = await render_recording_visual_mp4(
            visual_path,
            output_slot,
            output_trajectories,
            n_samples=n_output_samples,
            sample_rate_hz=OUTPUT_RATE_HZ,
            samples_per_unit=SAMPLES_PER_FRAME,
        )
        if visual_ready:
            record.visual_path = visual_path

        # ── 9. BS.1770-4 loudness measurement at OUTPUT_RATE_HZ ──────────────
        logger.info("[%s] step 6: loudness measurement", record.session_id[:8])
        bed_loudness = await loop.run_in_executor(
            None, _measure_loudness, bed_clean[0], OUTPUT_RATE_HZ
        )
        object_loudness = []
        if output_slot is not None:
            lm = await loop.run_in_executor(
                None, _measure_loudness, output_slot.samples, OUTPUT_RATE_HZ
            )
            object_loudness.append(lm)

        # ── 10. Encode IAMF ───────────────────────────────────────────────────
        logger.info("[%s] step 8: IAMF encode", record.session_id[:8])
        iamf_path = work_dir / "audio.iamf"
        await encode_session_iamf(
            bed_loudness,
            object_loudness,
            bed_path=bed_path,
            object_path=object_path,
            positions_path=positions_path,
            output_iamf_path=iamf_path,
        )
        record.iamf_path = iamf_path

        # AmbiX WAV: 4-channel W/X/Y/Z at OUTPUT_RATE_HZ for review exports.
        ambix_path = work_dir / "ambix.wav"
        _write_wav(ambix_path, bed_clean, OUTPUT_RATE_HZ)

        # ── 10. Multiplex video + IAMF when video exists ──────────────────────
        if record.video_path and record.video_path.exists():
            logger.info("[%s] step 9: ffmpeg mux", record.session_id[:8])
            youtube_path = work_dir / "youtube_export.mp4"
            video_audio_offset_s = (
                sync_diag.get("actual_audio_start_ns", start_ns) - start_ns
            ) / 1e9
            await _ffmpeg_mux(
                record.video_path,
                iamf_path,
                ambix_path,
                youtube_path,
                video_audio_offset_s=video_audio_offset_s,
            )
            record.youtube_path = youtube_path
        else:
            logger.warning("[%s] step 9: no video file; skipping mux", record.session_id[:8])

        # ── 11. Cleanup intermediates ─────────────────────────────────────────
        logger.info("[%s] step 10: cleanup intermediates", record.session_id[:8])
        for f in [bed_path] + [
            work_dir / f"object_{tid}.wav" for tid in object_tracks
        ]:
            if f is not None:
                f.unlink(missing_ok=True)

        # ── 12. Register artifacts ────────────────────────────────────────────
        logger.info("[%s] step 11: registering artifacts", record.session_id[:8])
        promote_full_render_artifacts(
            record,
            self._artifact_dir,
            iamf_path=iamf_path,
            ambix_path=ambix_path,
            object_path=object_path,
            positions_path=positions_path,
        )

        await self._register_artifact(record, sync_diag)
        logger.info("[%s] pipeline complete", record.session_id[:8])

    # ── private helpers ────────────────────────────────────────────────────────

    # ── private helpers ────────────────────────────────────────────────────────

    async def _run_ambisonics_only(
        self,
        record: CaptureSessionRecord,
        bed_full: NDArray[np.float32],
        capture_rate_hz: int,
        sync_diag: dict,
    ) -> None:
        """IAMF disabled: write the AmbiX bed (+ optional AAC review MP4) only."""
        work_dir = record.work_dir
        loop = asyncio.get_event_loop()
        logger.info("[%s] IAMF disabled; writing ambisonics-only output", record.session_id[:8])
        if capture_rate_hz != OUTPUT_RATE_HZ:
            bed_full = await loop.run_in_executor(
                None, _resample, bed_full, capture_rate_hz, OUTPUT_RATE_HZ
            )
        bed_full = _normalize_channels_for_encode(bed_full)
        ambix_path = work_dir / "ambix.wav"
        _write_wav(ambix_path, bed_full, OUTPUT_RATE_HZ)

        # Mux with video if available.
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
        return await extract_capture_audio(
            record, self._multi_sensor_buffer, start_ns, end_ns
        )

    async def _query_trajectories(
        self,
        start_ns: int,
        end_ns: int,
        total_samples: int,
        capture_rate_hz: int,
    ) -> list[TrackTrajectory]:
        """Query the DB for tracks eligible for object rendering."""
        return await query_track_trajectories(
            self._db, start_ns, end_ns, total_samples, capture_rate_hz
        )

    async def _encode_ambisonic_bed(
        self,
        raw_channels: NDArray[np.float32],
        capture_rate_hz: int,
        work_dir: Path,
    ) -> NDArray[np.float32]:
        if self._http is not None:
            try:
                return await self._encode_ambisonic_bed_rust(
                    raw_channels,
                    capture_rate_hz,
                    work_dir,
                )
            except (httpx.HTTPError, KeyError, ValueError, OSError) as exc:
                logger.warning(
                    "ambisonics rust render failed; falling back to Python encoder: %s",
                    str(exc) or exc.__class__.__name__,
                )

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            _encode_ambisonic_bed,
            raw_channels,
            capture_rate_hz,
            self._iamf_ambi_profile,
        )

    async def _register_artifact(
        self, record: CaptureSessionRecord, sync_diag: dict
    ) -> None:
        await register_session_artifact(self._db, record, sync_diag)
