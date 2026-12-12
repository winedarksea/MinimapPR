"""End-to-end test for the IAMF pipeline with Python ingest path.

Exercises the full IamfPipeline.run() with a MultiSensorBuffer containing
synthetic 4-channel audio, verifying:
  1. Audio extraction from the Python buffer
  2. A-to-B ambisonics conversion
  3. IAMF bitstream encoding (ipcm)
  4. AmbiX WAV output validity
  5. Coverage diagnostics
  6. Ambisonics-only path (include_iamf=False)
"""

from __future__ import annotations

import math
import json
import shutil
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.capture_audio_buffer import ChunkedCaptureSessionBuffer
from minimappr.core.capture_write_through import CaptureRenderAudioSource
from minimappr.core.capture_session import CaptureSessionRecord, CaptureState
from minimappr.recording_render.pipeline import IamfPipeline
from minimappr.object_render.listener_frame_trajectories import NodePose
from minimappr.recording_render.recording_trajectory_sources import RecordingTrajectorySourcePolicy
from minimappr.recording_render.render_types import OUTPUT_RATE_HZ
from minimappr.recording_render.trajectories import (
    ACTIVITY_SOURCE_PADDED_SAMPLE_SPAN,
    ACTIVITY_SOURCE_REPORT_WINDOWS,
    TRACK_SOURCE_DETECTION_WAYPOINTS,
    LiveTrackSourceTrajectoryProvider,
    TrajectoryRequest,
)
from minimappr.spatial_audio.geometry import SIRITH_MIC_POSITIONS_M

SAMPLE_RATE = 16_000
DURATION_S = 2.0
N_CHANNELS = 4
CAPTURE_BUFFER_BOUND_SECONDS = 30.0


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sine(freq_hz: float, duration_s: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(sr * duration_s)) / sr
    return (np.sin(2 * math.pi * freq_hz * t) * 0.3).astype(np.float32)


def _synthetic_4ch(duration_s: float = DURATION_S, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Return a (4, N) float32 array with coherent 440 Hz source."""
    n = int(sr * duration_s)
    t = np.arange(n) / sr
    channels = np.zeros((4, n), dtype=np.float32)
    for i in range(4):
        delay = 0.00005 * i
        phase = 2 * math.pi * 440.0 * (t - delay)
        channels[i] = (np.sin(phase) * 0.25).astype(np.float32)
    return channels


async def _populate_buffer(
    buffer: MultiSensorBuffer,
    sensor_ids: list[str],
    start_ns: int,
    duration_s: float = DURATION_S,
    sr: int = SAMPLE_RATE,
) -> ChunkedCaptureSessionBuffer:
    """Fill the buffer with synthetic 4-channel audio in 80 ms frames.

    A recording session mirrors its frames into a dedicated capture buffer (started here,
    before the frames arrive, as ``CaptureSessionManager.start`` does); it is returned for the record.
    """
    capture_buffer = await buffer.start_capture(
        f"capture_{start_ns}", sensor_ids, max_duration_seconds=CAPTURE_BUFFER_BOUND_SECONDS
    )
    frame_duration_s = 0.080
    frame_samples = int(sr * frame_duration_s)
    n_frames = int(duration_s / frame_duration_s)
    current_ns = start_ns

    for frame_idx in range(n_frames):
        t_offset = frame_idx * frame_duration_s
        n = frame_samples if frame_idx < n_frames - 1 else int(sr * duration_s) - frame_idx * frame_samples
        t = np.arange(n) / sr + t_offset

        for ch_idx, sensor_id in enumerate(sensor_ids):
            delay = 0.00005 * ch_idx
            phase = 2 * math.pi * 440.0 * (t - delay)
            samples = (np.sin(phase) * 0.25).astype(np.float32)

            await buffer.append(
                sensor_id=sensor_id,
                sample_rate_hz=sr,
                start_time_ns=current_ns,
                samples=samples,
            )

        current_ns += int(frame_duration_s * 1_000_000_000)
    return capture_buffer


def _make_session_record(
    capture_audio_buffer: ChunkedCaptureSessionBuffer,
    session_id: str,
    work_dir: Path,
    start_ns: int,
    end_ns: int,
    sensor_ids: list[str],
    *,
    include_iamf: bool = True,
    include_video: bool = False,
    first_frame_pts_ns: int | None = None,
) -> CaptureSessionRecord:
    return CaptureSessionRecord(
        session_id=session_id,
        state=CaptureState.PROCESSING,
        stream_key="test_node",
        range_lease_id=None,
        start_time_ns=start_ns,
        end_time_ns=end_ns,
        first_frame_pts_ns=first_frame_pts_ns,
        work_dir=work_dir,
        video_path=None,
        ambix_path=None,
        iamf_path=None,
        youtube_path=None,
        error=None,
        use_python_ingest=True,
        channel_sensor_ids=sensor_ids,
        include_iamf=include_iamf,
        include_video=include_video,
        capture_audio_buffer=capture_audio_buffer,
        render_audio_source=CaptureRenderAudioSource.CAPTURE_BUFFER.value,
    )


class _StubStorage:
    """Minimal storage stub that satisfies IamfPipeline's DB queries."""

    node_row: dict | None = None

    async def get_node_by_id(self, node_id: str):
        del node_id
        return self.node_row

    async def query_source_trajectory_points(self, *, start_ns: int, end_ns: int, track_ids=None, limit=100_000):
        return []

    async def query_track_activity_intervals(self, *, start_ns: int, end_ns: int, track_ids=None, limit=100_000):
        return []

    async def query_tracks_in_window(self, start_ns: int, end_ns: int):
        return []

    async def query_detections_for_track(self, track_id: str, start_ns: int, end_ns: int):
        return []

    async def get_tracks_in_range(self, start_ns: int, end_ns: int):
        return []

    async def get_detections_for_track(self, track_id: str):
        return []

    async def upsert_capture_session(self, record):
        pass

    async def insert_large_artifact_for_session(self, *args, **kwargs):
        pass


class _StubStorageWithTrack(_StubStorage):
    node_row = {
        "position_m": [0.0, 0.0, 0.0],
        "orientation": {},
        "sensor_offsets_m": SIRITH_MIC_POSITIONS_M.tolist(),
    }

    def __init__(self, start_ns: int, end_ns: int) -> None:
        self._start_ns = start_ns
        self._end_ns = end_ns

    async def query_tracks_in_window(self, start_ns: int, end_ns: int):
        return [
            {
                "track_id": "trk-review",
                "tqi": 0.9,
                "confidence": 0.8,
            }
        ]

    async def query_detections_for_track(self, track_id: str, start_ns: int, end_ns: int):
        del track_id
        return [
            {
                "toa_ns": self._start_ns,
                "timestamp_ns": self._start_ns,
                "x": 1.0,
                "y": 0.0,
                "z": 0.0,
                "confidence": 0.8,
                "label_confidence": 0.9,
            },
            {
                "toa_ns": self._end_ns,
                "timestamp_ns": self._end_ns,
                "x": 1.0,
                "y": 0.0,
                "z": 0.0,
                "confidence": 0.8,
                "label_confidence": 0.9,
            },
        ]


class _StubStorageWithLaggingTrack(_StubStorage):
    def __init__(self, start_ns: int, end_ns: int) -> None:
        self._start_ns = start_ns
        self._end_ns = end_ns

    async def query_tracks_in_window(self, start_ns: int, end_ns: int):
        del start_ns, end_ns
        return [
            {
                "track_id": "trk-lagging",
                "status": "dropped",
                "tqi": 0.7,
                "confidence": 0.82,
            }
        ]

    async def query_detections_for_track(self, track_id: str, start_ns: int, end_ns: int):
        del track_id, start_ns, end_ns
        return [
            {
                "toa_ns": self._start_ns - 2_000_000_000,
                "timestamp_ns": self._start_ns - 2_000_000_000,
                "x": 1.0,
                "y": 0.0,
                "z": 0.0,
                "confidence": 0.0,
                "label_confidence": 0.75,
            },
            {
                "toa_ns": self._end_ns + 2_000_000_000,
                "timestamp_ns": self._end_ns + 2_000_000_000,
                "report_window_start_ns": self._start_ns + 2_000_000_000,
                "report_window_end_ns": self._end_ns + 2_000_000_000,
                "x": 1.2,
                "y": 0.1,
                "z": 0.0,
                "confidence": 0.0,
                "label_confidence": 0.76,
            },
        ]


class _StubStorageWithSingleReportWindowDetection(_StubStorage):
    def __init__(self, start_ns: int) -> None:
        self._start_ns = start_ns

    async def query_tracks_in_window(self, start_ns: int, end_ns: int):
        del start_ns, end_ns
        return [{"track_id": "trk-single", "tqi": 0.8, "confidence": 0.75}]

    async def query_detections_for_track(self, track_id: str, start_ns: int, end_ns: int):
        del track_id, start_ns, end_ns
        return [
            {
                "toa_ns": self._start_ns + 2_500_000_000,
                "timestamp_ns": self._start_ns + 2_500_000_000,
                "report_window_start_ns": self._start_ns + 2_000_000_000,
                "report_window_end_ns": self._start_ns + 3_000_000_000,
                "x": 0.5,
                "y": 1.0,
                "z": 0.0,
                "confidence": 0.75,
                "label_confidence": 0.82,
            }
        ]

# ── Tests ─────────────────────────────────────────────────────────────────────

class TestIamfPipelineE2E:
    """Full pipeline E2E with Python ingest buffer."""

    @pytest.fixture
    def work_dir(self, tmp_path: Path) -> Path:
        d = tmp_path / "capture_work"
        d.mkdir()
        return d

    @pytest.fixture
    def artifacts_dir(self, tmp_path: Path) -> Path:
        """Override the module-level ARTIFACTS_DIR for the test."""
        d = tmp_path / "artifacts"
        d.mkdir()
        return d

    @pytest.mark.asyncio
    async def test_lagging_track_bracketing_detections_become_live_trajectory(self):
        start_ns = 1_000_000_000_000
        end_ns = start_ns + 10_000_000_000
        provider = LiveTrackSourceTrajectoryProvider(_StubStorageWithLaggingTrack(start_ns, end_ns))
        result = await provider.source_trajectories(
            TrajectoryRequest("test_node", NodePose("test_node", (0.0, 0.0, 0.0), None), start_ns, end_ns)
        )

        assert [t.source_id for t in result.trajectories] == ["trk-lagging"]
        trajectory = result.trajectories[0]
        assert trajectory.node_id == "test_node"
        assert result.track_sources["trk-lagging"] == {
            "positions": TRACK_SOURCE_DETECTION_WAYPOINTS,
            "activity": ACTIVITY_SOURCE_REPORT_WINDOWS,
        }
        assert [(i.start_ns, i.end_ns) for i in trajectory.activity_intervals] == [
            (start_ns + 2_000_000_000, end_ns + 2_000_000_000)
        ]
        assert trajectory.samples[0].time_ns == start_ns - 2_000_000_000
        assert trajectory.samples[0].node_local_azimuth_deg == pytest.approx(0.0, abs=1e-9)

    @pytest.mark.asyncio
    async def test_single_detection_uses_report_window_as_activity(self):
        start_ns = 1_000_000_000_000
        provider = LiveTrackSourceTrajectoryProvider(_StubStorageWithSingleReportWindowDetection(start_ns))
        result = await provider.source_trajectories(
            TrajectoryRequest(
                "test_node", NodePose("test_node", (0.0, 0.0, 0.0), None), start_ns, start_ns + 10_000_000_000
            )
        )

        trajectory = result.trajectories[0]
        assert [(i.start_ns, i.end_ns) for i in trajectory.activity_intervals] == [
            (start_ns + 2_000_000_000, start_ns + 3_000_000_000)
        ]
        assert [sample.time_ns for sample in trajectory.samples] == [start_ns + 2_000_000_000, start_ns + 2_999_999_999]
        assert trajectory.samples[0].node_local_azimuth_deg == pytest.approx(63.4349, abs=1e-3)

    @pytest.mark.asyncio
    async def test_live_tracks_without_node_pose_are_reported_not_rendered(self):
        start_ns = 1_000_000_000_000
        provider = LiveTrackSourceTrajectoryProvider(_StubStorageWithSingleReportWindowDetection(start_ns))
        result = await provider.source_trajectories(TrajectoryRequest("test_node", None, start_ns, start_ns + 10**10))
        assert result.trajectories == ()
        assert "no site pose" in result.notes[0]

    @pytest.mark.asyncio
    async def test_track_without_activity_uses_padded_sample_span(self):
        start_ns = 1_000_000_000_000
        storage = _StubStorageWithTrack(start_ns, start_ns + 2_000_000_000)
        provider = LiveTrackSourceTrajectoryProvider(storage)
        result = await provider.source_trajectories(
            TrajectoryRequest("test_node", NodePose("test_node", (0.0, 0.0, 0.0), None), start_ns, start_ns + 2 * 10**9)
        )
        assert result.track_sources["trk-review"]["activity"] == ACTIVITY_SOURCE_PADDED_SAMPLE_SPAN

    @pytest.mark.asyncio
    async def test_full_pipeline_with_python_buffer(self, work_dir: Path, artifacts_dir: Path, monkeypatch):
        """IamfPipeline.run() end to end from a MultiSensorBuffer: third-order exports + manifest."""
        import minimappr.recording_render.artifacts as artifacts_module
        import minimappr.recording_render.object_recording_session_render as session_render_module

        # Hashing every export (GB-sized WAVs) and writing the summary must run off the event loop.
        loop_thread_id = threading.get_ident()
        io_thread_ids: list[int] = []

        def recording(function):
            def wrapper(*args, **kwargs):
                io_thread_ids.append(threading.get_ident())
                return function(*args, **kwargs)
            return wrapper

        monkeypatch.setattr(artifacts_module, "file_sha256", recording(artifacts_module.file_sha256))
        monkeypatch.setattr(session_render_module, "_write_summary_json", recording(session_render_module._write_summary_json))
        sensor_ids = [f"test_node:ch{i}" for i in range(N_CHANNELS)]
        buffer = MultiSensorBuffer(max_duration_seconds=30.0)
        start_ns = time.time_ns()
        capture_buffer = await _populate_buffer(buffer, sensor_ids, start_ns)
        end_ns = start_ns + int(DURATION_S * 1_000_000_000)
        buffer.pin("test_session", start_ns)
        record = _make_session_record(
            capture_buffer,
            session_id="e2e_test_session", work_dir=work_dir, start_ns=start_ns, end_ns=end_ns, sensor_ids=sensor_ids
        )
        pipeline = IamfPipeline(sidecar_url=None, db_storage=_StubStorage(), multi_sensor_buffer=buffer)
        try:
            outcome = await pipeline.run(record)
        finally:
            buffer.unpin("test_session")

        assert record.error is None, f"Pipeline failed: {record.error}"
        assert outcome is not None and record.manifest_path is not None and record.manifest_path.is_file()
        for export_format in ("adm", "ambix", "stems", "trajectories"):
            assert record.render_status[export_format] == "completed", (export_format, record.render_errors)
        assert "raw" not in record.render_status  # no raw store: that status belongs to the write-through
        with wave.open(str(record.ambix_path), "rb") as w:
            assert w.getnchannels() == 16
        assert io_thread_ids and loop_thread_id not in io_thread_ids
        if shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None:
            assert record.render_status["iamf"] == "completed", record.render_errors
            assert record.iamf_path is not None and record.iamf_path.stat().st_size > 0

    @pytest.mark.asyncio
    async def test_full_pipeline_keeps_every_object_stem_and_summary(
        self,
        work_dir: Path,
        artifacts_dir: Path,
    ):
        """Live-track policy: each live track becomes its own stem; the summary records tier and provenance."""
        sensor_ids = [f"test_node:ch{i}" for i in range(N_CHANNELS)]
        buffer = MultiSensorBuffer(max_duration_seconds=30.0)
        start_ns = time.time_ns()
        capture_buffer = await _populate_buffer(buffer, sensor_ids, start_ns)
        end_ns = start_ns + int(DURATION_S * 1_000_000_000)
        buffer.pin("test_session_object", start_ns)
        record = _make_session_record(
            capture_buffer,
            session_id="e2e_object_session", work_dir=work_dir, start_ns=start_ns, end_ns=end_ns, sensor_ids=sensor_ids
        )
        pipeline = IamfPipeline(
            sidecar_url=None,
            db_storage=_StubStorageWithTrack(start_ns, end_ns),
            multi_sensor_buffer=buffer,
            artifact_dir=artifacts_dir,
            trajectory_policy=RecordingTrajectorySourcePolicy.LIVE_TRACK,
        )
        try:
            outcome = await pipeline.run(record)
        finally:
            buffer.unpin("test_session_object")

        assert outcome is not None
        assert list(outcome.exports.stem_paths) == ["trk-review"]
        with wave.open(str(outcome.exports.stem_paths["trk-review"]), "rb") as w:
            assert w.getnchannels() == 1
            assert w.getframerate() == SAMPLE_RATE
            assert w.getnframes() > 0
        payload = json.loads(outcome.summary_path.read_text())
        assert payload["single_node"]["microphone_geometry_source"] == "registered_sensor_offsets"
        assert payload["trajectory_sources"]["trk-review"]["positions"] == TRACK_SOURCE_DETECTION_WAYPOINTS
        assert payload["render_context"]["trajectory_provider"] == "live_track"
        (entry,) = payload["single_node"]["objects"]
        assert entry["covariance_tier"] in {"target_silent_frames", "target_silent_frames_leak_robust", "spatially_white"}
        assert entry["dropped_nulls"] == []
        assert sum(entry["direction_provenance_counts"].values()) > 0
        # The one-slot object WAV is gone; every object lives in the stems + trajectory files.
        assert record.object_path is None and record.positions_path is None
        document = json.loads(outcome.exports.trajectory_paths["trk-review"].read_text())
        assert document["direction_samples"][0]["listener_azimuth_deg"] == pytest.approx(0.0, abs=1e-6)
        assert record.object_count == 1

    @pytest.mark.asyncio
    async def test_full_pipeline_produces_third_order_iamf_and_mp4(
        self,
        work_dir: Path,
        artifacts_dir: Path,
    ):
        """Objects are encoded into the third-order scene: the IAMF and its MP4 carry one
        16-stream ``ambisonic 3`` element (R13; video muxing with third-order IAMF is a follow-up)."""
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            pytest.skip("ffmpeg/ffprobe not installed")
        from minimappr.recording_render.ffmpeg_third_order_iamf import probe_iamf_audio_element_layouts

        sensor_ids = [f"test_node:ch{i}" for i in range(N_CHANNELS)]
        buffer = MultiSensorBuffer(max_duration_seconds=30.0)
        start_ns = time.time_ns()
        capture_buffer = await _populate_buffer(buffer, sensor_ids, start_ns)
        end_ns = start_ns + int(DURATION_S * 1_000_000_000)
        buffer.pin("test_session_rust", start_ns)
        record = _make_session_record(
            capture_buffer,
            session_id="e2e_rust_session", work_dir=work_dir, start_ns=start_ns, end_ns=end_ns, sensor_ids=sensor_ids
        )
        pipeline = IamfPipeline(
            sidecar_url=None,
            db_storage=_StubStorageWithTrack(start_ns, end_ns),
            multi_sensor_buffer=buffer,
            artifact_dir=artifacts_dir,
            trajectory_policy=RecordingTrajectorySourcePolicy.LIVE_TRACK,
        )
        try:
            await pipeline.run(record)
        finally:
            buffer.unpin("test_session_rust")

        assert record.error is None, f"Pipeline failed: {record.error}"
        assert record.iamf_path.suffix == ".iamf" and record.youtube_path.suffix == ".mp4"
        for path in (record.iamf_path, record.youtube_path):
            assert ("ambisonic 3", 16) in await probe_iamf_audio_element_layouts(path), path
        # The COP-style visual is part of the object render (the ``visual`` download).
        assert record.visual_path is not None and record.visual_path.stat().st_size > 0

    @pytest.mark.asyncio
    async def test_ambisonics_only_pipeline(self, work_dir: Path, artifacts_dir: Path):
        """When include_iamf=False, the pipeline should produce ambisonics WAV only."""
        sensor_ids = [f"test_node:ch{i}" for i in range(N_CHANNELS)]
        buffer = MultiSensorBuffer(max_duration_seconds=30.0)

        start_ns = time.time_ns()
        capture_buffer = await _populate_buffer(buffer, sensor_ids, start_ns)
        end_ns = start_ns + int(DURATION_S * 1_000_000_000)

        buffer.pin("test_session_ambix", start_ns)

        record = _make_session_record(
            capture_buffer,
            session_id="e2e_ambix_only",
            work_dir=work_dir,
            start_ns=start_ns,
            end_ns=end_ns,
            sensor_ids=sensor_ids,
            include_iamf=False,
            first_frame_pts_ns=None,
        )

        import minimappr.recording_render.pipeline as iamf_mod
        original_artifacts_dir = iamf_mod.ARTIFACTS_DIR
        iamf_mod.ARTIFACTS_DIR = artifacts_dir

        storage = _StubStorage()
        pipeline = IamfPipeline(
            sidecar_url=None,
            db_storage=storage,
            multi_sensor_buffer=buffer,
        )

        try:
            await pipeline.run(record)
        finally:
            iamf_mod.ARTIFACTS_DIR = original_artifacts_dir
            buffer.unpin("test_session_ambix")

        assert record.error is None, f"Ambisonics-only pipeline failed: {record.error}"

        # Verify ambix WAV was written to artifacts dir.
        ambix_files = list(artifacts_dir.glob("*_ambix.wav"))
        assert len(ambix_files) >= 1, f"Expected ambix WAV in {artifacts_dir}, found: {list(artifacts_dir.iterdir())}"

        # Verify the WAV is valid.
        ambix_path = ambix_files[0]
        with wave.open(str(ambix_path), "rb") as w:
            assert w.getnchannels() == 4, f"Expected 4 channels, got {w.getnchannels()}"
            assert w.getsampwidth() == 2, "Expected 16-bit PCM"
            # Sample rate should be OUTPUT_RATE_HZ (48000) after resampling.
            assert w.getframerate() == OUTPUT_RATE_HZ, f"Expected {OUTPUT_RATE_HZ} Hz, got {w.getframerate()}"

        # No IAMF file should be produced.
        iamf_files = list(artifacts_dir.glob("*_audio.iamf"))
        assert len(iamf_files) == 0, "IAMF file should not be produced when include_iamf=False"

    @pytest.mark.asyncio
    async def test_extract_range_coverage_diagnostics(self):
        """Verify extract_range returns coverage diagnostics with no gaps for synthetic input."""
        sensor_ids = [f"test_node:ch{i}" for i in range(N_CHANNELS)]
        buffer = MultiSensorBuffer(max_duration_seconds=30.0)

        start_ns = time.time_ns()
        capture_buffer = await _populate_buffer(buffer, sensor_ids, start_ns)
        end_ns = start_ns + int(DURATION_S * 1_000_000_000)

        buffer.pin("test_diag", start_ns)

        channels, sr, diag = await buffer.extract_range(sensor_ids, start_ns, end_ns)

        buffer.unpin("test_diag")

        # Verify basic shape.
        assert channels.shape[0] == N_CHANNELS, f"Expected {N_CHANNELS} channels, got {channels.shape[0]}"
        assert channels.shape[1] > 0, "Expected non-zero samples"

        # Verify coverage diagnostics.
        assert "channel_coverage_ratios" in diag, "Missing channel_coverage_ratios in sync_diag"
        assert "coverage_warnings" in diag, "Missing coverage_warnings in sync_diag"

        # Synthetic input should have near-perfect coverage.
        for i, ratio in enumerate(diag["channel_coverage_ratios"]):
            assert ratio >= 0.99, f"Channel {i} coverage ratio {ratio:.2%} is below 99%"

        # No warnings expected for complete synthetic input.
        assert len(diag["coverage_warnings"]) == 0, f"Unexpected warnings: {diag['coverage_warnings']}"

    @pytest.mark.asyncio
    async def test_extract_range_missing_channel_warning(self):
        """Verify extract_range warns when a channel has <50% coverage."""
        sensor_ids = [f"test_node:ch{i}" for i in range(N_CHANNELS)]
        buffer = MultiSensorBuffer(max_duration_seconds=30.0)

        start_ns = time.time_ns()
        # Only populate 2 of 4 channels.
        for ch_idx in range(2):
            sensor_id = sensor_ids[ch_idx]
            samples = _sine(440.0, DURATION_S)
            await buffer.append(
                sensor_id=sensor_id,
                sample_rate_hz=SAMPLE_RATE,
                start_time_ns=start_ns,
                samples=samples,
            )

        end_ns = start_ns + int(DURATION_S * 1_000_000_000)

        channels, sr, diag = await buffer.extract_range(sensor_ids, start_ns, end_ns)

        # Missing channels should produce warnings.
        assert len(diag["coverage_warnings"]) >= 2, (
            f"Expected warnings for 2 missing channels, got {len(diag['coverage_warnings'])}: {diag['coverage_warnings']}"
        )

        # Missing channels should have 0% coverage.
        for i in [2, 3]:
            assert diag["channel_coverage_ratios"][i] < 0.5, (
                f"Channel {i} should have <50% coverage but has {diag['channel_coverage_ratios'][i]:.2%}"
            )
