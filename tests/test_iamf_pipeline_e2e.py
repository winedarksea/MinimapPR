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
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest

from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.capture_audio_buffer import ChunkedCaptureSessionBuffer
from minimappr.core.capture_write_through import CaptureRenderAudioSource
from minimappr.core.capture_session import CaptureSessionRecord, CaptureState
from minimappr.recording_render.ffmpeg_iamf import (
    _encode_iamf_ffmpeg,
    _encode_iamf_ffmpeg_objects_v11,
    _ffmpeg_mux,
    _ffmpeg_supports_iamf_object_based,
)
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
from minimappr.recording_render.wav_io import _write_wav
from minimappr.utils.audio import write_wav_mono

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


def _assert_two_element_iamf_groups(groups: list[dict]) -> None:
    """Assert ffprobe stream_groups describe the IAMF v1.0 2-element layout:
    a 4-channel SCENE_BASED (ambisonic) bed, a 1-channel CHANNEL_BASED
    (mono) object, and a Mix Presentation referencing both with loudness_info.
    """
    element_groups = [g for g in groups if g["type"] == "IAMF Audio Element"]
    mix_groups = [g for g in groups if g["type"] == "IAMF Mix Presentation"]
    assert len(element_groups) == 2, groups
    assert len(mix_groups) == 1, groups

    scene_groups = [
        g for g in element_groups
        if g["components"][0]["audio_element_type"] == 1
    ]
    object_groups = [
        g for g in element_groups
        if g["components"][0]["audio_element_type"] == 0
    ]
    assert len(scene_groups) == 1, element_groups
    assert len(object_groups) == 1, element_groups
    assert scene_groups[0]["nb_streams"] == 4, scene_groups[0]
    assert object_groups[0]["nb_streams"] == 1, object_groups[0]
    assert (
        scene_groups[0]["components"][0]["subcomponents"][0]["channel_layout"]
        == "ambisonic 1"
    )
    assert (
        object_groups[0]["components"][0]["subcomponents"][0]["channel_layout"]
        == "mono"
    )

    mix_group = mix_groups[0]
    assert mix_group["nb_streams"] == 5, mix_group
    submix = mix_group["components"][0]["subcomponents"][1]
    assert submix["nb_elements"] == 2, submix
    layout = submix["pieces"][-1]
    assert "integrated_loudness" in layout, submix
    assert "digital_peak" in layout, submix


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
    async def test_ffmpeg_mux_raises_when_iamf_mux_fails(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        video_path = tmp_path / "video.mp4"
        iamf_path = tmp_path / "audio.iamf"
        ambix_path = tmp_path / "ambix.wav"
        output_path = tmp_path / "youtube_export.mp4"

        video_path.write_bytes(b"video")
        iamf_path.write_bytes(b"iamf")
        ambix_path.write_bytes(b"wav")

        try_iamf_mock = AsyncMock(return_value=False)
        monkeypatch.setattr("minimappr.recording_render.ffmpeg_iamf._try_iamf_mux", try_iamf_mock)

        with pytest.raises(RuntimeError, match="IAMF-in-MP4 mux failed"):
            await _ffmpeg_mux(
                video_path,
                iamf_path,
                ambix_path,
                output_path,
                video_audio_offset_s=0.125,
            )

        try_iamf_mock.assert_awaited_once_with(video_path, iamf_path, output_path, 0.125)

    @pytest.mark.asyncio
    async def test_ffmpeg_iamf_encode_remuxes_into_youtube_mp4(self, tmp_path: Path):
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            pytest.skip("ffmpeg/ffprobe not installed")

        n_samples = OUTPUT_RATE_HZ
        t = np.arange(n_samples, dtype=np.float32) / OUTPUT_RATE_HZ
        bed = np.stack(
            [
                0.05 * np.sin(2 * math.pi * 440.0 * t),
                0.02 * np.sin(2 * math.pi * 550.0 * t),
                0.02 * np.sin(2 * math.pi * 660.0 * t),
                0.02 * np.sin(2 * math.pi * 770.0 * t),
            ]
        ).astype(np.float32)
        obj = (0.02 * np.sin(2 * math.pi * 880.0 * t)).astype(np.float32)
        loudness = __import__(
            "minimappr.recording_render.render_types",
            fromlist=["LoudnessMeasurement"],
        ).LoudnessMeasurement(integrated_lufs=-20.0, true_peak_dbfs=-3.0)

        bed_path = tmp_path / "bed.wav"
        object_path = tmp_path / "object.wav"
        iamf_path = tmp_path / "audio.iamf"
        video_path = tmp_path / "video.mp4"
        output_path = tmp_path / "youtube_export.mp4"

        _write_wav(bed_path, bed, OUTPUT_RATE_HZ)
        write_wav_mono(object_path, obj, OUTPUT_RATE_HZ)
        await _encode_iamf_ffmpeg(
            bed_path,
            object_path,
            iamf_path,
            loudness,
            [loudness],
        )

        # The standalone .iamf must itself be a clean, decodable IAMF stream:
        # 2 audio elements (4ch ambisonic scene + 1ch mono object) and 1 mix
        # presentation referencing all 5 substreams with loudness_info filled in.
        iamf_probe = subprocess.run(
            [
                "ffprobe",
                "-hide_banner",
                "-v",
                "error",
                "-show_stream_groups",
                "-of",
                "json",
                str(iamf_path),
            ],
            capture_output=True,
            text=True,
        )
        assert iamf_probe.returncode == 0, iamf_probe.stderr
        assert iamf_probe.stderr == ""
        iamf_groups = json.loads(iamf_probe.stdout)["stream_groups"]
        _assert_two_element_iamf_groups(iamf_groups)

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x240:rate=30:duration=1",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(video_path),
            ],
            check=True,
        )

        await _ffmpeg_mux(
            video_path,
            iamf_path,
            tmp_path / "ambix.wav",
            output_path,
            video_audio_offset_s=0.0,
        )

        probe = subprocess.run(
            [
                "ffprobe",
                "-hide_banner",
                "-v",
                "error",
                "-show_stream_groups",
                "-of",
                "json",
                str(output_path),
            ],
            capture_output=True,
            text=True,
        )
        assert probe.returncode == 0, probe.stderr
        assert probe.stderr == ""
        assert "IAMF Mix Presentation" in probe.stdout
        mp4_groups = json.loads(probe.stdout)["stream_groups"]
        _assert_two_element_iamf_groups(mp4_groups)

    @pytest.mark.asyncio
    async def test_ffmpeg_object_based_iamf_not_yet_supported(self):
        """OBJECT_BASED + SINGLE_POSITION are post-v1.1 draft IAMF extensions.

        ffmpeg has no `-stream_group audio_element_type=object` support as
        of 8.0.1, so the v1.1 groundwork stays a no-op. This test pins that
        assumption: when ffmpeg adds support, the probe will start returning
        True and this test will need updating alongside implementing
        `_encode_iamf_ffmpeg_objects_v11`.
        """
        if shutil.which("ffmpeg") is None:
            pytest.skip("ffmpeg not installed")

        assert await _ffmpeg_supports_iamf_object_based() is False

        with pytest.raises(NotImplementedError):
            await _encode_iamf_ffmpeg_objects_v11(
                Path("bed.wav"),
                Path("object.wav"),
                Path("positions.json"),
                Path("out.iamf"),
                __import__(
                    "minimappr.recording_render.render_types",
                    fromlist=["LoudnessMeasurement"],
                ).LoudnessMeasurement(integrated_lufs=-20.0, true_peak_dbfs=-3.0),
                [],
            )

    @pytest.mark.asyncio
    async def test_full_pipeline_with_python_buffer(self, work_dir: Path, artifacts_dir: Path):
        """IamfPipeline.run() end to end from a MultiSensorBuffer: third-order exports + manifest."""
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
