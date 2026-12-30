"""One node's bad clock, reset or over-long stream never costs a calibration bundle or another node's audio."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from minimappr.calibration.bundle_validation import validate_calibration_artifact_directory
from minimappr.calibration.bundle_validation_findings import BundleFindingCode, FindingSeverity
from minimappr.calibration.pipeline import CalibrationPipeline
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.environment import StaticEnvironmentProvider
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.models import NodeType, TimeQuality
from minimappr.sim.binary_ingest_encoder import (
    BinaryIngestFrame,
    BinaryIngestNodeHeader,
    encode_binary_ingest_payload,
)
from tests.test_calibration_capture import ORIGIN, _build_session, _StubStorage
from tests.test_capture_bundle_completeness_e2e import _through_python_ingest, _through_sidecar

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 1_600
FRAME_NS = 100_000_000
SECOND_NS = 1_000_000_000
FORTY_DAYS_NS = 40 * 24 * 3_600 * SECOND_NS
FRAMES_PER_UPLOAD = 3
UPLOADS = 4
NO_LOSSES = {"timeline_resets": 0, "samples_beyond_bound": 0, "samples_before_start": 0, "samples_not_placed": 0}
HEALTHY, BAD = "node-a", "node-b"
SITE_FRAME = LocalCoordinateFrame(origin=ORIGIN, mode="flat")


async def _bundle(work_path: Path, capture_buffer, node_ids: list[str], start_ns: int, end_ns: int) -> tuple[Path, dict]:
    pipeline = CalibrationPipeline(
        storage=_StubStorage(SITE_FRAME),
        coordinate_frame=SITE_FRAME,
        environment_provider=StaticEnvironmentProvider(temperature_c=20.0, humidity_fraction=0.5),
        artifact_dir=work_path / "artifacts",
    )
    record = _build_session(work_path, capture_buffer, {node_id: [f"{node_id}:ch0"] for node_id in node_ids}, start_ns, end_ns)
    await pipeline.run(record)
    return record.work_dir, json.loads(record.calibration_manifest_path.read_text())


def _findings(bundle_dir: Path, code: BundleFindingCode) -> dict[str, dict]:
    report = validate_calibration_artifact_directory(bundle_dir, {"schema_version": 2, "events": []})
    found = [finding for finding in report.findings if finding.code is code]
    assert all(finding.severity is FindingSeverity.WARNING for finding in found)
    return {finding.node_id: dict(finding.details) for finding in found}


def _uploads(node_id: str, first_start_ns: int, *, frames_on_build_date: int) -> list[bytes]:
    header = BinaryIngestNodeHeader(
        node_id=node_id, node_type=NodeType.POINT, sensor_offsets_m=[(0.0, 0.0, 0.0)], position_geo=ORIGIN
    )
    uploads = []
    for first_frame in range(0, UPLOADS * FRAMES_PER_UPLOAD, FRAMES_PER_UPLOAD):
        frames = []
        for index in range(first_frame, first_frame + FRAMES_PER_UPLOAD):
            wrong = index < frames_on_build_date
            samples = np.random.default_rng([index, len(node_id)]).normal(0.0, 0.05, size=(1, FRAME_SAMPLES))
            frames.append(
                BinaryIngestFrame(
                    channels_first_samples=samples.astype(np.float32),
                    start_time_ns=first_start_ns + index * FRAME_NS - (FORTY_DAYS_NS if wrong else 0),
                    sample_rate_hz=SAMPLE_RATE_HZ,
                    start_sample_index=index * FRAME_SAMPLES,
                    sequence=index + 1,
                    time_quality=TimeQuality.FREE_RUNNING if wrong else TimeQuality.GPS_LOCKED,
                    boot_id=11,
                )
            )
        uploads.append(encode_binary_ingest_payload(header, frames, format_version=3))
    return uploads


@pytest.mark.parametrize("send", [_through_python_ingest, _through_sidecar], ids=["python", "rust_sidecar"])
async def test_a_node_starting_on_the_build_date_costs_only_its_own_first_packets(send, tmp_path, temp_storage) -> None:
    start_ns = time.time_ns() - 2 * SECOND_NS
    end_ns = start_ns + UPLOADS * FRAMES_PER_UPLOAD * FRAME_NS
    healthy_uploads = _uploads(HEALTHY, start_ns, frames_on_build_date=0)
    # The clock jumps to true time in the middle of the second upload.
    bad_uploads = _uploads(BAD, start_ns, frames_on_build_date=4)

    async def capture(name: str, node_ids: list[str], uploads: list[bytes]) -> tuple[Path, dict]:
        audio_buffer = MultiSensorBuffer(max_duration_seconds=30.0)
        capture_buffer = await audio_buffer.start_capture(
            "session", [f"{node_id}:ch0" for node_id in node_ids], max_duration_seconds=30.0, session_started_ns=start_ns
        )
        work_path = tmp_path / name
        work_path.mkdir()
        await send(uploads, audio_buffer, temp_storage, work_path)
        return await _bundle(work_path, capture_buffer, node_ids, start_ns, end_ns)

    alone_dir, _manifest = await capture("alone", [HEALTHY], healthy_uploads)
    interleaved = [upload for pair in zip(bad_uploads, healthy_uploads, strict=True) for upload in pair]
    both_dir, manifest = await capture("both", [HEALTHY, BAD], interleaved)

    healthy, bad = manifest["nodes"]
    for file_key in ("audio_file", "frame_timing_file"):
        assert (both_dir / healthy[file_key]).read_bytes() == (alone_dir / healthy[file_key]).read_bytes()
    healthy_timing = json.loads((both_dir / healthy["frame_timing_file"]).read_text())
    assert len(healthy_timing["frames"]) == UPLOADS * FRAMES_PER_UPLOAD
    assert healthy["audio_losses"] == NO_LOSSES

    bad_timing = json.loads((both_dir / bad["frame_timing_file"]).read_text())
    assert [(frame["sample_offset"], frame["start_time_ns"], frame["sequence"]) for frame in bad_timing["frames"]] == [
        (index * FRAME_SAMPLES, start_ns + index * FRAME_NS, index + 1) for index in range(4, UPLOADS * FRAMES_PER_UPLOAD)
    ]
    assert bad["audio_losses"] == NO_LOSSES | {"samples_not_placed": 4 * FRAME_SAMPLES}
    assert manifest["nodes_without_audio"] == []
    assert _findings(both_dir, BundleFindingCode.NODE_AUDIO_LOST) == {BAD: {"samples_not_placed": 4 * FRAME_SAMPLES}}


START_NS = 1_798_000_000 * SECOND_NS
BOUND_SECONDS = 10.0


async def _synthetic_capture(tmp_path: Path, bad_frames: list[tuple[int, int]]) -> tuple[Path, dict]:
    """A healthy node fills 5 s; the bad one sends 100 ms frames at (time from the start in ns, sample index)."""
    audio_buffer = MultiSensorBuffer(max_duration_seconds=5.0)
    capture_buffer = await audio_buffer.start_capture(
        "session", [f"{HEALTHY}:ch0", f"{BAD}:ch0"], max_duration_seconds=BOUND_SECONDS, session_started_ns=START_NS
    )
    healthy_frames = [(index * FRAME_NS, index * FRAME_SAMPLES) for index in range(50)]
    for node_id, frames in ((HEALTHY, healthy_frames), (BAD, bad_frames)):
        for offset_ns, sample_index in frames:
            capture_buffer.append(
                sensor_id=f"{node_id}:ch0",
                sample_rate_hz=SAMPLE_RATE_HZ,
                start_time_ns=START_NS + offset_ns,
                samples=np.full(FRAME_SAMPLES, 0.25, dtype=np.float32),
                start_sample_index=sample_index,
            )
    return await _bundle(tmp_path, capture_buffer, [HEALTHY, BAD], START_NS, START_NS + 5 * SECOND_NS)


def _run(first_offset_ns: int, count: int, first_index: int = 0) -> list[tuple[int, int]]:
    return [(first_offset_ns + index * FRAME_NS, (first_index + index) * FRAME_SAMPLES) for index in range(count)]


async def test_a_node_that_reset_or_overran_the_bound_keeps_what_it_holds(tmp_path) -> None:
    # Clock 9 s early, then 11 s forward: more than the bound, both times possible.
    reset_dir, manifest = await _synthetic_capture(tmp_path / "reset", _run(-9 * SECOND_NS, 5) + _run(2 * SECOND_NS + SECOND_NS // 2, 20, 5))
    healthy, bad = manifest["nodes"]
    assert healthy["audio_losses"] == NO_LOSSES
    assert bad["audio_losses"] == NO_LOSSES | {"timeline_resets": 1}
    assert len(json.loads((reset_dir / bad["frame_timing_file"]).read_text())["frames"]) == 20
    assert _findings(reset_dir, BundleFindingCode.NODE_AUDIO_LOST) == {BAD: {"timeline_resets": 1}}

    long_dir, manifest = await _synthetic_capture(tmp_path / "long", _run(0, 103))
    healthy, bad = manifest["nodes"]
    assert healthy["audio_losses"] == NO_LOSSES
    assert bad["audio_losses"] == NO_LOSSES | {"samples_beyond_bound": 3 * FRAME_SAMPLES}
    assert (long_dir / bad["audio_file"]).read_bytes() == (long_dir / healthy["audio_file"]).read_bytes()


@pytest.mark.parametrize(
    ("bad_frames", "reason", "losses"),
    [
        ([], "no_packets_received", {}),
        (_run(-FORTY_DAYS_NS, 5), "no_possible_packet_time", {"samples_not_placed": 5 * FRAME_SAMPLES}),
        (_run(8 * SECOND_NS, 5), "no_audio_in_time_window", {}),
    ],
)
async def test_a_node_without_usable_audio_is_listed_with_the_reason(tmp_path, bad_frames, reason, losses) -> None:
    bundle_dir, manifest = await _synthetic_capture(tmp_path, bad_frames)
    assert [node["node_id"] for node in manifest["nodes"]] == [HEALTHY]
    assert manifest["nodes_without_audio"] == [{"node_id": BAD, "reason": reason, "audio_losses": NO_LOSSES | losses}]
    assert _findings(bundle_dir, BundleFindingCode.NODE_WITHOUT_AUDIO) == {BAD: {"reason": reason, **losses}}


async def test_an_unreadable_node_is_listed_and_logged(tmp_path, monkeypatch, caplog) -> None:
    from minimappr.core.capture_audio_buffer import ChunkedCaptureSessionBuffer

    readable = ChunkedCaptureSessionBuffer.frame_timings_in_range

    def broken_for_the_bad_node(self, sensor_id, start_ns, end_ns):
        if sensor_id.startswith(BAD):
            raise ValueError("corrupt timing")
        return readable(self, sensor_id, start_ns, end_ns)

    monkeypatch.setattr(ChunkedCaptureSessionBuffer, "frame_timings_in_range", broken_for_the_bad_node)
    _bundle_dir, manifest = await _synthetic_capture(tmp_path, _run(0, 5))
    assert [entry["reason"] for entry in manifest["nodes_without_audio"]] == ["extraction_failed"]
    assert "corrupt timing" in caplog.text


async def test_a_session_without_any_audio_fails_and_says_why(tmp_path) -> None:
    audio_buffer = MultiSensorBuffer(max_duration_seconds=5.0)
    capture_buffer = await audio_buffer.start_capture("session", [f"{BAD}:ch0"], max_duration_seconds=5.0)
    with pytest.raises(RuntimeError, match="no_packets_received"):
        await _bundle(tmp_path, capture_buffer, [BAD], START_NS, START_NS + SECOND_NS)


async def test_a_started_session_knows_its_server_time(tmp_path) -> None:
    from minimappr.core.capture_session import CaptureSessionManager, CaptureStartRequest

    manager = CaptureSessionManager()
    record = await manager.start(
        CaptureStartRequest(
            stream_key="calibration",
            work_dir=tmp_path,
            multi_sensor_buffer=MultiSensorBuffer(max_duration_seconds=5.0),
            channel_sensor_ids=[f"{BAD}:ch0"],
            max_duration_s=5.0,
            record_video=False,
        )
    )
    for index, start_ns in enumerate([time.time_ns() - FORTY_DAYS_NS, time.time_ns()]):
        record.capture_audio_buffer.append(
            sensor_id=f"{BAD}:ch0",
            sample_rate_hz=SAMPLE_RATE_HZ,
            start_time_ns=start_ns,
            samples=np.zeros(FRAME_SAMPLES, dtype=np.float32),
            start_sample_index=index * FRAME_SAMPLES,
        )
    losses = record.capture_audio_buffer.audio_losses([f"{BAD}:ch0"])
    assert (losses.samples_not_placed, losses.timeline_resets) == (FRAME_SAMPLES, 0)
    await manager.stop(record.session_id)


async def test_a_changed_sample_rate_costs_the_capture_its_audio_and_the_live_buffer_nothing(caplog) -> None:
    sensor_ids = ["node:ch0", "node:ch1"]
    buffer = MultiSensorBuffer(max_duration_seconds=10.0)
    start_ns = time.time_ns()
    capture = await buffer.start_capture("session", sensor_ids, max_duration_seconds=10.0, session_started_ns=start_ns)
    for index, rate_hz in enumerate((16_000, 16_000, 8_000, 8_000)):
        for sensor_id in sensor_ids:
            await buffer.append(
                sensor_id=sensor_id,
                sample_rate_hz=rate_hz,
                start_time_ns=start_ns + index * 100_000_000,
                samples=np.ones(rate_hz // 10, dtype=np.float32),
            )
    end_ns = start_ns + 400_000_000
    for sensor_id in sensor_ids:
        assert await buffer.sensor_end_time_ns(sensor_id) == end_ns
        assert capture.audio_losses([sensor_id]).samples_not_placed == 3_200  # 0.2 s at the capture's rate
    channels, rate_hz, _, _ = capture.extract_held_range(sensor_ids, start_ns, end_ns)
    assert rate_hz == 16_000 and channels.shape == (2, 6_400) and channels.sum() == 2 * 3_200
    assert len([record for record in caplog.records if "is counted as lost" in record.getMessage()]) == 2
