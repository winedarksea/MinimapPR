"""A calibration capture keeps what an offline re-solve needs, on both ingest paths.

The same firmware uploads go through ``core/ingest.py`` and through the real
sidecar plus ``api/stream_consumer.py``; both bundles must state the same facts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from minimappr.api.binary_ingest import parse_binary_ingest_payload
from minimappr.api.binary_ingest_sections import ReportedPositionFix
from minimappr.api.stream_consumer import IngestStreamConsumer, StreamConsumerConfig
from minimappr.calibration.pipeline import CalibrationPipeline
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.captured_packet_timing import ReportedClockHoldover
from minimappr.core.environment import LiveEnvironmentProvider
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.models import GeoPoint, IngestFrameRequest, NodeOverrides, NodeType, TimeQuality
from minimappr.sim.binary_ingest_encoder import (
    BinaryIngestFrame,
    BinaryIngestNodeHeader,
    encode_binary_ingest_payload,
)
from tests.rust_sidecar_e2e_helpers import post_binary_ingest, replay_dsp_event_manifests, running_rust_sidecar
from tests.test_calibration_capture import _build_session
from tests.test_ingest_storage_lock_isolation import _processor
from tests.test_stream_consumer import _RecordingIngestTransport

NODE_ID = "tetra-under-test"
SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 1_600
FRAME_NS = 100_000_000
FRAMES_PER_UPLOAD = 3
PAUSE_BETWEEN_UPLOADS_SECONDS = 0.5
SITE = GeoPoint(lat=45.0, lon=-93.0, alt_m=250.0)
OFFSETS_M = [(0.0, 0.0, 0.05), (0.05, 0.0, 0.0), (-0.03, 0.04, 0.0), (-0.03, -0.04, 0.0)]
HDOP = 1.5
BAKED_HEADING_DEG = 90.0
HOLDOVER = ReportedClockHoldover(active=True, age_ms=34_000, predicted_error_ns=85_000)
NO_HOLDOVER = ReportedClockHoldover(active=False)


def _uploads(first_start_ns: int) -> list[bytes]:
    """Two uploads across a reboot; GPS is lost in the middle of the first."""
    uploads = []
    for upload_index in range(2):
        frames = []
        for index_in_upload in range(FRAMES_PER_UPLOAD):
            in_holdover = upload_index == 0 and index_in_upload > 0
            frame_index = upload_index * FRAMES_PER_UPLOAD + index_in_upload
            samples = np.random.default_rng(frame_index).normal(0.0, 0.05, size=(4, FRAME_SAMPLES))
            frames.append(
                BinaryIngestFrame(
                    channels_first_samples=samples.astype(np.float32),
                    start_time_ns=first_start_ns + frame_index * FRAME_NS,
                    sample_rate_hz=SAMPLE_RATE_HZ,
                    # The node counts from zero again after its reboot.
                    start_sample_index=index_in_upload * FRAME_SAMPLES,
                    sequence=index_in_upload + 1,
                    time_quality=TimeQuality.GPS_HOLDOVER if in_holdover else TimeQuality.GPS_LOCKED,
                    clock_holdover=HOLDOVER if in_holdover else NO_HOLDOVER,
                    boot_id=1007 + upload_index,
                    reported_position_fix=ReportedPositionFix(
                        flags=0x77,  # everything but a receiver accuracy
                        latitude_deg=SITE.lat,
                        longitude_deg=SITE.lon,
                        altitude_msl_m=SITE.alt_m,
                        hdop=HDOP,
                        horizontal_accuracy_m=None,
                        satellites_used=11,
                        gga_fix_quality=1,
                        baked_heading_deg=BAKED_HEADING_DEG,
                    )
                    if frame_index == 0
                    else None,
                )
            )
        header = BinaryIngestNodeHeader(
            node_id=NODE_ID,
            node_type=NodeType.SIRITH_TETRA,
            sensor_offsets_m=OFFSETS_M,
            position_geo=SITE,
            firmware="tetra-fw 1.2.3",
            boot_count=7 + upload_index,
        )
        uploads.append(encode_binary_ingest_payload(header, frames, format_version=3))
    return uploads


async def _through_python_ingest(uploads: list[bytes], audio_buffer: MultiSensorBuffer, storage, _tmp_path) -> None:
    processor = _processor(storage)
    processor._buffer = audio_buffer
    for upload in uploads:
        payload = parse_binary_ingest_payload(upload)
        for buffered in payload.buffered_frames:
            await processor.process_frame(
                IngestFrameRequest(node=payload.node, frame=buffered.frame),
                storage_batch_ctx=storage.begin_batch,
                decoded_audio=buffered.decoded_audio,
            )
    await processor.drain_background_writes(5.0)


async def _through_sidecar(uploads: list[bytes], audio_buffer: MultiSensorBuffer, _storage, tmp_path: Path) -> None:
    with running_rust_sidecar(tmp_path) as (port, _spool_dir):
        for upload in uploads:
            post_binary_ingest(port, upload)
            # The sidecar sorts a backlog by packet time; live uploads come one at a time.
            time.sleep(PAUSE_BETWEEN_UPLOADS_SECONDS)
        manifests = replay_dsp_event_manifests(port)
    consumer = IngestStreamConsumer(
        config=StreamConsumerConfig(sidecar_base_url="http://unused"),
        ingest_transport=_RecordingIngestTransport(),
        audio_buffer=audio_buffer,
    )
    for event_id, manifest in enumerate(manifests):
        await consumer._dispatch_sse_event(
            event_type="message", event_id=str(event_id), data_lines=[json.dumps(manifest)]
        )


def _environment_provider(now_ns: int) -> LiveEnvironmentProvider:
    provider = LiveEnvironmentProvider(fallback_temperature_c=20.0, fallback_humidity_fraction=0.5)
    nothing_measured = dict.fromkeys(
        ("temperature_c", "humidity_fraction", "pressure_pa", "wind_speed_mps", "wind_dir_deg", "solar_lux", "location_m")
    )
    provider.ingest_sample(node_id=NODE_ID, timestamp_ns=now_ns, **nothing_measured | {"temperature_c": 12.5})
    provider.ingest_sample(
        node_id="weather", timestamp_ns=now_ns - 1, **nothing_measured | {"wind_speed_mps": 3.5, "wind_dir_deg": 270.0}
    )
    return provider


@pytest.mark.parametrize(
    ("ingest_path", "send"), [("python", _through_python_ingest), ("rust_sidecar", _through_sidecar)]
)
async def test_a_capture_holds_what_an_offline_re_solve_needs(ingest_path, send, tmp_path, temp_storage) -> None:
    first_start_ns = time.time_ns() - 2 * 1_000_000_000
    end_ns = first_start_ns + 2 * FRAMES_PER_UPLOAD * FRAME_NS
    uploads = _uploads(first_start_ns)
    node = parse_binary_ingest_payload(uploads[0]).node
    await temp_storage.upsert_node(
        node.model_copy(update={"position_m": (0.0, 0.0, 0.0)}), last_seen_ns=first_start_ns, position_geo=SITE
    )
    await temp_storage.set_node_overrides(
        NODE_ID, NodeOverrides(orientation={"yaw_deg": 90.0, "pitch_deg": 0.0, "roll_deg": 0.0}, temperature_c=9.0)
    )
    audio_buffer = MultiSensorBuffer(max_duration_seconds=30.0)
    sensor_ids = [f"{NODE_ID}:ch{channel}" for channel in range(4)]
    capture_buffer = await audio_buffer.start_capture(
        "session-1", sensor_ids, max_duration_seconds=30.0, session_started_ns=first_start_ns
    )
    await send(uploads, audio_buffer, temp_storage, tmp_path)

    pipeline = CalibrationPipeline(
        storage=temp_storage,
        coordinate_frame=LocalCoordinateFrame(origin=SITE, mode="flat"),
        environment_provider=_environment_provider(time.time_ns()),
        artifact_dir=tmp_path / "artifacts",
    )

    async def operator_cluster_id(node_id: str) -> str | None:
        return "field-pair" if node_id == NODE_ID else None

    pipeline.set_operator_cluster_id_lookup(operator_cluster_id)
    record = _build_session(tmp_path, capture_buffer, {NODE_ID: sensor_ids}, first_start_ns, end_ns)
    await pipeline.run(record)
    manifest = json.loads(record.calibration_manifest_path.read_text())
    (entry,) = manifest["nodes"]

    timing = json.loads((record.work_dir / entry["frame_timing_file"]).read_text())
    assert timing["schema_version"] == 2
    not_in_holdover = (False, None, None)
    in_holdover = (True, HOLDOVER.age_ms, HOLDOVER.predicted_error_ns)
    assert [
        (
            frame["boot_session"],
            frame["boot_id"],
            frame["sequence"],
            frame["time_quality"],
            (frame["holdover_active"], frame["holdover_age_ms"], frame["predicted_clock_error_ns"]),
        )
        for frame in timing["frames"]
    ] == [
        ("boot-7", 1007, 1, "gps_locked", not_in_holdover),
        ("boot-7", 1007, 2, "gps_holdover", in_holdover),
        ("boot-7", 1007, 3, "gps_holdover", in_holdover),
        ("boot-8", 1008, 1, "gps_locked", not_in_holdover),
        ("boot-8", 1008, 2, "gps_locked", not_in_holdover),
        ("boot-8", 1008, 3, "gps_locked", not_in_holdover),
    ]
    assert [frame["start_time_ns"] for frame in timing["frames"]] == [
        first_start_ns + index * FRAME_NS for index in range(2 * FRAMES_PER_UPLOAD)
    ]
    assert [frame["sample_offset"] for frame in timing["frames"]] == [
        index * FRAME_SAMPLES for index in range(2 * FRAMES_PER_UPLOAD)
    ]
    assert all(frame["start_time_is_packet_time"] is True for frame in timing["frames"])

    assert not any(entry["audio_losses"].values())
    assert entry["position_std_gps_uere_m"] == 5.0
    assert entry["firmware"] == "tetra-fw 1.2.3"
    assert entry["cluster_id"] == "field-pair"
    assert entry["reported_position_fix"]["hdop"] == pytest.approx(HDOP)
    assert entry["reported_position_fix"]["satellites_used"] == 11
    assert entry["reported_position_fix"]["baked_heading_deg"] == pytest.approx(BAKED_HEADING_DEG)
    assert entry["reported_position_geo"]["lat"] == pytest.approx(SITE.lat)
    assert entry["reported_gps"]["signal"] == "fix_3d"
    assert (entry["position_source"], entry["position_std_m"]) == ("reported_gps", pytest.approx(HDOP * 5.0))
    assert np.allclose(entry["reported_sensor_offsets_m"], OFFSETS_M, atol=1e-6)
    # The baked heading only counts with ``reported_position_fix_enabled``, as in the live solves.
    assert np.allclose(entry["effective_sensor_offsets_m"], OFFSETS_M, atol=1e-6)
    assert entry["orientation_source"] == "operator_override"
    assert entry["environment"]["temperature_c"] == 12.5
    assert entry["temperature_override_c"] == 9.0
    processing = entry["audio_processing"]
    assert processing["ingest_path"] == ingest_path
    assert isinstance(processing["stages"], list)
    assert processing["inverted_channel_indices"] == []
    assert processing["changed_during_capture"] is False
    environment = manifest["environment"]
    assert (environment["wind_speed_mps"], environment["wind_dir_deg"], environment["wind_node_id"]) == (
        3.5,
        270.0,
        "weather",
    )


def _uploads_across_a_power_cut(first_start_ns: int) -> list[bytes]:
    """``boot_count`` is 1 before and after; the clock is on the build date until the last upload's second frame."""
    build_date_ns = first_start_ns - 40 * 24 * 3_600 * 1_000_000_000
    uptime_samples = 100 * FRAME_SAMPLES
    header = BinaryIngestNodeHeader(
        node_id=NODE_ID, node_type=NodeType.SIRITH_TETRA, sensor_offsets_m=OFFSETS_M, position_geo=SITE, boot_count=1
    )

    def upload(level: float, boot_id: int, first_sample_index: int, times_ns: list[int]) -> bytes:
        frames = [
            BinaryIngestFrame(
                channels_first_samples=np.full((4, FRAME_SAMPLES), level, dtype=np.float32),
                start_time_ns=time_ns,
                sample_rate_hz=SAMPLE_RATE_HZ,
                start_sample_index=first_sample_index + index * FRAME_SAMPLES,
                sequence=first_sample_index // FRAME_SAMPLES + index + 1,
                time_quality=TimeQuality.GPS_LOCKED if time_ns >= first_start_ns else TimeQuality.FREE_RUNNING,
                boot_id=boot_id,
            )
            for index, time_ns in enumerate(times_ns)
        ]
        return encode_binary_ingest_payload(header, frames, format_version=3)

    before = [first_start_ns + index * FRAME_NS for index in range(3)]
    after = [first_start_ns + index * FRAME_NS for index in range(6, 10)]
    return [
        upload(0.25, 11, uptime_samples, before),
        upload(0.5, 22, 0, [build_date_ns + index * FRAME_NS for index in range(3)]),
        upload(0.5, 22, 3 * FRAME_SAMPLES, [build_date_ns + 3 * FRAME_NS, *after[:2]]),
        upload(0.5, 22, 6 * FRAME_SAMPLES, after[2:]),
    ]


@pytest.mark.parametrize("send", [_through_python_ingest, _through_sidecar], ids=["python", "rust_sidecar"])
async def test_a_power_cut_during_a_capture_costs_only_the_packets_on_the_build_date(
    send, tmp_path, temp_storage
) -> None:
    first_start_ns = time.time_ns() - 2 * 1_000_000_000
    end_ns = first_start_ns + 10 * FRAME_NS
    audio_buffer = MultiSensorBuffer(max_duration_seconds=30.0)
    sensor_ids = [f"{NODE_ID}:ch{channel}" for channel in range(4)]
    capture_buffer = await audio_buffer.start_capture(
        "session-1", sensor_ids, max_duration_seconds=30.0, session_started_ns=first_start_ns
    )
    await send(_uploads_across_a_power_cut(first_start_ns), audio_buffer, temp_storage, tmp_path)
    pipeline = CalibrationPipeline(
        storage=temp_storage,
        coordinate_frame=LocalCoordinateFrame(origin=SITE, mode="flat"),
        environment_provider=_environment_provider(time.time_ns()),
        artifact_dir=tmp_path / "artifacts",
    )
    record = _build_session(tmp_path, capture_buffer, {NODE_ID: sensor_ids}, first_start_ns, end_ns)
    await pipeline.run(record)
    (entry,) = json.loads(record.calibration_manifest_path.read_text())["nodes"]
    timing = json.loads((record.work_dir / entry["frame_timing_file"]).read_text())
    assert [
        ((frame["start_time_ns"] - first_start_ns) // FRAME_NS, frame["sample_offset"] // FRAME_SAMPLES, frame["boot_id"])
        for frame in timing["frames"]
    ] == [(index, index, 11) for index in range(3)] + [(index, index, 22) for index in range(6, 10)]
    assert entry["audio_losses"]["samples_not_placed"] == 4 * FRAME_SAMPLES
