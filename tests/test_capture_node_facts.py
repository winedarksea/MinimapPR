"""Where a capture's per-packet timing and per-node facts come from, case by case."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.api.stream_consumer import IngestStreamConsumer, StreamConsumerConfig
from minimappr.calibration.frame_timing import (
    FrameTimingTableError,
    NodeFrameTimingTable,
    frame_timing_table_from_capture,
)
from minimappr.calibration.node_placement_record import calibration_node_placement_record
from minimappr.calibration.node_report_record import node_report_manifest_fields
from minimappr.calibration.pipeline import CalibrationPipeline
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.capture_audio_buffer import ChunkedCaptureSessionBuffer
from minimappr.core.captured_node_report import CapturedNodeReport, CaptureIngestPath
from minimappr.core.captured_packet_timing import CapturedFrameTiming, ReportedClockHoldover, reported_clock_holdover
from minimappr.core.cluster_registry import ClusterRegistry
from minimappr.core.environment import LiveEnvironmentProvider
from minimappr.core.node_boot_session import boot_count_from_boot_session, boot_session_from_node_metadata
from minimappr.core.reported_position_fix import ReportedPositionFixPolicy
from minimappr.core.capture_session import CaptureSessionManager
from minimappr.models import ClusterSpec, NodeSpec, NodeType, SyncGrade
from minimappr.runtime_bootstrap import (
    _CALIBRATION_PIPELINE_BY_CAPTURE_MANAGER,
    _give_calibration_pipeline_the_cluster_registry,
)
from minimappr.utils.audio import encode_pcm16le_b64
from tests.test_calibration_node_placement_record import IDENTITY_ORIENTATION, SITE_FRAME, _node_row
from tests.test_ingest_storage_lock_isolation import NODE_ID, _ingest, _processor, _RecordingStorage, _request
from tests.test_stream_consumer import _RecordingIngestTransport

SENSOR_ID = "node:ch0"
RATE_HZ = 1_000
START_NS = 1_764_000_000_000_000_000
SECOND_NS = 1_000_000_000
NEW_FIELDS = (
    "boot_session",
    "holdover_active",
    "holdover_age_ms",
    "predicted_clock_error_ns",
    "start_time_is_packet_time",
    "boot_id",
)
FIX_SECTION = {"latitude_deg": 45.0, "longitude_deg": -93.0, "hdop": 1.5, "baked_heading_deg": 90.0}
GPS_METADATA = {"gps": {"position_source": "gps", "signal": "fix_3d"}}


def _timing(**fields) -> CapturedFrameTiming:
    defaults = dict(sample_offset=0, sample_count=1_000, start_time_ns=START_NS, time_quality="gps_locked", sequence=1)
    return CapturedFrameTiming(**defaults | fields)


def _append(buffer: ChunkedCaptureSessionBuffer, start_ns: int, level: float, *timings, start_sample_index: int) -> None:
    buffer.append(
        sensor_id=SENSOR_ID,
        sample_rate_hz=RATE_HZ,
        start_time_ns=start_ns,
        samples=np.full(1_000, level, dtype=np.float32),
        start_sample_index=start_sample_index,
        packet_timings=timings,
    )


def test_a_redelivered_upload_replaces_only_the_packets_it_covers() -> None:
    buffer = ChunkedCaptureSessionBuffer([SENSOR_ID], max_duration_seconds=10.0)
    merged = [_timing(sample_offset=0, sample_count=400), _timing(sample_offset=400, sample_count=600, sequence=2)]
    _append(buffer, START_NS, 0.1, *merged, start_sample_index=0)
    _append(buffer, START_NS + SECOND_NS // 2, 0.2, _timing(sequence=9), start_sample_index=500)
    timings = buffer.frame_timings_in_range(SENSOR_ID, START_NS, START_NS + 2 * SECOND_NS)
    assert [(timing.sample_offset, timing.sample_count, timing.sequence) for timing in timings] == [
        (0, 400, 1),
        (400, 100, 2),
        (500, 1_000, 9),
    ]


def test_holdover_age_and_error_are_null_outside_holdover() -> None:
    def reported(**holdover) -> ReportedClockHoldover:
        return reported_clock_holdover({"clock_holdover": holdover})

    zeros = {"holdover_age_ms": 0, "predicted_error_ns": 0}
    assert reported(holdover_active=False, **zeros) == ReportedClockHoldover(active=False)
    assert reported(holdover_active=True, **zeros) == ReportedClockHoldover(True, 0, 0)
    assert reported(holdover_active=True) == ReportedClockHoldover(active=True)
    assert reported_clock_holdover(None) == reported_clock_holdover({}) == ReportedClockHoldover()


def test_boot_session_names_round_trip() -> None:
    assert boot_count_from_boot_session(boot_session_from_node_metadata({"boot_count": 7})) == 7
    assert boot_session_from_node_metadata({}) == ""
    assert boot_count_from_boot_session(None) is None


def test_schema_1_timing_loads_with_the_new_fields_null() -> None:
    frame = {"sample_offset": 0, "sample_count": 10, "start_time_ns": START_NS, "time_quality": None, "sequence": 3}
    payload = {"schema_version": 1, "node_id": "node", "sample_rate_hz": RATE_HZ, "frames": [frame]}
    (loaded,) = NodeFrameTimingTable.from_json_payload(payload).frames
    assert loaded.sequence == 3
    assert [getattr(loaded, name) for name in NEW_FIELDS] == [None] * len(NEW_FIELDS)
    with pytest.raises(FrameTimingTableError):
        NodeFrameTimingTable.from_json_payload(payload | {"schema_version": 3})


def test_schema_2_timing_round_trips_and_refuses_a_negative_age() -> None:
    timing = _timing(
        boot_session="boot-7",
        holdover_active=True,
        holdover_age_ms=34_000,
        predicted_clock_error_ns=85_000,
        start_time_is_packet_time=False,
        boot_id=0x12345678,
    )
    table = NodeFrameTimingTable("node", RATE_HZ, (timing,))
    payload = json.loads(json.dumps(table.to_json_payload()))
    assert payload["schema_version"] == 2
    assert NodeFrameTimingTable.from_json_payload(payload) == table
    payload["frames"][0]["holdover_age_ms"] = -1
    with pytest.raises(FrameTimingTableError):
        NodeFrameTimingTable.from_json_payload(payload)


async def _consume_raw_audio(packet_frames, *, capturing: bool = True) -> ChunkedCaptureSessionBuffer | None:
    audio_buffer = MultiSensorBuffer(max_duration_seconds=5.0)
    capture = (
        await audio_buffer.start_capture("session", [SENSOR_ID], max_duration_seconds=5.0) if capturing else None
    )
    consumer = IngestStreamConsumer(
        config=StreamConsumerConfig(sidecar_base_url="http://unused"),
        ingest_transport=_RecordingIngestTransport(),
        audio_buffer=audio_buffer,
    )
    manifest = {
        "manifest_type": "raw_audio_frame",
        "created_ns": START_NS,
        "node_context": {
            "toa_ns": START_NS,
            "time_quality": "gps_holdover",
            "node": {
                "id": "node",
                "node_type": "point",
                "position_m": [0.0, 0.0, 0.0],
                "sensor_offsets_m": [[0.0, 0.0, 0.0]],
                "capabilities": ["audio"],
                "metadata": {"boot_count": 7},
            },
        },
        "raw_audio_frame": {
            "stream_key": "node",
            "sample_rate_hz": RATE_HZ,
            "channel_count": 1,
            "sample_count": 1_000,
            "sample_format": "pcm16le",
            "start_time_ns": START_NS,
            "end_time_ns": START_NS + SECOND_NS,
            "start_sample_index": 0,
            "end_sample_index": 1_000,
            "packet_frames": packet_frames,
            "preprocess_stages": [{"type": "highpass", "cutoff_hz": 80.0}],
            "inverted_channel_indices": [0],
        },
        "raw_audio_bytes": encode_pcm16le_b64(np.full((1, 1_000), 0.25, dtype=np.float32)),
    }
    await consumer._dispatch_sse_event(event_type="message", event_id="1", data_lines=[json.dumps(manifest)])
    return capture


async def test_sidecar_audio_brings_its_packets_filters_and_polarity() -> None:
    packet = _timing(sample_count=1_000, time_quality=None, holdover_active=None, start_time_is_packet_time=False)
    fields = {name: value for name, value in packet._asdict().items() if name != "boot_session"}
    capture = await _consume_raw_audio([fields])
    captured = capture.frame_timings_in_range(SENSOR_ID, START_NS, START_NS + SECOND_NS)
    table = frame_timing_table_from_capture("node", RATE_HZ, captured, total_samples=1_000)
    assert table.frames == (packet._replace(boot_session="boot-7"),)
    processing = capture.node_report("node").audio_processing
    assert processing.ingest_path is CaptureIngestPath.RUST_SIDECAR
    assert processing.stages == ({"type": "highpass", "cutoff_hz": 80.0},)
    assert processing.inverted_channel_indices == (0,)


def _packet_frame(**changed) -> dict:
    fields = _timing(start_time_is_packet_time=True, boot_id=5, **changed)._asdict()
    del fields["boot_session"]
    return fields


@pytest.mark.parametrize(
    "packet_frames",
    [
        None,
        [{"sample_offset": 0}],
        ["not a mapping"],
        [_packet_frame(sample_offset="0")],
        [_packet_frame(start_time_ns=None)],
        [_packet_frame(start_time_ns=True)],
        [_packet_frame(sequence=1.5)],
        [_packet_frame(time_quality=3)],
        [_packet_frame(holdover_age_ms=-1)],
        [_packet_frame(sample_count=999)],
        [_packet_frame(sample_count=600), _packet_frame(sample_offset=500, sample_count=500)],
    ],
)
async def test_unreadable_packet_frames_do_not_cost_the_audio(packet_frames) -> None:
    capture = await _consume_raw_audio(packet_frames)
    samples, _rate_hz, _sync = capture.extract_range([SENSOR_ID], START_NS, START_NS + SECOND_NS)
    assert samples.mean() == pytest.approx(0.25, abs=1e-3)
    (timing,) = capture.frame_timings_in_range(SENSOR_ID, START_NS, START_NS + SECOND_NS)
    assert (timing.time_quality, timing.boot_session) == ("gps_holdover", None)
    frame_timing_table_from_capture("node", RATE_HZ, [timing], total_samples=1_000)


async def test_without_a_capture_no_packet_is_parsed(monkeypatch) -> None:
    def must_not_run(*_args, **_kwargs):
        raise AssertionError("parsed without a capture")

    monkeypatch.setattr("minimappr.api.stream_consumer.captured_frame_timings_from_sidecar", must_not_run)
    monkeypatch.setattr("minimappr.core.ingest.captured_frame_timing_from_packet", must_not_run)
    monkeypatch.setattr(CapturedNodeReport, "from_upload", must_not_run)
    await _consume_raw_audio([_packet_frame()], capturing=False)
    storage = _RecordingStorage()
    assert (await _ingest(_processor(storage), storage, _request(0))).response.accepted


async def test_a_failing_node_report_is_logged_and_the_stored_frame_still_accepted(monkeypatch, caplog) -> None:
    def broken(*_args, **_kwargs):
        raise RuntimeError("no stages today")

    storage = _RecordingStorage()
    processor = _processor(storage)
    await processor._buffer.start_capture("session", [f"{NODE_ID}:ch0"], max_duration_seconds=5.0)
    monkeypatch.setattr(processor._preprocessor_factory, "effective_stage_specs_for_node", broken)
    assert (await _ingest(processor, storage, _request(0))).response.accepted
    assert (await _ingest(processor, storage, _request(0))).response.duplicate
    assert "no stages today" in caplog.text


@pytest.mark.parametrize(
    ("row_fields", "source"),
    [
        ({"orientation": IDENTITY_ORIENTATION}, "default"),
        ({"orientation": IDENTITY_ORIENTATION, "overrides": {"orientation": IDENTITY_ORIENTATION}}, "operator_override"),
        ({"orientation": IDENTITY_ORIENTATION | {"yaw_deg": 30.0}}, "node_report"),
        ({"orientation": {}}, None),
    ],
)
def test_the_placement_record_says_where_the_orientation_came_from(row_fields, source) -> None:
    record = calibration_node_placement_record(_node_row(**row_fields), None, SITE_FRAME)
    assert record.manifest_fields()["orientation_source"] == source


@pytest.mark.parametrize(
    ("section", "position_std_m"),
    [
        (FIX_SECTION, 7.5),
        (FIX_SECTION | {"horizontal_accuracy_m": 12.0}, 12.0),
        (FIX_SECTION | {"hdop": None}, None),
        ({"latitude_deg": None, "longitude_deg": None, "hdop": 1.5}, None),
        (FIX_SECTION | {"has_fix": False}, None),  # contradicts its own position
        (None, None),
    ],
)
def test_a_gps_only_node_gets_its_accuracy_from_the_reported_fix(section, position_std_m) -> None:
    row = _node_row(metadata=GPS_METADATA)
    record = calibration_node_placement_record(row, None, SITE_FRAME, position_fix_section=section, gps_uere_m=5.0)
    assert (record.position_source, record.position_std_m) == ("reported_gps", position_std_m)
    assert record.manifest_fields()["position_std_gps_uere_m"] == (None if position_std_m is None else 5.0)


def test_the_range_error_defaults_to_the_policy_default() -> None:
    row = _node_row(metadata=GPS_METADATA)
    record = calibration_node_placement_record(row, None, SITE_FRAME, position_fix_section=FIX_SECTION)
    assert (record.position_std_m, record.position_std_gps_uere_m) == (7.5, 5.0)


def test_a_position_nobody_measured_gets_no_gps_accuracy() -> None:
    record = calibration_node_placement_record(_node_row(), None, SITE_FRAME, position_fix_section=FIX_SECTION)
    assert (record.position_source, record.position_std_m) == ("fallback_static", None)


def _report(stages=(), **metadata) -> CapturedNodeReport:
    node = NodeSpec(
        id="node",
        node_type=NodeType.POINT,
        position_m=(0.0, 0.0, 0.0),
        sensor_offsets_m=[(1.0, 0.0, 0.0)],
        metadata={"reported_position_fix": FIX_SECTION, "cluster_id": "declared", **metadata},
    )
    return CapturedNodeReport.from_upload(
        node, ingest_path=CaptureIngestPath.PYTHON, stages=stages, inverted_channel_indices=()
    )


@pytest.mark.parametrize(
    ("overrides", "policy_enabled", "effective_offset_m"),
    [
        ({}, True, (1.0, 0.0, 0.0)),
        ({"orientation": IDENTITY_ORIENTATION}, False, (1.0, 0.0, 0.0)),
        # Firmware baked x' = x cos - y sin, y' = x sin + y cos; 90 degrees back turns east to south.
        ({"orientation": IDENTITY_ORIENTATION}, True, (0.0, -1.0, 0.0)),
        ({"sensor_offsets_m": [[0.0, 0.0, 2.0]]}, True, (0.0, 0.0, 2.0)),
    ],
)
def test_effective_offsets_follow_the_live_solve(overrides, policy_enabled, effective_offset_m) -> None:
    fields = node_report_manifest_fields(
        {"overrides": overrides},
        _report(),
        operator_cluster_id=None,
        position_fix_policy=ReportedPositionFixPolicy(enabled=policy_enabled),
    )
    assert fields["reported_sensor_offsets_m"] == [[1.0, 0.0, 0.0]]
    (effective,) = fields["effective_sensor_offsets_m"]
    assert effective == pytest.approx(effective_offset_m, abs=1e-9)
    assert fields["cluster_id"] == "declared"


def test_without_a_report_every_reported_field_is_null() -> None:
    arguments = dict(operator_cluster_id=None, position_fix_policy=ReportedPositionFixPolicy())
    empty = node_report_manifest_fields(None, None, **arguments)
    assert set(empty) == set(node_report_manifest_fields(None, _report(), **arguments))
    assert set(empty.values()) == {None}


def test_a_filter_change_and_an_earlier_fix_survive_later_reports() -> None:
    capture = ChunkedCaptureSessionBuffer([SENSOR_ID], max_duration_seconds=1.0)
    capture.record_node_report(_report())
    later = _report(stages=[{"type": "highpass"}], reported_position_fix=None)
    capture.record_node_report(later)
    capture.record_node_report(later)
    report = capture.node_report("node")
    assert report.audio_processing_changed
    assert report.position_fix_section == FIX_SECTION


def test_a_stale_reading_is_no_reading() -> None:
    provider = LiveEnvironmentProvider(20.0, 0.5, max_reading_age_seconds=300.0)
    now_ns = time.time_ns()
    provider.bootstrap(
        [
            {"node_id": "old", "timestamp_ns": now_ns - 600 * SECOND_NS, "temperature_c": 1.0, "wind_speed_mps": 9.0},
            {"node_id": "new", "timestamp_ns": now_ns, "temperature_c": 2.0},
        ]
    )
    assert provider.latest_node_sample("old") is None
    assert provider.latest_node_sample("new").temperature_c == 2.0
    assert provider.latest_wind_sample() is None


def test_a_temperature_only_reading_does_not_hide_the_last_wind() -> None:
    provider = LiveEnvironmentProvider(20.0, 0.5, max_reading_age_seconds=300.0)
    now_ns = time.time_ns()
    wind = {"node_id": "node", "timestamp_ns": now_ns - SECOND_NS, "wind_speed_mps": 3.0, "wind_dir_deg": 90.0}
    provider.bootstrap([wind, {"node_id": "node", "timestamp_ns": now_ns, "temperature_c": 2.0}])
    sample = provider.latest_wind_sample()
    assert (sample.wind_speed_mps, sample.timestamp_ns) == (3.0, now_ns - SECOND_NS)
    assert provider.latest_node_sample("node").temperature_c == 2.0


async def test_the_pipeline_learns_operator_clusters_from_the_running_app(tmp_path) -> None:
    clusters = ClusterRegistry()
    await clusters.upsert(ClusterSpec(id="pair", member_node_ids=["node"], declared_sync_grade=SyncGrade.GPS_PPS))
    pipeline = CalibrationPipeline(
        storage=None, coordinate_frame=SITE_FRAME, environment_provider=None, artifact_dir=tmp_path, settings=Settings()
    )
    manager = CaptureSessionManager()
    _CALIBRATION_PIPELINE_BY_CAPTURE_MANAGER[manager] = pipeline
    app = SimpleNamespace(state=SimpleNamespace(capture_manager=manager, cluster_registry=clusters))
    _give_calibration_pipeline_the_cluster_registry(app)
    assert await pipeline._operator_cluster_id_lookup("node") == "pair"
    assert await pipeline._operator_cluster_id_lookup("stranger") is None
