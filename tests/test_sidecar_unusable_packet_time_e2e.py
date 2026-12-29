"""An unusable packet time sent to the real sidecar reaches Python as a receipt time, as on the Python path."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from minimappr.api.stream_consumer import IngestStreamConsumer, StreamConsumerConfig
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.unusable_packet_time import LARGEST_STORABLE_TIME_NS
from minimappr.models import GeoPoint, NodeType, TimeQuality
from minimappr.sim.binary_ingest_encoder import (
    BinaryIngestFrame,
    BinaryIngestNodeHeader,
    encode_binary_ingest_payload,
)
from tests.rust_sidecar_e2e_helpers import post_binary_ingest, replay_dsp_event_manifests, running_rust_sidecar
from tests.test_ingest_unusable_packet_time import SECOND_NS, UNUSABLE_TIME_NS
from tests.test_stream_consumer import _RecordingIngestTransport

NODE_ID = "bad-clock-node"
SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 1_600
FRAME_NS = FRAME_SAMPLES * SECOND_NS // SAMPLE_RATE_HZ
FRAME_COUNT = 5


def _upload(sequence: int) -> bytes:
    samples = np.random.default_rng(sequence).normal(0.0, 0.1, size=(1, FRAME_SAMPLES)).astype(np.float32)
    header = BinaryIngestNodeHeader(
        node_id=NODE_ID,
        node_type=NodeType.POINT,
        sensor_offsets_m=[(0.0, 0.0, 0.0)],
        position_geo=GeoPoint(lat=45.0, lon=-93.0, alt_m=0.0),
    )
    frame = BinaryIngestFrame(
        channels_first_samples=samples,
        start_time_ns=UNUSABLE_TIME_NS + sequence * FRAME_NS,
        sample_rate_hz=SAMPLE_RATE_HZ,
        start_sample_index=sequence * FRAME_SAMPLES,
        sequence=sequence + 1,
        time_quality=TimeQuality.NTP_DISCIPLINED,
    )
    return encode_binary_ingest_payload(header, [frame], format_version=3)


def _times_ns(value: object, key: str = "") -> list[int]:
    if isinstance(value, dict):
        return [time_ns for name, item in value.items() for time_ns in _times_ns(item, name)]
    if isinstance(value, list):
        return [time_ns for item in value for time_ns in _times_ns(item, key)]
    return [value] if key.endswith("_ns") and isinstance(value, int) else []


async def test_sidecar_audio_with_an_unusable_packet_time_reaches_python_timed_by_receipt(tmp_path: Path) -> None:
    started_ns = time.time_ns()
    with running_rust_sidecar(tmp_path) as (port, _spool_dir):
        for sequence in range(FRAME_COUNT):
            post_binary_ingest(port, _upload(sequence))
            time.sleep(FRAME_NS / SECOND_NS)
        manifests = replay_dsp_event_manifests(port)
    finished_ns = time.time_ns()

    raw_frames = [manifest for manifest in manifests if manifest["manifest_type"] == "raw_audio_frame"]
    assert len(raw_frames) == FRAME_COUNT
    for manifest in manifests:
        assert max(_times_ns(manifest)) <= LARGEST_STORABLE_TIME_NS
        assert manifest["node_context"]["time_quality"] == TimeQuality.FREE_RUNNING.value

    audio_buffer = MultiSensorBuffer(max_duration_seconds=30.0)
    consumer = IngestStreamConsumer(
        config=StreamConsumerConfig(sidecar_base_url="http://unused"),
        ingest_transport=_RecordingIngestTransport(),
        audio_buffer=audio_buffer,
    )
    for event_id, manifest in enumerate(manifests):
        await consumer._dispatch_sse_event(
            event_type="message", event_id=str(event_id), data_lines=[json.dumps(manifest)]
        )
    buffer_end_ns = await audio_buffer.sensor_end_time_ns(f"{NODE_ID}:ch0")
    assert started_ns < buffer_end_ns < finished_ns
    last_sample_time_ns = consumer._latest_node_snapshots[NODE_ID].last_sample_time_ns
    assert started_ns - FRAME_NS <= last_sample_time_ns <= finished_ns
