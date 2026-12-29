"""What one firmware upload costs the server's Python side, with and without a capture running.

Run on two trees to compare them (``PYTHONPATH=<tree>``); prints CPU microseconds
per 200 ms upload of a 4-channel 48 kHz node (10 packets), best of the repeats.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from contextlib import asynccontextmanager

import numpy as np

from minimappr.api.stream_consumer import IngestStreamConsumer, StreamConsumerConfig
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.ingest import IngestProcessor
from minimappr.core.live_ingest_state import LiveIngestState
from minimappr.core.node_registry import NodeRegistry
from minimappr.audio_processing.chain import NodePreprocessorFactory
from minimappr.models import GeoPoint, IngestFrameRequest, NodeSpec, NodeType
from minimappr.utils.audio import encode_pcm16le_b64

CHANNELS = 4
SAMPLE_RATE_HZ = 48_000
PACKET_SAMPLES = 960
PACKETS_PER_UPLOAD = 10
PACKET_NS = 20_000_000
UPLOADS_PER_REPEAT = 100
REPEATS = 9
CAPTURE_SECONDS = 60.0
NODE = NodeSpec(
    id="bench",
    node_type=NodeType.SIRITH_TETRA,
    position_m=(0.0, 0.0, 0.0),
    sensor_offsets_m=[(0.01 * index, 0.0, 0.0) for index in range(CHANNELS)],
    capabilities=["audio"],
    metadata={"boot_count": 7, "firmware": "bench"},
)


class _NoTransport:
    def __getattr__(self, _name):
        async def deliver(*_args, **_kwargs):
            return None

        return deliver


class _NoStorage:
    @asynccontextmanager
    async def begin_batch(self):
        yield

    async def upsert_node(self, **_kwargs) -> None:
        return None


def _packet_frame(first_ns: int, index: int) -> dict:
    return {
        "sample_offset": index * PACKET_SAMPLES,
        "sample_count": PACKET_SAMPLES,
        "start_time_ns": first_ns + index * PACKET_NS,
        "start_time_is_packet_time": True,
        "time_quality": "gps_holdover",
        "sequence": index,
        "holdover_active": True,
        "holdover_age_ms": 34_000,
        "predicted_clock_error_ns": 85_000,
        "boot_id": 7,
    }


def _sidecar_events(first_ns: int, encoded_audio: str) -> list[str]:
    upload_samples = PACKET_SAMPLES * PACKETS_PER_UPLOAD
    events = []
    for upload in range(UPLOADS_PER_REPEAT):
        start_ns = first_ns + upload * PACKETS_PER_UPLOAD * PACKET_NS
        events.append(
            json.dumps(
                {
                    "manifest_type": "raw_audio_frame",
                    "created_ns": start_ns,
                    "node_context": {
                        "toa_ns": start_ns,
                        "time_quality": "gps_holdover",
                        "node": NODE.model_dump(mode="json"),
                    },
                    "raw_audio_frame": {
                        "stream_key": NODE.id,
                        "sample_rate_hz": SAMPLE_RATE_HZ,
                        "channel_count": CHANNELS,
                        "sample_count": upload_samples,
                        "sample_format": "pcm16le",
                        "start_time_ns": start_ns,
                        "end_time_ns": start_ns + PACKETS_PER_UPLOAD * PACKET_NS,
                        "start_sample_index": upload * upload_samples,
                        "end_sample_index": (upload + 1) * upload_samples,
                        "packet_frames": [_packet_frame(start_ns, index) for index in range(PACKETS_PER_UPLOAD)],
                        "preprocess_stages": [{"type": "highpass", "cutoff_hz": 80.0}],
                        "inverted_channel_indices": [],
                    },
                    "raw_audio_bytes": encoded_audio,
                }
            )
        )
    return events


async def _buffer(capturing: bool) -> MultiSensorBuffer:
    audio_buffer = MultiSensorBuffer(max_duration_seconds=10.0)
    if capturing:
        sensor_ids = [f"{NODE.id}:ch{index}" for index in range(CHANNELS)]
        await audio_buffer.start_capture("bench", sensor_ids, max_duration_seconds=CAPTURE_SECONDS)
    return audio_buffer


async def _sidecar_path_us(capturing: bool, events: list[str]) -> float:
    consumer = IngestStreamConsumer(
        config=StreamConsumerConfig(sidecar_base_url="http://unused"),
        ingest_transport=_NoTransport(),
        audio_buffer=await _buffer(capturing),
    )
    started = time.process_time()
    for event_id, event in enumerate(events):
        await consumer._dispatch_sse_event(event_type="message", event_id=str(event_id), data_lines=[event])
    return (time.process_time() - started) / UPLOADS_PER_REPEAT * 1e6


async def _python_path_us(capturing: bool, first_ns: int, audio: np.ndarray, encoded_audio: str) -> float:
    settings = Settings()
    storage = _NoStorage()
    processor = IngestProcessor(
        localization_config=settings.localization_config(),
        fusion_config=settings.fusion_config(),
        registry=NodeRegistry(),
        buffer=await _buffer(capturing),
        storage=storage,
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=45.0, lon=-93.0, alt_m=0.0), mode="flat"),
        preprocessor_factory=NodePreprocessorFactory(settings),
        live_ingest_state=LiveIngestState(node_liveness_persistence_interval_seconds=3600.0),
        persist_observations_on_ingest=False,
    )
    requests = [
        IngestFrameRequest(
            node=NODE,
            frame={
                "start_time_ns": first_ns + index * PACKET_NS,
                "sample_rate_hz": SAMPLE_RATE_HZ,
                "channels": CHANNELS,
                "encoding": "pcm16le",
                "samples_b64": encoded_audio,
                "sequence": index,
                "start_sample_index": index * PACKET_SAMPLES,
                "samples_per_channel": PACKET_SAMPLES,
                "end_sample_index": (index + 1) * PACKET_SAMPLES,
                "time_quality": "gps_locked",
            },
        )
        for index in range(UPLOADS_PER_REPEAT)
    ]
    started = time.process_time()
    for request in requests:
        await processor.process_frame(request, storage_batch_ctx=storage.begin_batch, decoded_audio=audio)
    return (time.process_time() - started) / UPLOADS_PER_REPEAT * PACKETS_PER_UPLOAD * 1e6


async def main() -> None:
    first_ns = time.time_ns()
    random = np.random.default_rng(0)
    packet_audio = random.normal(0.0, 0.01, size=(CHANNELS, PACKET_SAMPLES)).astype(np.float32)
    upload_audio = random.normal(0.0, 0.01, size=(CHANNELS, PACKET_SAMPLES * PACKETS_PER_UPLOAD)).astype(np.float32)
    events = _sidecar_events(first_ns, encode_pcm16le_b64(upload_audio))
    encoded_packet = encode_pcm16le_b64(packet_audio)
    for capturing in (False, True):
        sidecar_us = [await _sidecar_path_us(capturing, events) for _ in range(REPEATS)]
        python_us = [await _python_path_us(capturing, first_ns, packet_audio, encoded_packet) for _ in range(REPEATS)]
        for name, values in (("sidecar path", sidecar_us), ("python path", python_us)):
            print(
                f"{name:12s} capture={'on ' if capturing else 'off'} "
                f"best {min(values):8.0f} us/upload, median {statistics.median(values):8.0f}"
            )


if __name__ == "__main__":
    asyncio.run(main())
