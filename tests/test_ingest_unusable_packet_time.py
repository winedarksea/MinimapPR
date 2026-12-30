"""A packet time the database cannot hold is no time at all: the frame is timed by its receipt."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.timeline_discipline import TimelineDisciplinePolicy
from minimappr.models import TimeQuality
from tests.clock_trust_parity_cases import BASE_SETTINGS
from tests.test_ingest_storage_lock_isolation import (
    FRAME_SAMPLES,
    NODE_ID,
    SAMPLE_RATE_HZ,
    SETTLE_SECONDS,
    _ingest,
    _processor,
    _request,
)

pytestmark = pytest.mark.parity

# Sent by sirith-tetra-6b9b, which called its clock NTP-disciplined.
UNUSABLE_TIME_NS = 18_385_255_305_990_712_087
SECOND_NS = 1_000_000_000


class _ObservedFrames:
    def __init__(self) -> None:
        self.frames = []

    def observe(self, frame) -> None:
        self.frames.append(frame)


def _unusable_request(sequence: int):
    request = _request(sequence, temperature_c=20.0, start_time_ns=UNUSABLE_TIME_NS + sequence * 16_000_000)
    frame = request.frame.model_dump(exclude={"utc_start_ns", "utc_end_ns", "toa_ns"}) | {
        "time_quality": TimeQuality.NTP_DISCIPLINED,
        "start_sample_index": sequence * FRAME_SAMPLES,
        "samples_per_channel": FRAME_SAMPLES,
        "end_sample_index": (sequence + 1) * FRAME_SAMPLES,
    }
    return type(request).model_validate({"node": request.node, "frame": frame})


async def test_audio_with_an_unusable_packet_time_is_kept_and_timed_by_receipt(temp_storage, caplog) -> None:
    recorder = _ObservedFrames()
    processor = _processor(temp_storage, audio_outage_recorder=recorder)
    started_ns = time.time_ns()
    with caplog.at_level(logging.WARNING):
        for sequence in range(5):
            result = await _ingest(processor, temp_storage, _unusable_request(sequence))
            assert result.response.accepted and not result.response.duplicate
            assert not result.triggered
    finished_ns = time.time_ns()

    buffer_end_ns = await processor._buffer.sensor_end_time_ns(f"{NODE_ID}:ch0")
    assert started_ns - SECOND_NS < buffer_end_ns < finished_ns + SECOND_NS
    frame_ns = FRAME_SAMPLES * SECOND_NS // SAMPLE_RATE_HZ
    for frame in recorder.frames:
        assert started_ns - frame_ns <= frame.capture_start_ns < frame.capture_end_ns <= finished_ns
    assert await processor.drain_background_writes(SETTLE_SECONDS)
    (environment_row,) = await temp_storage.list_environment()
    assert started_ns - frame_ns <= environment_row["timestamp_ns"] <= finished_ns
    # Receipt time is good enough to hear and store it, not to compare it with another node's.
    assert f"{NODE_ID}:ch0" in await processor._registry.cross_node_untrusted_sensor_ids()
    assert processor._registry.latest_clock_quality.get(NODE_ID) is TimeQuality.FREE_RUNNING
    assert len([record for record in caplog.records if "unusable packet time" in record.getMessage()]) == 1


async def test_a_retransmit_with_an_unusable_packet_time_is_still_a_duplicate(temp_storage) -> None:
    processor = _processor(temp_storage)
    request = _request(0, start_time_ns=UNUSABLE_TIME_NS)
    assert request.frame.start_sample_index is None
    assert not (await _ingest(processor, temp_storage, request)).response.duplicate
    assert (await _ingest(processor, temp_storage, request)).response.duplicate


async def test_a_usable_packet_time_is_left_alone(temp_storage) -> None:
    recorder = _ObservedFrames()
    processor = _processor(temp_storage, audio_outage_recorder=recorder)
    request = _request(0)
    await _ingest(processor, temp_storage, request)
    assert recorder.frames[0].capture_start_ns == request.frame.start_time_ns
    assert await processor._buffer.sensor_end_time_ns(f"{NODE_ID}:ch0") == pytest.approx(
        request.frame.start_time_ns + FRAME_SAMPLES * SECOND_NS // SAMPLE_RATE_HZ, abs=1_000
    )


async def test_environment_samples_go_on_once_the_clock_is_right_again(temp_storage) -> None:
    # They are saved once per interval of the node's own time, so one far ahead would end them.
    processor = _processor(temp_storage)
    await _ingest(processor, temp_storage, _unusable_request(0))
    assert await processor.drain_background_writes(SETTLE_SECONDS)
    in_an_hour_ns = time.time_ns() + 3600 * SECOND_NS
    await _ingest(processor, temp_storage, _request(1, temperature_c=21.0, start_time_ns=in_an_hour_ns))
    assert await processor.drain_background_writes(SETTLE_SECONDS)
    assert len(await temp_storage.list_environment()) == 2


@pytest.mark.parametrize("receipt_delay_ns", [4_000_000, 50_000_000])
async def test_the_first_usable_packet_time_moves_a_receipt_placed_buffer_onto_it(receipt_delay_ns: int) -> None:
    # Cross-node TDOA is packet time only; a delay under the residual limit would pass unnoticed.
    policy = TimelineDisciplinePolicy.from_settings(SimpleNamespace(**BASE_SETTINGS))
    audio_buffer = MultiSensorBuffer(max_duration_seconds=10.0, timeline_discipline_policy=policy)
    frame_ns = FRAME_SAMPLES * SECOND_NS // SAMPLE_RATE_HZ
    first_usable_sequence = 5
    for sequence in range(first_usable_sequence + 1):
        clock_is_right = sequence == first_usable_sequence
        capture_ns = 1_764_000_000 * SECOND_NS + sequence * frame_ns
        await audio_buffer.append(
            sensor_id="node:ch0",
            sample_rate_hz=SAMPLE_RATE_HZ,
            start_time_ns=capture_ns if clock_is_right else capture_ns + receipt_delay_ns,
            samples=np.zeros(FRAME_SAMPLES, dtype=np.float32),
            start_sample_index=sequence * FRAME_SAMPLES,
            timeline_on_packet_time=clock_is_right,
        )
    assert await audio_buffer.sensor_end_time_ns("node:ch0") == capture_ns + frame_ns
