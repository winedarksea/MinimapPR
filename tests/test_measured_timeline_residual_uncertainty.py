"""Plan 4G: the buffer's measured timeline residual widens a node's timing
uncertainty on the Python path, as the sidecar's ``NodeClockAssessment`` does."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.pair_timing_uncertainty import (
    ClockUncertaintyPolicy,
    NodeClockEvidence,
    node_clock_evidence_from_frame,
    node_timing_uncertainty_seconds,
)
from minimappr.core.timeline_discipline import TimelineDisciplinePolicy
from minimappr.models import TimeQuality

DEFAULT_POLICY = ClockUncertaintyPolicy.from_settings(Settings())
START_NS = 1_764_000_000_000_000_000
RATE_HZ = 16_000
FRAME_SAMPLES = 512
FRAME_NS = 32_000_000


def test_a_gps_node_sawing_on_its_timeline_is_not_trusted_to_a_microsecond() -> None:
    claimed = NodeClockEvidence(TimeQuality.GPS_LOCKED.value)
    measured = NodeClockEvidence(TimeQuality.GPS_LOCKED.value, measured_timeline_residual_seconds=-4.2e-3)
    settled = NodeClockEvidence(TimeQuality.GPS_LOCKED.value, measured_timeline_residual_seconds=3.0e-7)
    assert node_timing_uncertainty_seconds(claimed, DEFAULT_POLICY) == pytest.approx(1.0e-6)
    assert node_timing_uncertainty_seconds(measured, DEFAULT_POLICY) == pytest.approx(4.2e-3)
    assert node_timing_uncertainty_seconds(settled, DEFAULT_POLICY) == pytest.approx(1.0e-6)


def test_evidence_from_frame_carries_the_measurement() -> None:
    evidence = node_clock_evidence_from_frame(TimeQuality.NTP_DISCIPLINED, None, 0.004)
    assert evidence.measured_timeline_residual_seconds == 0.004
    assert node_clock_evidence_from_frame(TimeQuality.NTP_DISCIPLINED, None).measured_timeline_residual_seconds is None


@pytest.mark.asyncio
async def test_multi_sensor_buffer_reports_the_windowed_residual() -> None:
    buffer = MultiSensorBuffer(4.0, TimelineDisciplinePolicy.from_settings(Settings()))
    assert await buffer.sensor_timeline_residual_seconds("node:ch0") is None
    # Every frame after the anchor stamped 1.5 ms late: under the 2 ms step
    # threshold and the 5 ms slew threshold, so it stays measured as is.
    for frame in range(20):
        start = frame * FRAME_SAMPLES
        await buffer.append(
            "node:ch0",
            RATE_HZ,
            START_NS + frame * FRAME_NS + (1_500_000 if frame else 0),
            np.zeros(FRAME_SAMPLES, dtype=np.float32),
            start_sample_index=start,
            end_sample_index=start + FRAME_SAMPLES,
        )
    assert await buffer.sensor_timeline_residual_seconds("node:ch0") == pytest.approx(1.5e-3)
    # Receipt-time audio carries no clock evidence.
    await buffer.append(
        "node:ch0",
        RATE_HZ,
        START_NS + 20 * FRAME_NS,
        np.zeros(FRAME_SAMPLES, dtype=np.float32),
        start_sample_index=20 * FRAME_SAMPLES,
        end_sample_index=21 * FRAME_SAMPLES,
        timeline_on_packet_time=False,
    )
    assert await buffer.sensor_timeline_residual_seconds("node:ch0") is None
