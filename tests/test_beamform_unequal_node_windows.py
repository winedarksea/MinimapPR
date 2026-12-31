"""A node with less buffered history (reboot, re-anchor, pruning) must not
break the beamformed render, and its audio must stay on the packet timeline."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.beamforming import BandSplitDasRenderer
from minimappr.core.classification import ClassificationOrchestrator
from minimappr.core.fusion_node import FusionNode
from minimappr.core.fusion_stage_carriers import EventCandidate
from minimappr.models import TimeQuality

SAMPLE_RATE_HZ = 16_000
NANOSECONDS_PER_SECOND = 1_000_000_000
START_NS = 1_739_900_000 * NANOSECONDS_PER_SECOND
EVENT_NS = START_NS + 4 * NANOSECONDS_PER_SECOND
CLASSIFICATION_WINDOW_SECONDS = 3.0
# One sound heard by both nodes 0.25 s before the event time.
IMPULSE_NS = EVENT_NS - NANOSECONDS_PER_SECOND // 4
SENSOR_IDS = ["long_history", "rebooted"]


async def _append_node_audio(buffer: MultiSensorBuffer, sensor_id: str, *, start_ns: int, end_ns: int) -> None:
    samples = np.zeros((end_ns - start_ns) * SAMPLE_RATE_HZ // NANOSECONDS_PER_SECOND, dtype=np.float32)
    if start_ns <= IMPULSE_NS < end_ns:
        samples[(IMPULSE_NS - start_ns) * SAMPLE_RATE_HZ // NANOSECONDS_PER_SECOND] = 1.0
    await buffer.append(sensor_id, SAMPLE_RATE_HZ, start_ns, samples)


async def _buffer_with_one_short_node() -> MultiSensorBuffer:
    buffer = MultiSensorBuffer(max_duration_seconds=10.0)
    end_ns = EVENT_NS + NANOSECONDS_PER_SECOND
    await _append_node_audio(buffer, "long_history", start_ns=START_NS, end_ns=end_ns)
    await _append_node_audio(buffer, "rebooted", start_ns=EVENT_NS - NANOSECONDS_PER_SECOND, end_ns=end_ns)
    return buffer


def _beamform(windows: dict[str, np.ndarray]) -> np.ndarray:
    # Co-located sensors: no steering delay, so aligned impulses add in place.
    positions = {sensor_id: np.zeros(3) for sensor_id in SENSOR_IDS}
    return BandSplitDasRenderer(alias_cutoff_hz=4_000.0).beamform(positions, windows, SAMPLE_RATE_HZ, (10.0, 0.0, 0.0))


async def _classification_windows(
    buffer: MultiSensorBuffer, fallback_windows: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    fusion = SimpleNamespace(
        buffer=buffer,
        localization_config=SimpleNamespace(
            classification_window_seconds=CLASSIFICATION_WINDOW_SECONDS, localization_window_seconds=0.1
        ),
    )
    candidate = EventCandidate(
        id="event",
        source_node_id="node",
        event_time_ns=EVENT_NS,
        sample_rate_hz=SAMPLE_RATE_HZ,
        source_type="trigger",
        time_quality=TimeQuality.GPS_LOCKED,
        source_observation_ids=[],
    )
    return await FusionNode._classification_windows_for_event(
        fusion, candidate=candidate, selected_sensor_ids=SENSOR_IDS, fallback_windows=fallback_windows
    )


@pytest.mark.asyncio
async def test_short_node_window_beamforms_on_the_common_timeline() -> None:
    buffer = await _buffer_with_one_short_node()

    windows = await _classification_windows(buffer, fallback_windows={})
    rendered = _beamform(windows)

    expected_size = int(CLASSIFICATION_WINDOW_SECONDS * SAMPLE_RATE_HZ)
    assert rendered.size == expected_size
    impulse_index = expected_size - (EVENT_NS - IMPULSE_NS) * SAMPLE_RATE_HZ // NANOSECONDS_PER_SECOND
    for sensor_id in SENSOR_IDS:
        assert int(np.argmax(windows[sensor_id])) == impulse_index
    assert int(np.argmax(rendered)) == impulse_index


@pytest.mark.asyncio
async def test_zero_filled_window_start_counts_as_missing() -> None:
    buffer = await _buffer_with_one_short_node()
    read = dict(
        sensor_ids=SENSOR_IDS,
        end_time_ns=EVENT_NS,
        window_seconds=CLASSIFICATION_WINDOW_SECONDS,
        sample_rate_hz=SAMPLE_RATE_HZ,
    )

    windows_with_coverage = await buffer.get_synchronized_window_ending_at_with_coverage(**read)
    stats = await buffer.get_synchronized_window_ending_at_coverage_stats(**read)

    samples, coverage = windows_with_coverage["rebooted"]
    assert samples.size == coverage.size == windows_with_coverage["long_history"][0].size
    assert np.count_nonzero(coverage) == SAMPLE_RATE_HZ
    assert stats["rebooted"].missing_samples == 2 * SAMPLE_RATE_HZ
    assert stats["long_history"].missing_samples == 0


@pytest.mark.asyncio
async def test_sensor_without_a_trailing_window_is_not_mixed_in_with_its_short_window() -> None:
    buffer = MultiSensorBuffer(max_duration_seconds=10.0)
    end_ns = EVENT_NS + NANOSECONDS_PER_SECOND
    await _append_node_audio(buffer, "long_history", start_ns=START_NS, end_ns=end_ns)
    # Rebooted after the event: nothing buffered ends at the event time.
    await _append_node_audio(buffer, "rebooted", start_ns=EVENT_NS + NANOSECONDS_PER_SECOND // 2, end_ns=end_ns)
    fallback_windows = {sensor_id: np.zeros(1_600, dtype=np.float32) for sensor_id in SENSOR_IDS}

    windows = await _classification_windows(buffer, fallback_windows)

    assert list(windows) == ["long_history"]
    assert _beamform(windows).size == int(CLASSIFICATION_WINDOW_SECONDS * SAMPLE_RATE_HZ)


@pytest.mark.asyncio
async def test_one_remaining_window_is_not_classified_as_a_beamformed_render() -> None:
    orchestrator = SimpleNamespace(_beamformer=BandSplitDasRenderer(), _beamformed_min_sensors=2)
    orchestrator._should_attempt_beamformed_classification = (
        lambda **kwargs: ClassificationOrchestrator._should_attempt_beamformed_classification(orchestrator, **kwargs)
    )

    attempt = await ClassificationOrchestrator._classify_beamformed_candidate_if_eligible(
        orchestrator,
        capability_tier="2d",
        sample_rate_hz=SAMPLE_RATE_HZ,
        selected_sensor_ids=SENSOR_IDS,
        selected_positions={sensor_id: np.zeros(3) for sensor_id in SENSOR_IDS},
        selected_windows={"long_history": np.zeros(1_600, dtype=np.float32)},
        localization_position_m=(10.0, 0.0, 0.0),
    )

    assert attempt.candidate is None
    assert attempt.error is None
