"""A faint call on a node with one microphone clears the noise-floor-relative
trigger, so the absolute sensor energy bar must not drop it before the
classifier has heard it."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import numpy as np

from minimappr.models import IngestFrameRequest, NodeSpec, NodeType
from minimappr.utils.audio import encode_pcm16le_b64
from tests.test_wave2_integration_wiring import _fusion

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 1024
QUIET_NOISE_RMS = 3e-5
# ~15 dB over the floor, a third of the absolute sensor bar (trigger_rms x 0.45).
FAINT_CALL_RMS = 1.6e-4
FRAME_COUNT = 60
CALL_FRAMES = range(40, 45)
CLASSIFICATION_DEADLINE_SECONDS = 10.0

_POINT_NODE = NodeSpec(
    id="point-a", node_type=NodeType.POINT, position_m=(0.0, 0.0, 1.5), sensor_offsets_m=[(0.0, 0.0, 0.0)], capabilities=["audio"]
)


async def test_a_faint_call_on_a_lone_microphone_is_classified(tmp_path: Path) -> None:
    fusion, storage = await _fusion(tmp_path, trigger_noise_floor_relative_enabled=True, omni_scan_enabled=False)
    rng = np.random.default_rng(3)
    start_ns = time.time_ns()
    await fusion.start()
    try:
        for index in range(FRAME_COUNT):
            samples = rng.normal(0.0, QUIET_NOISE_RMS, FRAME_SAMPLES)
            if index in CALL_FRAMES:
                times = (np.arange(FRAME_SAMPLES) + index * FRAME_SAMPLES) / SAMPLE_RATE_HZ
                samples += FAINT_CALL_RMS * np.sqrt(2.0) * np.sin(2 * np.pi * 2400.0 * times)
            await fusion.ingest(
                IngestFrameRequest(
                    node=_POINT_NODE,
                    frame={
                        "start_time_ns": start_ns + index * FRAME_SAMPLES * 1_000_000_000 // SAMPLE_RATE_HZ,
                        "sample_rate_hz": SAMPLE_RATE_HZ,
                        "channels": 1,
                        "samples_b64": encode_pcm16le_b64(samples[None, :].astype(np.float32)),
                        "sequence": index,
                        "time_quality": "gps_locked",
                    },
                )
            )
        assert fusion._metrics.triggers_enqueued == 1
        deadline = time.monotonic() + CLASSIFICATION_DEADLINE_SECONDS
        while fusion._metrics.classification_stage_in == 0 and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert fusion._metrics.localization_drops_by_reason == {}
        assert fusion._metrics.classification_stage_in == 1
    finally:
        await fusion.stop()
        await storage.close()
