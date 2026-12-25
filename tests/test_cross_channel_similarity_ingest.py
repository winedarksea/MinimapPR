"""A direct-ingest frame loud enough to trigger must also be the same sound on
the node's microphones: self-noise and rain clicks are independent per
microphone, a real sound reaches all of them."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from minimappr.core.fusion_node import FusionNode
from minimappr.models import IngestFrameRequest, NodeSpec, NodeType
from minimappr.utils.audio import encode_pcm16le_b64
from tests.test_wave2_integration_wiring import (
    QUIET_NOISE_RMS,
    SAMPLE_RATE_HZ,
    START_TIME_NS,
    _fusion,
    _ingest,
    _noise,
)

# ~2.6 s of 64 ms frames: past the relative floor's 1 s warm-up.
QUIET_FRAMES = 40
LOUD_GAIN = 20.0
CHIP_SAMPLES = 192  # 12 ms
SMALL_TETRA_OFFSETS_M = [(0.03, 0.0, 0.0), (-0.03, 0.0, 0.0), (0.0, 0.03, 0.0), (0.0, 0.0, 0.03)]
WIDE_TETRA_OFFSETS_M = [(3.0, 0.0, 0.0), (-3.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 3.0)]


def _node(node_id: str, offsets_m: list[tuple[float, float, float]]) -> NodeSpec:
    return NodeSpec(
        id=node_id,
        node_type=NodeType.ARRAY,
        position_m=(0.0, 0.0, 1.5),
        sensor_offsets_m=offsets_m,
        capabilities=["audio"],
        metadata={"boot_count": 1},
    )


def _chip(rms: float) -> np.ndarray:
    return rms * np.sqrt(2.0) * np.sin(2.0 * np.pi * 2600.0 * np.arange(CHIP_SAMPLES) / SAMPLE_RATE_HZ)


async def _triggers(
    fusion: FusionNode, node: NodeSpec, audio: np.ndarray, frame_samples: int, *, reboot_at_frame: int | None = None
) -> list[int]:
    """Sends ``audio`` in frames; the indices of the frames that triggered."""
    triggered = []
    for frame_index in range(audio.shape[1] // frame_samples):
        first_sample = frame_index * frame_samples
        if frame_index == reboot_at_frame:
            node = node.model_copy(update={"metadata": {"boot_count": 2}})
        response = await fusion.ingest(
            IngestFrameRequest(
                node=node,
                frame={
                    "start_time_ns": START_TIME_NS + first_sample * 1_000_000_000 // SAMPLE_RATE_HZ,
                    "sample_rate_hz": SAMPLE_RATE_HZ,
                    "channels": audio.shape[0],
                    "encoding": "pcm16le",
                    "samples_b64": encode_pcm16le_b64(
                        audio[:, first_sample : first_sample + frame_samples].astype(np.float32)
                    ),
                    "sequence": frame_index,
                    "time_quality": "gps_locked",
                },
            )
        )
        if response.triggered:
            triggered.append(frame_index)
    return triggered


@pytest.mark.parametrize(
    ("trigger_rms", "relative_enabled"), [(1.0, True), (0.01, False)], ids=["relative_trigger", "absolute_trigger"]
)
async def test_independent_noise_on_every_microphone_does_not_trigger_and_a_shared_sound_does(
    tmp_path: Path, trigger_rms: float, relative_enabled: bool
) -> None:
    fusion, storage = await _fusion(
        tmp_path,
        trigger_noise_floor_relative_enabled=relative_enabled,
        trigger_noise_floor_median_channel_level_enabled=True,
        trigger_cross_channel_similarity_enabled=True,
        trigger_rms=trigger_rms,
    )
    try:
        for frame_index in range(QUIET_FRAMES):
            await _ingest(fusion, frame_index, _noise(frame_index, QUIET_NOISE_RMS))
        independent = _noise(QUIET_FRAMES, LOUD_GAIN * QUIET_NOISE_RMS)
        assert (await _ingest(fusion, QUIET_FRAMES, independent)).triggered is False
        rejections = fusion._ingest_processor.trigger_funnel_snapshot()["trigger_rejections_by_reason"]
        assert rejections["different_sounds"] == 1
        # The rejected frame started no cooldown: the next one may trigger at once.
        shared = _noise(QUIET_FRAMES + 1, QUIET_NOISE_RMS)
        shared += LOUD_GAIN * QUIET_NOISE_RMS * np.random.default_rng(7).standard_normal(shared.shape[1])
        assert (await _ingest(fusion, QUIET_FRAMES + 1, shared.astype(np.float32))).triggered is True
    finally:
        await storage.close()


WIDE_FRAME_SAMPLES = 1792  # 112 ms, one sidecar upload
WIDE_LOUD_FRAME = 20


def _chip_crossing_a_wide_array() -> np.ndarray:
    """The first microphone hears the whole chip at the end of
    ``WIDE_LOUD_FRAME``, the others a weaker one in the next frame, which is
    not loud itself."""
    first_arrival = (WIDE_LOUD_FRAME + 1) * WIDE_FRAME_SAMPLES - CHIP_SAMPLES - 8
    audio = QUIET_NOISE_RMS * np.random.default_rng(3).standard_normal((4, (WIDE_LOUD_FRAME + 4) * WIDE_FRAME_SAMPLES))
    for channel, (delay, gain) in enumerate([(0, 60.0), (232, 20.0), (250, 20.0), (270, 20.0)]):
        start = first_arrival + delay
        audio[channel, start : start + CHIP_SAMPLES] += _chip(gain * QUIET_NOISE_RMS)
    return audio


async def test_a_reboot_drops_the_loud_frame_held_for_a_wide_array(tmp_path: Path) -> None:
    fusion, storage = await _fusion(
        tmp_path, trigger_cross_channel_similarity_enabled=True, trigger_rms=10.0 * QUIET_NOISE_RMS
    )
    try:
        node, audio = _node("wide", WIDE_TETRA_OFFSETS_M), _chip_crossing_a_wide_array()
        reboot_at_frame = WIDE_LOUD_FRAME + 1
        assert await _triggers(fusion, node, audio, WIDE_FRAME_SAMPLES, reboot_at_frame=reboot_at_frame) == []
    finally:
        await storage.close()


async def test_one_very_loud_faulty_microphone_does_not_switch_the_check_off(tmp_path: Path) -> None:
    fusion, storage = await _fusion(tmp_path, trigger_cross_channel_similarity_enabled=True, trigger_rms=0.01)
    try:
        audio = 1.0e-4 * np.random.default_rng(1).standard_normal((4, 30 * 1024))
        audio[0] = 0.3 * np.random.default_rng(2).standard_normal(audio.shape[1])
        assert await _triggers(fusion, _node("faulty", SMALL_TETRA_OFFSETS_M), audio, 1024) == []
    finally:
        await storage.close()


async def test_one_live_microphone_alone_is_no_agreement_on_a_node_with_more(tmp_path: Path) -> None:
    fusion, storage = await _fusion(tmp_path, trigger_cross_channel_similarity_enabled=True, trigger_rms=0.01)
    try:
        audio = np.zeros((4, 10 * 1024))
        audio[0] = 0.3 * np.random.default_rng(2).standard_normal(audio.shape[1])
        assert await _triggers(fusion, _node("lone", SMALL_TETRA_OFFSETS_M), audio, 1024) == []
        rejections = fusion._ingest_processor.trigger_funnel_snapshot()["trigger_rejections_by_reason"]
        # Its own reason: an operator must tell a broken node from rejected noise.
        assert rejections == {"fewer_than_two_live_microphones": 10}
    finally:
        await storage.close()


@pytest.mark.parametrize("frame_seconds", [0.08, 0.32, 1.0])
async def test_a_short_faint_chip_passes_whatever_the_length_of_the_upload_it_came_in(
    tmp_path: Path, frame_seconds: float
) -> None:
    """The absolute gate is held open, so only the similarity decides."""
    fusion, storage = await _fusion(
        tmp_path, trigger_cross_channel_similarity_enabled=True, trigger_rms=1.0e-6, trigger_cooldown_seconds=0.01
    )
    try:
        frame_samples = int(frame_seconds * SAMPLE_RATE_HZ)
        frame_count = 20
        audio = QUIET_NOISE_RMS * np.random.default_rng(5).standard_normal((4, frame_count * frame_samples))
        chip_frames = list(range(1, frame_count, 2))
        for frame_index in chip_frames:
            start = frame_index * frame_samples + frame_samples // 2
            audio[:, start : start + CHIP_SAMPLES] += _chip(2.0 * QUIET_NOISE_RMS)
        assert await _triggers(fusion, _node("upload", SMALL_TETRA_OFFSETS_M), audio, frame_samples) == chip_frames
    finally:
        await storage.close()


@pytest.mark.parametrize(
    ("channel_count", "dead_channels"), [(2, [0]), (4, [1, 2]), (4, [3]), (3, [0])], ids=["one_of_two", "two_of_four", "one_of_four", "one_of_three"]
)
@pytest.mark.parametrize("flicker_share", [0.0, 0.02], ids=["all_zero", "last_bit_flickers"])
async def test_dead_microphones_do_not_mute_faint_calls(
    tmp_path: Path, channel_count: int, dead_channels: list[int], flicker_share: float
) -> None:
    fusion, storage = await _fusion(
        tmp_path,
        trigger_noise_floor_relative_enabled=True,
        trigger_noise_floor_median_channel_level_enabled=True,
        trigger_cross_channel_similarity_enabled=True,
        trigger_rms=1.0,
    )
    try:
        rng = np.random.default_rng(11)
        call_frame = 40
        audio = 1.0e-4 * rng.standard_normal((channel_count, (call_frame + 2) * 1024))
        start = call_frame * 1024
        audio[:, start:] += 1.0e-3 * rng.standard_normal(audio.shape[1] - start)
        for channel in dead_channels:
            audio[channel] = (rng.random(audio.shape[1]) < flicker_share) / 32768.0
        node = _node("half-dead", SMALL_TETRA_OFFSETS_M[:channel_count])
        assert await _triggers(fusion, node, audio, 1024) == [call_frame]
    finally:
        await storage.close()


async def test_a_two_microphone_node_is_not_checked(tmp_path: Path) -> None:
    fusion, storage = await _fusion(tmp_path, trigger_cross_channel_similarity_enabled=True, trigger_rms=0.01)
    try:
        audio = 0.1 * np.random.default_rng(4).standard_normal((2, 2 * 1024))
        assert await _triggers(fusion, _node("pair", SMALL_TETRA_OFFSETS_M[:2]), audio, 1024) == [0]
    finally:
        await storage.close()
