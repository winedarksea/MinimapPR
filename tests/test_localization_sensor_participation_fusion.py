"""End to end through Python ingest + ``FusionNode._localize_candidate``: the
per-channel floors the ingest tracks decide which channels join the solve,
and so its tier (core/localization_sensor_participation.py)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.config import Settings
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.fusion_node import EventCandidate, FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization import LocalizationResult
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.models import GeoPoint, IngestFrameRequest, NodeSpec, NodeType, TimeQuality
from minimappr.storage.db import Storage
from minimappr.utils.audio import encode_pcm16le_b64

SAMPLE_RATE_HZ = 16_000
FRAME_SAMPLES = 320
FRAME_NS = FRAME_SAMPLES * 1_000_000_000 // SAMPLE_RATE_HZ
WARMUP_FRAMES = 150  # 3 s, past the 2 s floor warm-up
NOISE_RMS = 0.002
EVENT_RMS = 0.05
WEAK_GAIN = 10.0 ** (-15.0 / 20.0)
LOCALIZATION_WINDOW_SECONDS = 0.04
START_NS = 1_739_810_000_000_000_000
NODE_ID = "sirith-tetra-weak-apex"


class _TierRecordingLocalizer:
    """Records which tier ran and on which channels."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def _result(self, sensor_windows) -> LocalizationResult:
        return LocalizationResult(
            position_m=(0.0, 0.0, 0.0), confidence=0.9, gdop=1.0, reference_sensor=sorted(sensor_windows)[0], tdoa_s={}
        )

    def localize(self, sensor_positions, sensor_windows, sample_rate_hz, temperature_c, humidity_fraction):
        del sensor_positions, sample_rate_hz, temperature_c, humidity_fraction
        self.calls.append(("full_3d", sorted(sensor_windows)))
        return self._result(sensor_windows)

    def localize_2d(self, sensor_positions, sensor_windows, sample_rate_hz, temperature_c, humidity_fraction, mean_z):
        del sensor_positions, sample_rate_hz, temperature_c, humidity_fraction, mean_z
        self.calls.append(("2d", sorted(sensor_windows)))
        return self._result(sensor_windows)


def _node(boot_count: int = 1) -> NodeSpec:
    return NodeSpec(
        id=NODE_ID,
        node_type=NodeType.SIRITH_TETRA,
        position_m=(0.0, 0.0, 1.0),
        sensor_offsets_m=[(-0.05, -0.03, 0.0), (0.05, -0.03, 0.0), (0.0, 0.0, 0.07), (0.0, 0.06, 0.0)],
        capabilities=["audio"],
        metadata={"boot_count": boot_count},
    )


def _request(channels_first: np.ndarray, frame_index: int, *, boot_count: int = 1) -> IngestFrameRequest:
    return IngestFrameRequest(
        node=_node(boot_count),
        frame={
            "start_time_ns": START_NS + frame_index * FRAME_NS,
            "sample_rate_hz": SAMPLE_RATE_HZ,
            "channels": 4,
            "encoding": "pcm16le",
            "samples_b64": encode_pcm16le_b64(channels_first.astype(np.float32)),
            "sequence": frame_index + 1,
            "time_quality": "gps_locked",
        },
    )


def _settings(tmp_path: Path, **overrides) -> Settings:
    settings = Settings(
        db_path=tmp_path / "participation.db",
        snippet_dir=tmp_path / "snippets",
        snippet_retention_seconds=0,
        trigger_rms=0.03,
        trigger_cooldown_seconds=0.0,
        localization_window_seconds=LOCALIZATION_WINDOW_SECONDS,
        classification_window_seconds=0.0,
        max_sensor_buffer_seconds=4.0,
        fusion_worker_count=1,
        preprocess_enabled=False,
        **overrides,
    )
    settings.snippet_dir.mkdir(parents=True, exist_ok=True)
    return settings


async def _fusion(settings: Settings):
    storage = Storage(settings.db_path)
    await storage.initialize()
    registry = NodeRegistry()
    buffer = MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds)
    localizer = _TierRecordingLocalizer()
    fusion = FusionNode(
        settings=settings,
        registry=registry,
        buffer=buffer,
        localizer=localizer,
        classifier=HeuristicClassifier(),
        tracker=TrackManager(settings),
        storage=storage,
        live_callback=lambda payload: asyncio.sleep(0, result=None),
        coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
        zone_matcher=ZoneMatcher(storage=storage),
    )
    return fusion, storage, registry, buffer, localizer


async def _solve_after_event(
    tmp_path: Path,
    channel_gains: tuple[float, ...],
    *,
    event_rms: float = EVENT_RMS,
    clipped_channels: tuple[int, ...] = (),
    **overrides,
):
    fusion, storage, registry, buffer, localizer = await _fusion(_settings(tmp_path, **overrides))
    try:
        rng = np.random.default_rng(7)
        for frame_index in range(WARMUP_FRAMES):
            await fusion.ingest(_request(rng.normal(0.0, NOISE_RMS, size=(4, FRAME_SAMPLES)), frame_index))
        source = rng.normal(0.0, event_rms, size=FRAME_SAMPLES)
        event_frame = rng.normal(0.0, NOISE_RMS, size=(4, FRAME_SAMPLES))
        for channel_index, gain in enumerate(channel_gains):
            event_frame[channel_index] += gain * source
        for channel_index in clipped_channels:
            # Overdriven capsule: a quarter of the frame pinned at the rail.
            event_frame[channel_index, : FRAME_SAMPLES // 4] = 1.0
        await fusion.ingest(_request(event_frame, WARMUP_FRAMES))

        sensor_ids = sorted(await registry.solve_sensor_positions(NODE_ID))
        buffer_end_ns = await buffer.sensor_end_time_ns(sensor_ids[0])
        candidate = EventCandidate(
            id="evt-participation",
            source_node_id=NODE_ID,
            event_time_ns=buffer_end_ns - int(LOCALIZATION_WINDOW_SECONDS / 2 * 1_000_000_000),
            sample_rate_hz=SAMPLE_RATE_HZ,
            source_type="raw_sensor",
            time_quality=TimeQuality.GPS_LOCKED,
            source_observation_ids=[],
        )
        product = await fusion._localize_candidate(candidate)
        return product, localizer, sensor_ids, fusion._metrics
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_weak_but_coherent_apex_mic_keeps_the_full_3d_tier(tmp_path: Path) -> None:
    product, localizer, sensor_ids, metrics = await _solve_after_event(tmp_path, (1.0, 1.0, WEAK_GAIN, 1.0))

    assert localizer.calls == [("full_3d", sensor_ids)]
    assert sorted(product.selected_sensor_ids) == sensor_ids
    assert metrics.localization_sensor_own_floor_admitted_count == 1


@pytest.mark.asyncio
async def test_the_array_bar_alone_drops_the_weak_mic_to_the_2d_tier(tmp_path: Path) -> None:
    """The live failure, reproduced with the gate off."""
    _product, localizer, sensor_ids, _metrics = await _solve_after_event(
        tmp_path, (1.0, 1.0, WEAK_GAIN, 1.0), localization_sensor_own_floor_gate_enabled=False
    )

    assert localizer.calls == [("2d", [sensor_ids[0], sensor_ids[1], sensor_ids[3]])]


@pytest.mark.asyncio
async def test_dead_apex_mic_is_still_excluded(tmp_path: Path) -> None:
    _product, localizer, sensor_ids, metrics = await _solve_after_event(tmp_path, (1.0, 1.0, 0.0, 1.0))

    assert localizer.calls == [("2d", [sensor_ids[0], sensor_ids[1], sensor_ids[3]])]
    assert metrics.localization_sensor_own_floor_admitted_count == 0


@pytest.mark.asyncio
async def test_faint_far_event_under_the_array_bar_reaches_full_3d(tmp_path: Path) -> None:
    """Every channel under trigger_rms x multiplier: the legacy fallback kept
    only the top three (2d); each channel's own SNR now keeps all four."""
    _product, localizer, sensor_ids, _metrics = await _solve_after_event(
        tmp_path, (1.0, 1.0, 1.0, 1.0), event_rms=0.012
    )

    assert localizer.calls == [("full_3d", sensor_ids)]


@pytest.mark.asyncio
async def test_a_channel_clipping_alone_leaves_the_solve(tmp_path: Path) -> None:
    _product, localizer, sensor_ids, metrics = await _solve_after_event(
        tmp_path, (1.0, 1.0, WEAK_GAIN, 1.0), clipped_channels=(1,)
    )

    assert localizer.calls == [("2d", [sensor_ids[0], sensor_ids[2], sensor_ids[3]])]
    assert metrics.localization_sensor_clipping_excluded_count == 1


@pytest.mark.asyncio
async def test_under_selection_fallback_does_not_readmit_the_clipping_channel(tmp_path: Path) -> None:
    """The review repro: ch1 clips (loudest), ch2 dead. Only ch0/ch3 pass, the
    fallback tops up to three from the clean channels, never ch1."""
    _product, localizer, sensor_ids, metrics = await _solve_after_event(
        tmp_path, (1.0, 1.0, 0.0, 1.0), clipped_channels=(1,)
    )

    assert localizer.calls == [("2d", [sensor_ids[0], sensor_ids[2], sensor_ids[3]])]
    assert metrics.localization_sensor_clipping_excluded_count == 1


@pytest.mark.asyncio
async def test_a_node_reset_through_ingest_clears_its_channel_floors(tmp_path: Path) -> None:
    fusion, storage, registry, _buffer, _localizer = await _fusion(_settings(tmp_path))
    try:
        rng = np.random.default_rng(9)
        for frame_index in range(WARMUP_FRAMES):
            await fusion.ingest(_request(rng.normal(0.0, NOISE_RMS, size=(4, FRAME_SAMPLES)), frame_index))
        sensor_ids = sorted(await registry.solve_sensor_positions(NODE_ID))
        tracker = fusion._sensor_level_tracker
        assert all(tracker.noise_reference(sensor_id) is not None for sensor_id in sensor_ids)

        # A reboot (new boot session): the floors restart from this frame.
        await fusion.ingest(
            _request(rng.normal(0.0, NOISE_RMS, size=(4, FRAME_SAMPLES)), WARMUP_FRAMES, boot_count=2)
        )

        assert all(tracker.noise_reference(sensor_id) is None for sensor_id in sensor_ids)
    finally:
        await storage.close()


@pytest.mark.asyncio
async def test_gain_shifted_binary_frames_detect_clipping_at_their_own_full_scale(tmp_path: Path) -> None:
    """Wire sample mode 1 (gain shift 4) decodes full scale to 1/16."""
    full_scale = 2.0**-4
    fusion, storage, registry, buffer, _localizer = await _fusion(_settings(tmp_path))
    try:
        rng = np.random.default_rng(10)
        frame = rng.normal(0.0, NOISE_RMS * full_scale, size=(4, FRAME_SAMPLES)).astype(np.float32)
        frame[1, : FRAME_SAMPLES // 4] = full_scale
        await fusion.ingest_decoded(_request(frame, 0), frame, decoded_full_scale=full_scale)
        sensor_ids = sorted(await registry.solve_sensor_positions(NODE_ID))
        end_ns = await buffer.sensor_end_time_ns(sensor_ids[0])

        tracker = fusion._sensor_level_tracker
        assert tracker.clipped_within(sensor_ids[1], end_ns - FRAME_NS, end_ns)
        assert not tracker.clipped_within(sensor_ids[0], end_ns - FRAME_NS, end_ns)
    finally:
        await storage.close()
