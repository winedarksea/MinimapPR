"""Per-node air temperature override (``NodeOverrides.temperature_c``) on the Python solve path."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from minimappr.classifiers.heuristic import HeuristicClassifier
from minimappr.core.audio_buffer import MultiSensorBuffer
from minimappr.core.fusion_node import EventCandidate, FusionNode
from minimappr.core.geo import LocalCoordinateFrame
from minimappr.core.localization import LocalizationResult
from minimappr.core.node_registry import NodeRegistry
from minimappr.core.node_temperature_override import (
    TEMPERATURE_SOURCE_METADATA_KEY,
    TEMPERATURE_SOURCE_NODE_OVERRIDE,
    apply_node_temperature_override,
)
from minimappr.core.python_ingest_event_span import python_ingest_event_timing
from minimappr.core.tracking import TrackManager
from minimappr.core.zones import ZoneMatcher
from minimappr.config import Settings
from minimappr.interfaces import EnvironmentReading
from minimappr.models import (
    NODE_OVERRIDE_TEMPERATURE_MAX_C,
    NODE_OVERRIDE_TEMPERATURE_MIN_C,
    GeoPoint,
    NodeOverrides,
    TimeQuality,
)
from minimappr.storage.db import Storage
from tests.test_localization_sensor_participation_fusion import (
    FRAME_SAMPLES,
    LOCALIZATION_WINDOW_SECONDS,
    NODE_ID,
    NOISE_RMS,
    SAMPLE_RATE_HZ,
    _request,
    _settings,
)

PROVIDER_TEMPERATURE_C = 5.0
INDOOR_TEMPERATURE_C = 22.0
PROVIDER = EnvironmentReading(temperature_c=PROVIDER_TEMPERATURE_C, humidity_fraction=0.4, metadata={"source": "live"})
SENSOR_NODE_IDS = {"indoor:ch0": "indoor", "indoor:ch1": "indoor", "other:ch0": "other", "outdoor:ch0": "outdoor"}


def test_override_is_validated_finite_and_in_range() -> None:
    assert NodeOverrides(temperature_c=INDOOR_TEMPERATURE_C).temperature_c == INDOOR_TEMPERATURE_C
    for bad in (math.nan, math.inf, NODE_OVERRIDE_TEMPERATURE_MIN_C - 0.1, NODE_OVERRIDE_TEMPERATURE_MAX_C + 0.1):
        with pytest.raises(ValidationError):
            NodeOverrides(temperature_c=bad)


def test_an_all_overridden_single_node_solve_uses_its_override() -> None:
    conditions = apply_node_temperature_override(
        PROVIDER, ["indoor:ch0", "indoor:ch1"], SENSOR_NODE_IDS, {"indoor": INDOOR_TEMPERATURE_C}
    )
    assert conditions.temperature_c == INDOOR_TEMPERATURE_C
    assert conditions.humidity_fraction == PROVIDER.humidity_fraction
    assert conditions.metadata[TEMPERATURE_SOURCE_METADATA_KEY] == TEMPERATURE_SOURCE_NODE_OVERRIDE
    assert conditions.metadata["provider_temperature_c"] == PROVIDER_TEMPERATURE_C
    assert PROVIDER.temperature_c == PROVIDER_TEMPERATURE_C  # provider reading left untouched


def test_all_overridden_nodes_average_their_overrides() -> None:
    conditions = apply_node_temperature_override(
        PROVIDER, ["indoor:ch0", "indoor:ch1", "other:ch0"], SENSOR_NODE_IDS, {"indoor": 20.0, "other": 24.0}
    )
    assert conditions.temperature_c == pytest.approx(22.0)


def test_a_mixed_solve_keeps_the_provider_reading() -> None:
    conditions = apply_node_temperature_override(
        PROVIDER, ["indoor:ch0", "outdoor:ch0"], SENSOR_NODE_IDS, {"indoor": INDOOR_TEMPERATURE_C}
    )
    assert conditions is PROVIDER


async def test_the_event_span_speed_of_sound_follows_the_override() -> None:
    class _Registry:
        async def sensor_node_ids(self, sensor_ids):
            return {sensor_id: SENSOR_NODE_IDS[sensor_id] for sensor_id in sensor_ids}

    def get_conditions(_location_m):
        return PROVIDER

    positions = {"indoor:ch0": np.zeros(3), "other:ch0": np.array([400.0, 0.0, 0.0])}
    timings = {}
    for label, overrides in (("provider", {}), ("override", {"indoor": 40.0, "other": 40.0})):
        timings[label] = await python_ingest_event_timing(
            settings=Settings(),
            registry=_Registry(),
            environment_provider=SimpleNamespace(get_conditions=get_conditions),
            sensor_positions=positions,
            node_local_window_seconds=0.08,
            node_temperature_override_c=overrides,
        )
    # Warmer air is faster: the cross-node lag over the same baseline shrinks.
    assert timings["override"].cross_node_lag_seconds < timings["provider"].cross_node_lag_seconds


class _TemperatureRecordingLocalizer:
    def __init__(self) -> None:
        self.temperatures_c: list[float] = []

    def _record(self, sensor_windows, temperature_c) -> LocalizationResult:
        self.temperatures_c.append(float(temperature_c))
        return LocalizationResult(
            position_m=(0.0, 0.0, 0.0), confidence=0.9, gdop=1.0, reference_sensor=sorted(sensor_windows)[0], tdoa_s={}
        )

    def localize(self, sensor_positions, sensor_windows, sample_rate_hz, temperature_c, humidity_fraction):
        return self._record(sensor_windows, temperature_c)

    def localize_2d(self, sensor_positions, sensor_windows, sample_rate_hz, temperature_c, humidity_fraction, mean_z):
        return self._record(sensor_windows, temperature_c)


@pytest.mark.parametrize("override_c", [None, INDOOR_TEMPERATURE_C])
async def test_the_python_solve_uses_the_indoor_override(tmp_path: Path, override_c: float | None) -> None:
    settings = _settings(tmp_path, default_temperature_c=PROVIDER_TEMPERATURE_C)
    storage = Storage(settings.db_path)
    await storage.initialize()
    registry = NodeRegistry()
    buffer = MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds)
    localizer = _TemperatureRecordingLocalizer()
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
    try:
        if override_c is not None:
            await registry.set_overrides(NODE_ID, {"temperature_c": override_c})
        rng = np.random.default_rng(3)
        event_frame = rng.normal(0.0, NOISE_RMS, size=(4, FRAME_SAMPLES))
        event_frame += rng.normal(0.0, 0.2, size=FRAME_SAMPLES)
        for frame_index in range(10):
            await fusion.ingest(_request(event_frame, frame_index))
        sensor_ids = sorted(await registry.solve_sensor_positions(NODE_ID))
        buffer_end_ns = await buffer.sensor_end_time_ns(sensor_ids[0])
        product = await fusion._localize_candidate(
            EventCandidate(
                id="evt-indoor",
                source_node_id=NODE_ID,
                event_time_ns=buffer_end_ns - int(LOCALIZATION_WINDOW_SECONDS / 2 * 1_000_000_000),
                sample_rate_hz=SAMPLE_RATE_HZ,
                source_type="raw_sensor",
                time_quality=TimeQuality.GPS_LOCKED,
                source_observation_ids=[],
            )
        )
    finally:
        await storage.close()

    expected_c = PROVIDER_TEMPERATURE_C if override_c is None else override_c
    assert localizer.temperatures_c == [expected_c]
    assert product.environment["temperature_c"] == expected_c
    source = product.environment["metadata"].get(TEMPERATURE_SOURCE_METADATA_KEY)
    assert source == (None if override_c is None else TEMPERATURE_SOURCE_NODE_OVERRIDE)
