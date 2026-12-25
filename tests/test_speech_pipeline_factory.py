"""S3 factory: disabled by default; enabled -> utterance pipeline wired to S1's
scanner (built in ``start()``) and S2's engine builder (stubbed here) and
``host._on_transcript``; no live buffer -> explicit unavailable pipeline;
missing VAD model -> error status, not a startup crash; the track-overlap
attributor and steered extractors the factory installs; plus the ``node_only``
attributor it falls back to per utterance."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.speech_contracts import AttributionTier
from minimappr.core.speech_node_only_attribution import NodeOnlySpeechTrackAttributor
from minimappr.core.speech_pipeline_factory import (
    SPEECH_PIPELINE_KIND_DISABLED,
    SPEECH_PIPELINE_KIND_UNAVAILABLE,
    build_speech_pipeline,
)
from minimappr.core.speech_utterance_pipeline import (
    SCANNER_STATE_ERROR,
    SCANNER_STATE_RUNNING,
    SCANNER_STATE_STOPPED,
    SPEECH_PIPELINE_KIND_VAD_UTTERANCE,
)
from minimappr.core.speech_track_attribution import TrackOverlapSpeechTrackAttributor
from tests.speech_pipeline_test_helpers import (
    EmptyLiveTrackManager,
    StubPinnedBuffer,
    StubSpeechToTextEngine,
    make_utterance,
)


class _StubScanner:
    def __init__(self, sink) -> None:
        self.sink = sink
        self.started = False
        self.stopped = False

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    def status(self) -> dict:
        return {"running": self.started and not self.stopped}


@pytest.fixture
def stub_speech_modules(monkeypatch):
    built: dict = {}

    async def create_speech_segment_scanner(*, buffer, node_sensor_ids_provider, vad_config_provider, sink):
        built["scanner"] = _StubScanner(sink)
        built["scanner_buffer"] = buffer
        return built["scanner"]

    def build_speech_to_text_engine_from_config(speech_config, *, local_files_only=False):
        built["stt_engine"] = StubSpeechToTextEngine()
        return built["stt_engine"]

    monkeypatch.setattr(
        "minimappr.core.speech_segment_scanner.create_speech_segment_scanner", create_speech_segment_scanner
    )
    monkeypatch.setattr(
        "minimappr.classifiers.speech_to_text_engines.build_speech_to_text_engine_from_config",
        build_speech_to_text_engine_from_config,
    )
    return built


def _host(settings: Settings, *, buffer=None, with_buffer: bool = True):
    async def _on_transcript(record) -> None:
        return None

    return SimpleNamespace(
        settings=settings,
        buffer=(buffer or StubPinnedBuffer()) if with_buffer else None,
        storage=None,
        registry=SimpleNamespace(),
        tracker=EmptyLiveTrackManager(),
        coordinate_frame=None,
        zone_matcher=SimpleNamespace(),
        _on_transcript=_on_transcript,
        alert_evidence=SimpleNamespace(on_speech_barred=_on_transcript),
    )


def test_disabled_by_default_and_when_scanner_off() -> None:
    assert build_speech_pipeline(_host(Settings())).pipeline_kind == SPEECH_PIPELINE_KIND_DISABLED
    scanner_off = build_speech_pipeline(_host(Settings(stt_enabled=True, speech_vad_scanner_enabled=False)))
    assert scanner_off.pipeline_kind == SPEECH_PIPELINE_KIND_DISABLED
    assert scanner_off.status()["disabled_reason"] == "speech_vad_scanner_enabled=false"


def test_enabled_without_live_buffer_reports_unavailable() -> None:
    pipeline = build_speech_pipeline(_host(Settings(stt_enabled=True), with_buffer=False))
    status = pipeline.status()
    assert pipeline.pipeline_kind == SPEECH_PIPELINE_KIND_UNAVAILABLE
    assert status["enabled"] is True and status["available"] is False
    assert "process_role=combined" in status["unavailable_reason"]


async def test_enabled_builds_utterance_pipeline_scanner_in_start_and_consumer(stub_speech_modules) -> None:
    host = _host(Settings(stt_enabled=True))
    pipeline = build_speech_pipeline(host)

    assert pipeline.pipeline_kind == SPEECH_PIPELINE_KIND_VAD_UTTERANCE
    assert host._on_transcript in pipeline._consumers  # noqa: SLF001
    assert isinstance(pipeline._attributor, TrackOverlapSpeechTrackAttributor)  # noqa: SLF001
    assert "scanner" not in stub_speech_modules  # built in start(), where the model loads off-loop
    assert "stt_engine" not in stub_speech_modules  # engine built lazily, in the worker thread
    await pipeline.start()
    scanner = stub_speech_modules["scanner"]
    assert scanner.started and scanner.sink == pipeline.on_utterance
    assert stub_speech_modules["scanner_buffer"] is host.buffer
    status = pipeline.status()
    assert status["scanner_state"] == SCANNER_STATE_RUNNING and status["available"] is True
    assert status["scanner"] == {"running": True}
    await pipeline.aclose()
    assert scanner.stopped and pipeline.status()["scanner_state"] == SCANNER_STATE_STOPPED


async def test_sync_close_schedules_scanner_stop(stub_speech_modules) -> None:
    pipeline = build_speech_pipeline(_host(Settings(stt_enabled=True)))
    await pipeline.start()
    pipeline.close()  # what FusionNode.stop calls
    await pipeline._scanner_stop_task  # noqa: SLF001
    assert stub_speech_modules["scanner"].stopped


async def test_aclose_counts_a_failing_scanner_stop_and_still_awaits_workers(stub_speech_modules) -> None:
    # FusionNode.stop only tolerates a timeout from aclose: a scanner stop error must not escape.
    pipeline = build_speech_pipeline(_host(Settings(stt_enabled=True)))
    await pipeline.start()
    workers = list(pipeline._worker_tasks)  # noqa: SLF001

    async def failing_stop() -> None:
        raise RuntimeError("scanner stop failed")

    stub_speech_modules["scanner"].stop = failing_stop
    await pipeline.aclose()
    assert pipeline.counters()["scanner_stop_failures"] == 1
    assert workers and all(task.done() for task in workers)


async def test_missing_vad_model_is_an_error_status_not_a_startup_crash(tmp_path) -> None:
    settings = Settings(stt_enabled=True, speech_vad_model_path=tmp_path / "absent_silero_vad.onnx")
    pipeline = build_speech_pipeline(_host(settings))
    await pipeline.start()  # must not raise
    status = pipeline.status()
    assert status["scanner_state"] == SCANNER_STATE_ERROR and status["available"] is False
    assert "SileroVadModelUnavailableError" in status["scanner_error"]
    assert status["scanner"] is None
    pipeline.close()


@pytest.mark.parametrize("method_name", ["delay_and_sum_beam", "lcmv_beam"])
def test_factory_registers_steered_beam_extractors(stub_speech_modules, method_name) -> None:
    from minimappr.core.speech_contracts import SpeechExtractionMethod
    from minimappr.core.speech_extraction import registered_speech_extraction_methods

    pipeline = build_speech_pipeline(_host(Settings(stt_enabled=True, speech_extraction_method=method_name)))
    assert pipeline.pipeline_kind == SPEECH_PIPELINE_KIND_VAD_UTTERANCE
    assert SpeechExtractionMethod(method_name) in registered_speech_extraction_methods()


class _FlatFrame:
    def local_to_geo(self, position_m):
        return SimpleNamespace(lat=position_m[1], lon=position_m[0])


class _ZoneMatcher:
    def __init__(self) -> None:
        self.queries: list[tuple[float, float]] = []

    async def match_geo_point(self, lat, lon, now_ns=None):
        self.queries.append((lat, lon))
        return ["checkout"]


async def test_node_only_attributor_uses_mean_sensor_position() -> None:
    sensors = [SimpleNamespace(position_m=np.array([0.0, 4.0, 1.0])), SimpleNamespace(position_m=np.array([2.0, 6.0, 1.0]))]

    class _Registry:
        async def sensors_for_node(self, node_id):
            return sensors if node_id == "node-a" else []

    zone_matcher = _ZoneMatcher()
    attributor = NodeOnlySpeechTrackAttributor(
        registry=_Registry(), coordinate_frame_getter=lambda: _FlatFrame(), zone_matcher=zone_matcher
    )
    attribution = await attributor.attribute(make_utterance())
    assert attribution.tier is AttributionTier.NODE_ONLY and attribution.track_id is None
    assert attribution.position_m == (1.0, 5.0, 1.0) and attribution.zone_ids == ("checkout",)
    assert zone_matcher.queries == [(5.0, 1.0)]

    unknown = await attributor.attribute(make_utterance(node_id="node-z"))
    assert unknown.zone_ids == () and unknown.position_m is None


async def test_real_fusion_node_host_builds_the_track_overlap_attributor(tmp_path, stub_speech_modules) -> None:
    """Production host (not a stub): the attributor builder reads FusionNode's real
    tracker/storage/registry and an utterance with no live track resolves to node_only."""
    from minimappr.classifiers.heuristic import HeuristicClassifier
    from minimappr.core.audio_buffer import MultiSensorBuffer
    from minimappr.core.fusion_node import FusionNode
    from minimappr.core.geo import LocalCoordinateFrame
    from minimappr.core.localization import LocalizationEngine
    from minimappr.core.node_registry import NodeRegistry
    from minimappr.core.tracking import TrackManager
    from minimappr.core.zones import ZoneMatcher
    from minimappr.models import GeoPoint
    from minimappr.storage.db import Storage

    settings = Settings(stt_enabled=True, db_path=tmp_path / "speech_host.db")
    storage = Storage(settings.db_path)
    await storage.initialize()
    try:
        node = FusionNode(
            settings=settings,
            registry=NodeRegistry(),
            buffer=MultiSensorBuffer(max_duration_seconds=settings.max_sensor_buffer_seconds),
            localizer=LocalizationEngine(max_tau_s=0.03),
            classifier=HeuristicClassifier(),
            tracker=TrackManager(settings),
            storage=storage,
            live_callback=lambda payload: asyncio.sleep(0, result=None),
            coordinate_frame=LocalCoordinateFrame(origin=GeoPoint(lat=37.0, lon=-122.0, alt_m=0.0), mode="flat"),
            zone_matcher=ZoneMatcher(storage=storage),
        )
        attributor = node.speech_pipeline._attributor  # noqa: SLF001
        assert isinstance(attributor, TrackOverlapSpeechTrackAttributor)
        attribution = await attributor.attribute(make_utterance())
        assert attribution.tier is AttributionTier.NODE_ONLY and attribution.track_id is None
        node.speech_pipeline.close()
    finally:
        await storage.close()
