"""S3 factory: disabled by default; enabled -> utterance pipeline wired to S1/S2
builders (stubbed here) and ``host._on_transcript``; missing modules raise; plus
the ``node_only`` attributor the factory installs."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core.speech_contracts import AttributionTier
from minimappr.core.speech_node_only_attribution import NodeOnlySpeechTrackAttributor
from minimappr.core.speech_pipeline_factory import (
    SPEECH_PIPELINE_KIND_DISABLED,
    SpeechPipelineUnavailableError,
    build_speech_pipeline,
)
from minimappr.core.speech_utterance_pipeline import SPEECH_PIPELINE_KIND_VAD_UTTERANCE
from tests.speech_pipeline_test_helpers import StubPinnedBuffer, StubSpeechToTextEngine, make_utterance

_SCANNER_MODULE = "minimappr.core.speech_segment_scanner"
_STT_MODULE = "minimappr.classifiers.speech_to_text_engines"


class _StubScanner:
    def __init__(self, on_utterance) -> None:
        self.on_utterance = on_utterance
        self.started = False
        self.closed = False

    async def start(self) -> None:
        self.started = True

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def stub_speech_modules(monkeypatch):
    built: dict = {}
    scanner_module = types.ModuleType(_SCANNER_MODULE)

    def build_speech_segment_scanner(*, settings, buffer, registry, on_utterance):
        built["scanner"] = _StubScanner(on_utterance)
        return built["scanner"]

    scanner_module.build_speech_segment_scanner = build_speech_segment_scanner
    stt_module = types.ModuleType(_STT_MODULE)

    def build_speech_to_text_engine(speech_config):
        built["stt_engine"] = StubSpeechToTextEngine()
        return built["stt_engine"]

    stt_module.build_speech_to_text_engine = build_speech_to_text_engine
    monkeypatch.setitem(sys.modules, _SCANNER_MODULE, scanner_module)
    monkeypatch.setitem(sys.modules, _STT_MODULE, stt_module)
    return built


def _host(settings: Settings):
    async def _on_transcript(record) -> None:
        return None

    return SimpleNamespace(
        settings=settings,
        buffer=StubPinnedBuffer(),
        storage=None,
        registry=SimpleNamespace(),
        coordinate_frame=None,
        zone_matcher=SimpleNamespace(),
        _on_transcript=_on_transcript,
    )


def test_disabled_by_default_and_when_scanner_off() -> None:
    assert build_speech_pipeline(_host(Settings())).pipeline_kind == SPEECH_PIPELINE_KIND_DISABLED
    scanner_off = build_speech_pipeline(_host(Settings(stt_enabled=True, speech_vad_scanner_enabled=False)))
    assert scanner_off.pipeline_kind == SPEECH_PIPELINE_KIND_DISABLED
    assert scanner_off.status()["disabled_reason"] == "speech_vad_scanner_enabled=false"


async def test_enabled_builds_utterance_pipeline_with_scanner_and_consumer(stub_speech_modules) -> None:
    host = _host(Settings(stt_enabled=True))
    pipeline = build_speech_pipeline(host)

    assert pipeline.pipeline_kind == SPEECH_PIPELINE_KIND_VAD_UTTERANCE
    assert host._on_transcript in pipeline._consumers  # noqa: SLF001
    scanner = stub_speech_modules["scanner"]
    assert scanner.on_utterance == pipeline.submit_utterance
    assert "stt_engine" not in stub_speech_modules  # engine built lazily, in the worker thread
    await pipeline.start()
    assert scanner.started
    pipeline.close()
    assert scanner.closed


def test_enabled_without_speech_modules_raises_clear_error(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, _SCANNER_MODULE, None)  # None in sys.modules -> ImportError
    with pytest.raises(SpeechPipelineUnavailableError, match="speech_segment_scanner"):
        build_speech_pipeline(_host(Settings(stt_enabled=True)))


def test_enabled_with_unimplemented_extraction_method_raises(stub_speech_modules) -> None:
    from minimappr.core.speech_contracts import SpeechExtractionMethod
    from minimappr.core.speech_extraction import registered_speech_extraction_methods

    if SpeechExtractionMethod.LCMV_BEAM in registered_speech_extraction_methods():
        pytest.skip("lcmv_beam extractor registered (S5 merged)")
    with pytest.raises(SpeechPipelineUnavailableError, match="lcmv_beam"):
        build_speech_pipeline(_host(Settings(stt_enabled=True, speech_extraction_method="lcmv_beam")))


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
