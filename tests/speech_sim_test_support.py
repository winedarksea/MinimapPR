"""Shared helpers for the S6 speech-on-simulated-room tests (tests/test_speech_sim_*.py).

Each helper renders (cached under ``data/sim_cache/speech_scenes``), runs the VAD stage and the
requested chain passes in one ``asyncio.run`` (the buffer's lock binds to that loop), and
memoises the resulting report dict per session so the three test files share the work.
Skips cleanly when the Silero model, the simulator or Moonshine is absent.
"""

from __future__ import annotations

import asyncio
import functools
import logging
from pathlib import Path

import pytest

from minimappr.classifiers.silero_vad import SileroVadModel, SileroVadModelUnavailableError, resolve_silero_vad_model_path
from minimappr.sim.separation.separation_scene_rendering import resolve_sim_binary
from minimappr.sim.speech_scenario_chain import FixedTextSpeechToTextEngine
from minimappr.sim.speech_scenario_measurement import (
    DEFAULT_SPEECH_SCENE_CACHE_DIRECTORY,
    SpeechScenarioMeasurementConfig,
    build_local_moonshine_engine,
    find_moonshine_cache_directory,
    format_speech_report_table,
    gain_condition_key,
    measure_speech_scene,
)
from minimappr.sim.speech_scenario_scenes import render_and_load_room_scene
from tests.sim_scenario_binary import ensure_sim_binary

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
# The worktree's own cache first, then the main checkout's (read-only, git-ignored asset).
MOONSHINE_CACHE_CANDIDATES = (
    REPOSITORY_ROOT / "data" / "models" / "huggingface",
    Path("/Users/colincatlin/Documents-NoCloud/MinimapPR/data/models/huggingface"),
)


@functools.lru_cache(maxsize=1)
def _silero_model() -> SileroVadModel:
    return SileroVadModel(resolve_silero_vad_model_path().path)


def silero_model_or_skip() -> SileroVadModel:
    try:
        resolve_silero_vad_model_path()
    except SileroVadModelUnavailableError:
        pytest.skip("Silero VAD model absent (run scripts/fetch_silero_vad.py)")
    pytest.importorskip("onnxruntime")
    return _silero_model()


@functools.lru_cache(maxsize=1)
def _moonshine_engine():
    cache = find_moonshine_cache_directory(MOONSHINE_CACHE_CANDIDATES)
    return None if cache is None else build_local_moonshine_engine(cache)


def moonshine_engine_or_skip():
    for module in ("onnxruntime", "transformers", "huggingface_hub"):
        pytest.importorskip(module)
    engine = _moonshine_engine()
    if engine is None:
        pytest.skip("Moonshine ONNX snapshot not cached under data/models/huggingface")
    return engine


@functools.lru_cache(maxsize=None)
def _measured_scene(scene_id: str, gain_db: float, modes: tuple[str, ...], methods: tuple[str, ...], with_moonshine: bool) -> dict:
    logging.getLogger("minimappr.core.audio_buffer").setLevel(logging.ERROR)
    scene = render_and_load_room_scene(scene_id, DEFAULT_SPEECH_SCENE_CACHE_DIRECTORY, resolve_sim_binary())
    engine = _moonshine_engine() if with_moonshine else FixedTextSpeechToTextEngine()
    config = SpeechScenarioMeasurementConfig(vad_input_gain_conditions_db=(gain_db,), attribution_modes=modes, extraction_methods=methods)
    return asyncio.run(measure_speech_scene(scene, vad_model=_silero_model(), stt_engine=engine, score_wer=with_moonshine, config=config))


def measured_scene_condition(
    scene_id: str, gain_db: float, *, modes: tuple[str, ...] = (), methods: tuple[str, ...] = (), with_moonshine: bool = False
) -> dict:
    """The report's condition dict for one scene at one VAD input gain (skips on missing assets)."""
    silero_model_or_skip()
    if with_moonshine:
        moonshine_engine_or_skip()
    ensure_sim_binary("S6 speech room scenes")
    report = _measured_scene(scene_id, float(gain_db), tuple(modes), tuple(methods), with_moonshine)
    return report["conditions"][gain_condition_key(float(gain_db))] | {"_scene_report": report}


def print_condition_table(condition: dict) -> None:
    scene_report = dict(condition["_scene_report"])
    print("\n" + format_speech_report_table({"scenes": [scene_report]}))
