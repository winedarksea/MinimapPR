"""Speech-to-text engine registry (C3 ``stt_engine`` key -> ``SpeechToTextEngine``).

The utterance pipeline (S3) builds its engine here from ``SpeechConfig``;
it never imports an engine module directly. Engines are cheap to construct
and load their model on first ``transcribe`` (in the caller's worker thread).

Keys must match ``core/speech_config.STT_ENGINES`` (the Settings vocabulary);
``tests/test_speech_to_text_engines.py`` pins that. An unknown key raises
:class:`UnknownSpeechToTextEngineError` instead of falling back to a default.

:func:`checked_speech_to_text_result` enforces the C3 result contract on
whatever an engine returns: confidence in (0, 1], word timings either ``None``
(engine has none) or ordered, non-overlapping and inside the clip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

from minimappr.core.speech_config import STT_ENGINES, SpeechConfig
from minimappr.core.speech_contracts import SpeechToTextEngine, SpeechToTextResult


@dataclass(frozen=True, slots=True)
class SpeechToTextEngineBuildRequest:
    """Everything an engine builder may use (from ``SpeechConfig``)."""

    engine_key: str
    model_id: str
    model_cache_dir: Path
    # True = never download; load only from ``model_cache_dir`` (tests, air-gapped sites).
    local_files_only: bool = False


class UnknownSpeechToTextEngineError(ValueError):
    """``stt_engine`` names no registered engine."""


class SpeechToTextResultContractError(ValueError):
    """An engine returned a result that violates the C3 ``SpeechToTextResult`` contract."""


def _build_moonshine_engine(request: SpeechToTextEngineBuildRequest) -> SpeechToTextEngine:
    from minimappr.classifiers.moonshine_stt import MoonshineSpeechToTextEngine

    return MoonshineSpeechToTextEngine(
        model_id=request.model_id,
        model_cache_dir=request.model_cache_dir,
        local_files_only=request.local_files_only,
    )


SpeechToTextEngineBuilder = Callable[[SpeechToTextEngineBuildRequest], SpeechToTextEngine]

SPEECH_TO_TEXT_ENGINE_BUILDERS: Mapping[str, SpeechToTextEngineBuilder] = {
    "moonshine": _build_moonshine_engine,
}


def registered_speech_to_text_engine_keys() -> frozenset[str]:
    return frozenset(SPEECH_TO_TEXT_ENGINE_BUILDERS)


def build_speech_to_text_engine(request: SpeechToTextEngineBuildRequest) -> SpeechToTextEngine:
    engine_key = request.engine_key.strip().lower()
    builder = SPEECH_TO_TEXT_ENGINE_BUILDERS.get(engine_key)
    if builder is None:
        raise UnknownSpeechToTextEngineError(
            f"Unknown stt_engine {request.engine_key!r}; registered engines: {sorted(SPEECH_TO_TEXT_ENGINE_BUILDERS)}"
        )
    engine = builder(request)
    if engine.engine_name != engine_key:
        raise RuntimeError(f"Engine registered as {engine_key!r} reports engine_name {engine.engine_name!r}")
    return engine


def build_speech_to_text_engine_from_config(
    speech_config: SpeechConfig, *, local_files_only: bool = False
) -> SpeechToTextEngine:
    return build_speech_to_text_engine(
        SpeechToTextEngineBuildRequest(
            engine_key=speech_config.stt_engine,
            model_id=speech_config.stt_model_id,
            model_cache_dir=speech_config.stt_model_cache_dir,
            local_files_only=local_files_only,
        )
    )


def checked_speech_to_text_result(
    result: SpeechToTextResult, *, clip_start_ns: int | None = None, clip_end_ns: int | None = None
) -> SpeechToTextResult:
    """Return *result* unchanged if it meets the C3 contract, else raise.

    ``clip_start_ns``/``clip_end_ns`` (audio time of the transcribed samples),
    when given, bound every word timing.
    """
    if not (math.isfinite(result.confidence) and 0.0 < result.confidence <= 1.0):
        raise SpeechToTextResultContractError(f"{result.engine}: confidence {result.confidence!r} not in (0, 1]")
    if not result.language.strip():
        raise SpeechToTextResultContractError(f"{result.engine}: empty language")
    if result.word_timings is None:
        return result
    previous_end_ns: int | None = None
    for timing in result.word_timings:
        if timing.end_ns < timing.start_ns:
            raise SpeechToTextResultContractError(f"{result.engine}: word {timing.word!r} ends before it starts")
        if previous_end_ns is not None and timing.start_ns < previous_end_ns:
            raise SpeechToTextResultContractError(f"{result.engine}: word {timing.word!r} overlaps the previous word")
        if clip_start_ns is not None and timing.start_ns < clip_start_ns:
            raise SpeechToTextResultContractError(f"{result.engine}: word {timing.word!r} starts before the clip")
        if clip_end_ns is not None and timing.end_ns > clip_end_ns:
            raise SpeechToTextResultContractError(f"{result.engine}: word {timing.word!r} ends after the clip")
        if timing.confidence is not None and not (0.0 < timing.confidence <= 1.0):
            raise SpeechToTextResultContractError(
                f"{result.engine}: word {timing.word!r} confidence {timing.confidence!r} not in (0, 1]"
            )
        previous_end_ns = timing.end_ns
    return result


def unregistered_settings_engine_keys() -> frozenset[str]:
    """Settings vocabulary entries with no builder (must be empty; pinned by tests)."""
    return frozenset(STT_ENGINES) - registered_speech_to_text_engine_keys()


__all__ = [
    "SPEECH_TO_TEXT_ENGINE_BUILDERS",
    "SpeechToTextEngineBuildRequest",
    "SpeechToTextResultContractError",
    "UnknownSpeechToTextEngineError",
    "build_speech_to_text_engine",
    "build_speech_to_text_engine_from_config",
    "checked_speech_to_text_result",
    "registered_speech_to_text_engine_keys",
    "unregistered_settings_engine_keys",
]
