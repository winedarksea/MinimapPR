"""STT engine registry + C3 result contract + Moonshine confidence (no model needed)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from minimappr.classifiers.moonshine_stt import (
    MoonshineDecodeConfig,
    MoonshineDecodeResult,
    MoonshineSpeechToTextEngine,
    UnsupportedSpeechLanguageError,
    moonshine_confidence_from_decode,
)
from minimappr.classifiers.speech_to_text_engines import (
    SpeechToTextEngineBuildRequest,
    SpeechToTextResultContractError,
    UnknownSpeechToTextEngineError,
    build_speech_to_text_engine,
    build_speech_to_text_engine_from_config,
    checked_speech_to_text_result,
    registered_speech_to_text_engine_keys,
    unregistered_settings_engine_keys,
)
from minimappr.config import Settings
from minimappr.core.speech_config import STT_ENGINES
from minimappr.core.speech_contracts import SpeechToTextResult, WordTiming


def _request(engine_key: str) -> SpeechToTextEngineBuildRequest:
    return SpeechToTextEngineBuildRequest(engine_key=engine_key, model_id="unused/model", model_cache_dir=Path("unused"))


def test_registry_covers_exactly_the_settings_vocabulary() -> None:
    assert registered_speech_to_text_engine_keys() == STT_ENGINES
    assert unregistered_settings_engine_keys() == frozenset()


def test_build_by_key_is_lazy_and_case_insensitive() -> None:
    engine = build_speech_to_text_engine(_request(" Moonshine "))
    assert isinstance(engine, MoonshineSpeechToTextEngine)
    assert engine.engine_name == "moonshine"
    assert engine.loaded is False  # no model I/O at construction


def test_unknown_engine_raises_explicitly() -> None:
    with pytest.raises(UnknownSpeechToTextEngineError, match="whisper"):
        build_speech_to_text_engine(_request("whisper"))


def test_build_from_settings_speech_config() -> None:
    engine = build_speech_to_text_engine_from_config(Settings().speech_config())
    assert engine.engine_name == Settings().stt_engine


def _decode(text: str, log_probabilities, *, eos=True, final_eos=None, first_eos=-5.0) -> MoonshineDecodeResult:
    return MoonshineDecodeResult(
        text=text,
        chosen_token_log_probabilities=tuple(log_probabilities),
        reached_end_of_sequence=eos,
        final_step_end_of_sequence_log_probability=final_eos,
        first_step_end_of_sequence_log_probability=first_eos,
        audio_duration_seconds=1.0,
    )


def test_confidence_is_geometric_mean_token_probability() -> None:
    config = MoonshineDecodeConfig()
    probabilities = [0.9, 0.5, 0.8]
    confidence = moonshine_confidence_from_decode(_decode("a b", np.log(probabilities)), config)
    assert confidence == pytest.approx(float(np.prod(probabilities) ** (1 / 3)))
    assert moonshine_confidence_from_decode(_decode("a", [0.0, 0.0]), config) == 1.0


def test_runaway_decode_is_charged_the_missing_end_of_sequence() -> None:
    config = MoonshineDecodeConfig()
    finished = moonshine_confidence_from_decode(_decode("la la", np.log([0.9, 0.9])), config)
    runaway = moonshine_confidence_from_decode(
        _decode("la la", np.log([0.9, 0.9]), eos=False, final_eos=math.log(1e-4)), config
    )
    assert runaway < finished


def test_empty_transcript_scores_probability_of_any_content() -> None:
    config = MoonshineDecodeConfig()
    confident_silence = moonshine_confidence_from_decode(_decode("", [math.log(0.99)], first_eos=math.log(0.99)), config)
    assert confident_silence == pytest.approx(0.01)
    certain_silence = moonshine_confidence_from_decode(_decode("", [0.0], first_eos=0.0), config)
    assert certain_silence == config.minimum_reportable_confidence  # floored, still > 0


def test_confidence_underflow_stays_positive() -> None:
    config = MoonshineDecodeConfig()
    assert 0.0 < moonshine_confidence_from_decode(_decode("x", [-1e4]), config) <= 1.0


class _StubTranscriber:
    def __init__(self, decode_result: MoonshineDecodeResult) -> None:
        self.decode_result = decode_result
        self.calls: list[int] = []

    def decode(self, samples, sample_rate_hz):
        self.calls.append(sample_rate_hz)
        return self.decode_result


def test_engine_result_has_no_word_timings_and_normalised_language() -> None:
    stub = _StubTranscriber(_decode("hello there", np.log([0.9, 0.8, 0.95])))
    engine = MoonshineSpeechToTextEngine(transcriber=stub)  # type: ignore[arg-type]
    result = engine.transcribe(np.zeros(16_000, np.float32), 16_000, language="en-US")
    assert result.text == "hello there" and result.engine == "moonshine" and result.language == "en-us"
    assert result.word_timings is None
    assert 0.0 < result.confidence <= 1.0
    assert checked_speech_to_text_result(result) is result


def test_engine_rejects_unsupported_language_before_decoding() -> None:
    stub = _StubTranscriber(_decode("hola", [0.0]))
    engine = MoonshineSpeechToTextEngine(transcriber=stub)  # type: ignore[arg-type]
    with pytest.raises(UnsupportedSpeechLanguageError):
        engine.transcribe(np.zeros(16_000, np.float32), 16_000, language="es")
    assert stub.calls == []


def _result(confidence: float = 0.9, word_timings=None) -> SpeechToTextResult:
    return SpeechToTextResult(text="a b", confidence=confidence, language="en", engine="test", word_timings=word_timings)


@pytest.mark.parametrize("confidence", [0.0, -0.1, 1.0001, float("nan")])
def test_contract_check_rejects_out_of_range_confidence(confidence: float) -> None:
    with pytest.raises(SpeechToTextResultContractError):
        checked_speech_to_text_result(_result(confidence))


def test_contract_check_accepts_monotonic_word_timings_inside_clip() -> None:
    timings = (WordTiming("a", 100, 200, 0.9), WordTiming("b", 200, 350))
    result = _result(word_timings=timings)
    assert checked_speech_to_text_result(result, clip_start_ns=100, clip_end_ns=400) is result


@pytest.mark.parametrize(
    "timings",
    [
        (WordTiming("a", 200, 100),),
        (WordTiming("a", 100, 300), WordTiming("b", 250, 400)),
        (WordTiming("a", 50, 100),),
        (WordTiming("a", 100, 500),),
        (WordTiming("a", 100, 200, 0.0),),
    ],
)
def test_contract_check_rejects_invalid_word_timings(timings) -> None:
    with pytest.raises(SpeechToTextResultContractError):
        checked_speech_to_text_result(_result(word_timings=timings), clip_start_ns=100, clip_end_ns=400)
