"""Moonshine engine on real audio: confidence, WER and word timings (C3 S2 acceptance).

Needs the cached Moonshine ONNX snapshot (git-ignored ``data/models/huggingface``);
skips when it is absent. Never downloads (``local_files_only``).
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import numpy as np
import pytest

soundfile = pytest.importorskip("soundfile")
pytest.importorskip("onnxruntime")
pytest.importorskip("transformers")
pytest.importorskip("huggingface_hub")

from minimappr.classifiers.moonshine_stt import MoonshineUnavailableError  # noqa: E402
from minimappr.classifiers.speech_to_text_engines import (  # noqa: E402
    SpeechToTextEngineBuildRequest,
    build_speech_to_text_engine,
    checked_speech_to_text_result,
)

ROOM_AUDIO_DIR = Path(__file__).parent / "fixtures" / "room_audio"
MODEL_ID = "onnx-community/moonshine-base-ONNX"
_MAIN_CHECKOUT_MODEL_CACHE = Path("/Users/colincatlin/Documents-NoCloud/MinimapPR/data/models/huggingface")
_REPO_MODEL_CACHE = Path(__file__).resolve().parents[1] / "data" / "models" / "huggingface"
# Clean read speech: Moonshine-base measured 0.04 / 0.07 WER on these clips.
CLEAN_SPEECH_MAX_WORD_ERROR_RATE = 0.15
NOISE_SEED = 20261129


def _model_cache_dir() -> Path:
    for candidate in (_REPO_MODEL_CACHE, _MAIN_CHECKOUT_MODEL_CACHE):
        if (candidate / "models--onnx-community--moonshine-base-ONNX").is_dir():
            return candidate
    pytest.skip("Moonshine ONNX snapshot not cached under data/models/huggingface")


@pytest.fixture(scope="module")
def moonshine_engine():
    engine = build_speech_to_text_engine(
        SpeechToTextEngineBuildRequest(
            engine_key="moonshine", model_id=MODEL_ID, model_cache_dir=_model_cache_dir(), local_files_only=True
        )
    )
    try:
        engine.load()
    except MoonshineUnavailableError as exc:
        pytest.skip(f"Moonshine model unavailable: {exc}")
    return engine


def _speech_clips() -> list[dict]:
    manifest = tomllib.loads((ROOM_AUDIO_DIR / "manifest.toml").read_text())
    return [clip for clip in manifest["clip"] if clip["role"] == "speech"]


def _load(file_name: str) -> tuple[np.ndarray, int]:
    samples, sample_rate_hz = soundfile.read(ROOM_AUDIO_DIR / file_name, dtype="float32")
    return samples, int(sample_rate_hz)


def _words(text: str) -> list[str]:
    # Manifest rule: lower-case, strip punctuation, "o'er" is one word.
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).replace("'", "").split()


def word_error_rate(reference: str, hypothesis: str) -> float:
    reference_words, hypothesis_words = _words(reference), _words(hypothesis)
    previous_row = list(range(len(hypothesis_words) + 1))
    for reference_index, reference_word in enumerate(reference_words, start=1):
        current_row = [reference_index]
        for hypothesis_index, hypothesis_word in enumerate(hypothesis_words, start=1):
            current_row.append(
                min(
                    previous_row[hypothesis_index] + 1,
                    current_row[hypothesis_index - 1] + 1,
                    previous_row[hypothesis_index - 1] + (reference_word != hypothesis_word),
                )
            )
        previous_row = current_row
    return previous_row[-1] / max(1, len(reference_words))


@pytest.mark.parametrize("clip", _speech_clips(), ids=lambda clip: clip["talker_id"])
def test_clean_speech_transcribes_with_high_confidence(moonshine_engine, clip) -> None:
    samples, sample_rate_hz = _load(clip["file"])
    result = checked_speech_to_text_result(moonshine_engine.transcribe(samples, sample_rate_hz, language="en"))
    error_rate = word_error_rate(clip["transcript"], result.text)
    print(f"{clip['talker_id']}: WER={error_rate:.3f} confidence={result.confidence:.3f} text={result.text!r}")
    assert error_rate <= CLEAN_SPEECH_MAX_WORD_ERROR_RATE
    assert 0.0 < result.confidence <= 1.0
    assert result.word_timings is None  # Moonshine has no alignment: never fabricated
    assert result.engine == "moonshine" and result.language == "en"


def test_noise_music_and_degraded_speech_score_below_clean_speech(moonshine_engine) -> None:
    rng = np.random.default_rng(NOISE_SEED)
    clean_confidences = []
    for clip in _speech_clips():
        samples, sample_rate_hz = _load(clip["file"])
        clean_confidences.append(moonshine_engine.transcribe(samples, sample_rate_hz, language="en").confidence)
    talker_samples, sample_rate_hz = _load(_speech_clips()[0]["file"])
    music_samples, music_rate_hz = _load("music_goldberg_aria_katz.wav")
    speech_power_rms = float(np.std(talker_samples))
    garbage_inputs = {
        "white_noise": ((0.1 * rng.standard_normal(5 * sample_rate_hz)).astype(np.float32), sample_rate_hz),
        "music": (music_samples, music_rate_hz),
        "reversed_speech": (talker_samples[::-1].copy(), sample_rate_hz),
        "speech_at_minus_10_db_snr": (
            (talker_samples + rng.standard_normal(talker_samples.size) * speech_power_rms * 10 ** 0.5).astype(
                np.float32
            ),
            sample_rate_hz,
        ),
    }
    lowest_clean_confidence = min(clean_confidences)
    for name, (samples, rate_hz) in garbage_inputs.items():
        result = checked_speech_to_text_result(moonshine_engine.transcribe(samples, rate_hz, language="en"))
        print(f"{name}: confidence={result.confidence:.3f} text={result.text!r}")
        assert result.confidence < lowest_clean_confidence, name
