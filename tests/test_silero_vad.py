"""Silero VAD wrapper: model lookup tiers, streaming resampler timing, per-stream state."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from minimappr.classifiers.silero_vad import (
    MODEL_LOOKUP_TIER_CONFIGURED,
    MODEL_LOOKUP_TIER_ENVIRONMENT,
    MODEL_LOOKUP_TIER_USER_CACHE,
    SILERO_VAD_DEFAULT_CONFIGURED_PATH,
    SILERO_VAD_MODEL_PATH_ENVIRONMENT_VARIABLE,
    SileroVadInferenceConfig,
    SileroVadModel,
    SileroVadModelUnavailableError,
    StreamingRationalResampler,
    resolve_silero_vad_model_path,
)
from tests.speech_vad_test_support import load_silero_model_or_skip

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def isolated_lookup(tmp_path, monkeypatch):
    """No env var, cwd without data/models, empty cache dir."""
    monkeypatch.delenv(SILERO_VAD_MODEL_PATH_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.chdir(tmp_path)
    cache_directory = tmp_path / "cache"
    cache_directory.mkdir()
    return tmp_path, cache_directory


def test_environment_variable_wins(isolated_lookup, monkeypatch):
    root, cache_directory = isolated_lookup
    model = root / "env_model.onnx"
    model.write_bytes(b"x")
    (cache_directory / "silero_vad.onnx").write_bytes(b"x")
    monkeypatch.setenv(SILERO_VAD_MODEL_PATH_ENVIRONMENT_VARIABLE, str(model))
    resolved = resolve_silero_vad_model_path(user_cache_directory=cache_directory)
    assert resolved.path == model and resolved.lookup_tier == MODEL_LOOKUP_TIER_ENVIRONMENT


def test_environment_variable_pointing_nowhere_raises(isolated_lookup, monkeypatch):
    root, cache_directory = isolated_lookup
    monkeypatch.setenv(SILERO_VAD_MODEL_PATH_ENVIRONMENT_VARIABLE, str(root / "missing.onnx"))
    with pytest.raises(SileroVadModelUnavailableError):
        resolve_silero_vad_model_path(user_cache_directory=cache_directory)


def test_configured_relative_path_resolves_against_cwd(isolated_lookup):
    root, cache_directory = isolated_lookup
    (root / "data" / "models").mkdir(parents=True)
    (root / SILERO_VAD_DEFAULT_CONFIGURED_PATH).write_bytes(b"x")
    resolved = resolve_silero_vad_model_path(user_cache_directory=cache_directory)
    assert resolved.lookup_tier == MODEL_LOOKUP_TIER_CONFIGURED
    assert resolved.path == root / SILERO_VAD_DEFAULT_CONFIGURED_PATH


def test_default_path_falls_through_to_user_cache(isolated_lookup):
    _root, cache_directory = isolated_lookup
    if (REPOSITORY_ROOT / SILERO_VAD_DEFAULT_CONFIGURED_PATH).is_file():
        pytest.skip("repo has data/models/silero_vad.onnx; the cache tier is unreachable here")
    (cache_directory / "silero_vad.onnx").write_bytes(b"x")
    resolved = resolve_silero_vad_model_path(user_cache_directory=cache_directory)
    assert resolved.lookup_tier == MODEL_LOOKUP_TIER_USER_CACHE


def test_explicit_non_default_path_is_never_swapped_for_cache(isolated_lookup):
    root, cache_directory = isolated_lookup
    (cache_directory / "silero_vad.onnx").write_bytes(b"x")
    with pytest.raises(SileroVadModelUnavailableError, match="searched"):
        resolve_silero_vad_model_path(root / "elsewhere.onnx", user_cache_directory=cache_directory)


@pytest.mark.parametrize("input_rate_hz", [48_000, 44_100, 32_000, 24_000, 16_000, 8_000])
def test_resampler_output_matches_reported_input_positions(input_rate_hz):
    """Streaming in random chunks; output m equals the signal at the input
    position the resampler reports (so group delay is accounted for)."""
    resampler = StreamingRationalResampler(input_rate_hz, 16_000, SileroVadInferenceConfig())
    tone_hz = 440.0
    signal = np.sin(2 * np.pi * tone_hz * np.arange(2 * input_rate_hz) / input_rate_hz).astype(np.float32)
    rng = np.random.default_rng(3)
    outputs, offset = [], 0
    while offset < signal.size:
        size = int(rng.integers(1, 4000))
        outputs.append(resampler.process(signal[offset : offset + size]))
        offset += size
    resampled = np.concatenate(outputs)
    assert abs(resampled.size - 32_000) <= 1
    positions = np.array([resampler.output_index_to_input_position(index) for index in range(resampled.size)])
    expected = np.sin(2 * np.pi * tone_hz * positions / input_rate_hz)
    settled = slice(2000, resampled.size)
    assert np.max(np.abs(resampled[settled] - expected[settled])) < 2e-3


def test_resampler_is_chunking_invariant():
    signal = np.random.default_rng(4).standard_normal(48_000).astype(np.float32)
    whole = StreamingRationalResampler(48_000, 16_000, SileroVadInferenceConfig()).process(signal)
    chunked_resampler = StreamingRationalResampler(48_000, 16_000, SileroVadInferenceConfig())
    chunked = np.concatenate([chunked_resampler.process(signal[i : i + 777]) for i in range(0, signal.size, 777)])
    np.testing.assert_allclose(chunked, whole, atol=1e-5)


def test_streams_keep_independent_state_and_chunking_does_not_matter():
    model = load_silero_model_or_skip()
    rng = np.random.default_rng(5)
    audio = (rng.standard_normal(48_000 * 2) * 0.05).astype(np.float32)
    reference = model.speech_probabilities(model.new_stream(48_000), audio).probabilities
    first, second = model.new_stream(48_000), model.new_stream(48_000)
    other_audio = (rng.standard_normal(48_000 * 2) * 0.3).astype(np.float32)
    collected = []
    # Interleave a second stream with different audio: it must not leak into the first.
    for start in range(0, audio.size, 4_800):
        collected.append(model.speech_probabilities(first, audio[start : start + 4_800]).probabilities)
        model.speech_probabilities(second, other_audio[start : start + 4_800])
    np.testing.assert_allclose(np.concatenate(collected), reference, atol=1e-5)
    assert reference.size == (2 * 16_000) // 512
    assert np.all((reference >= 0.0) & (reference <= 1.0))



def test_input_gain_is_applied_before_the_model():
    """Default +input_gain_db on capture-level audio == no gain on the same audio pre-scaled."""
    model = load_silero_model_or_skip()
    gain_db = SileroVadInferenceConfig().input_gain_db
    unity_model = SileroVadModel(model.model_path, SileroVadInferenceConfig(input_gain_db=0.0))
    capture_level = (np.random.default_rng(9).standard_normal(48_000) * 1e-3).astype(np.float32)
    gained = model.speech_probabilities(model.new_stream(48_000), capture_level).probabilities
    pre_scaled = capture_level * np.float32(10.0 ** (gain_db / 20.0))
    reference = unity_model.speech_probabilities(unity_model.new_stream(48_000), pre_scaled).probabilities
    np.testing.assert_allclose(gained, reference, atol=1e-5)

def test_fetch_script_pin_matches_resolved_model(monkeypatch):
    load_silero_model_or_skip()
    spec = importlib.util.spec_from_file_location("fetch_silero_vad", REPOSITORY_ROOT / "scripts" / "fetch_silero_vad.py")
    fetch_module = importlib.util.module_from_spec(spec)
    # Registered first: the script's dataclasses resolve their module by name.
    monkeypatch.setitem(sys.modules, "fetch_silero_vad", fetch_module)
    spec.loader.exec_module(fetch_module)
    resolved = resolve_silero_vad_model_path()
    assert fetch_module.file_matches_pin(resolved.path, fetch_module.PINNED_SILERO_VAD_MODEL)
