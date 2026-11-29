"""Direct ONNX Moonshine decoding tests without model downloads."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.classifiers.moonshine_stt import MoonshineTranscriber


class _EncoderSession:
    def run(self, _outputs, inputs):
        assert inputs["input_values"].shape == (1, 16_000)
        return [np.ones((1, 2, 4), dtype=np.float32)]


class _Output:
    def __init__(self, name: str) -> None:
        self.name = name


class _DecoderSession:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def get_outputs(self):
        return [_Output("logits"), _Output("present.0.decoder.key")]

    def run(self, _outputs, inputs):
        self.calls.append(inputs)
        logits = np.full((1, 1, 5), -100.0, dtype=np.float32)
        logits[0, 0, 3 if len(self.calls) == 1 else 2] = 1.0
        return [logits, np.ones((1, 1, len(self.calls), 1), dtype=np.float32)]


class _Tokenizer:
    def batch_decode(self, tokens, skip_special_tokens):
        assert skip_special_tokens is True
        assert tokens.tolist() == [[1, 3, 2]]
        return ["  drone overhead  "]


def _build_transcriber() -> tuple[MoonshineTranscriber, _DecoderSession]:
    transcriber = MoonshineTranscriber.__new__(MoonshineTranscriber)
    transcriber._encoder_session = _EncoderSession()
    decoder = _DecoderSession()
    transcriber._decoder_session = decoder
    transcriber._tokenizer = _Tokenizer()
    transcriber._eos_token_id = 2
    transcriber._decoder_start_token_id = 1
    transcriber._decoder_layers = 1
    transcriber._key_value_heads = 1
    transcriber._key_value_dimension = 1
    transcriber._max_positions = 32
    return transcriber, decoder


def test_direct_onnx_transcriber_resamples_decodes_and_stops_at_eos() -> None:
    transcriber, decoder = _build_transcriber()

    text = transcriber.transcribe(np.ones(8_000, dtype=np.float32), sample_rate_hz=8_000)

    assert text == "drone overhead"
    assert len(decoder.calls) == 2
    assert bool(decoder.calls[0]["use_cache_branch"].item()) is False
    assert bool(decoder.calls[1]["use_cache_branch"].item()) is True
    assert decoder.calls[1]["past_key_values.0.decoder.key"].shape[-2] == 1


def test_direct_onnx_transcriber_accepts_single_channel_buffer_extraction() -> None:
    transcriber, decoder = _build_transcriber()

    text = transcriber.transcribe(np.ones((1, 8_000), dtype=np.float32), sample_rate_hz=8_000)

    assert text == "drone overhead"
    assert len(decoder.calls) == 2


def test_decode_keeps_chosen_token_log_probabilities_for_confidence() -> None:
    transcriber, _decoder = _build_transcriber()

    decode_result = transcriber.decode(np.ones(8_000, dtype=np.float32), sample_rate_hz=8_000)

    assert decode_result.text == "drone overhead"
    assert decode_result.reached_end_of_sequence is True
    assert decode_result.final_step_end_of_sequence_log_probability is None
    # Stub logits put ~all mass on the chosen token: log-probabilities ~0, EOS ~-101 at step 0.
    assert len(decode_result.chosen_token_log_probabilities) == 2
    assert all(-1e-6 < value <= 0.0 for value in decode_result.chosen_token_log_probabilities)
    assert decode_result.first_step_end_of_sequence_log_probability < -50.0


def test_empty_audio_keeps_legacy_empty_text_and_decode_raises() -> None:
    transcriber, decoder = _build_transcriber()

    assert transcriber.transcribe(np.zeros(0, dtype=np.float32), sample_rate_hz=16_000) == ""
    with pytest.raises(ValueError):
        transcriber.decode(np.zeros(0, dtype=np.float32), sample_rate_hz=16_000)
    assert decoder.calls == []
