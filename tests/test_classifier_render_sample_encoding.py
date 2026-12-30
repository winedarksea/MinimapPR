"""Plan 4E: f32le classifier renders, helper encoding negotiation, pcm24le raw
frames and dithered listening writers (Python side; Rust twins read the same
fixtures)."""

from __future__ import annotations

import base64
import json
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.api.journal_reader import JournalPayloadHandle
from minimappr.api.rust_dsp_manifests import _decode_classifier_render_audio
from minimappr.core.server_sample_encoding_sidecar_environment import (
    server_sample_encoding_sidecar_environment,
)
from minimappr.models import ClassificationResult
from minimappr.sidecar_classifier_helper import decode_request_audio
from minimappr.sidecar_classifier_helper_protocol import (
    ClassifierHelperProtocolError,
    parse_classifier_helper_request,
)
from minimappr.sidecar_classifier_helper_sample_encoding import (
    capabilities_response,
    is_capabilities_query,
)
from minimappr.utils.audio import write_wav_mono
from minimappr.utils.pcm_sample_codec import (
    PcmSampleEncoding,
    decode_interleaved_channels_b64,
    encode_interleaved_channels,
    encode_pcm_samples,
    listening_pcm16le_bytes,
)

pytestmark = pytest.mark.parity

FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures" / "classifier_helper_sample_encoding_cases.json").read_text()
)


def test_helper_answers_the_capabilities_query_as_the_fixture_says() -> None:
    query = FIXTURE["capabilities_query"]
    assert is_capabilities_query(query)
    assert capabilities_response(query["request_id"]) == FIXTURE["helper_capabilities_response"]
    assert not is_capabilities_query({"request_id": 1, "sample_rate_hz": 48000, "pcm16le_b64": ""})


@pytest.mark.parametrize("case", FIXTURE["request_cases"], ids=lambda case: case["name"])
def test_helper_decodes_the_sidecar_request(case: dict) -> None:
    request = parse_classifier_helper_request(case["expect_request"])
    assert request.sample_encoding is PcmSampleEncoding(case["wire_encoding"])
    audio = decode_request_audio(request)
    assert audio.dtype == np.float32
    assert audio.astype(np.float64).tolist() == case["expect_decoded"]


def test_v2_options_and_f32le_compose() -> None:
    request = parse_classifier_helper_request(
        {
            "request_id": 3,
            "sample_encoding": "f32le",
            "samples_b64": base64.b64encode(np.array([0.25], dtype="<f4").tobytes()).decode(),
            "sample_rate_hz": 48000,
            "protocol_version": 2,
            "score_pooling": "max_over_frames",
            "include_segment_rows": True,
        }
    )
    assert request.protocol_version == 2
    assert decode_request_audio(request).tolist() == [0.25]


def test_unknown_or_incomplete_sample_encodings_are_errors() -> None:
    with pytest.raises(ClassifierHelperProtocolError):
        parse_classifier_helper_request({"request_id": 1, "sample_rate_hz": 1, "sample_encoding": "f64le"})
    request = parse_classifier_helper_request({"request_id": 1, "sample_rate_hz": 1, "sample_encoding": "f32le"})
    with pytest.raises(ValueError):
        decode_request_audio(request)


def _render_payload(sample_format: str, sample_count: int) -> dict:
    return {"sample_format": sample_format, "channels": 1, "sample_count": sample_count}


def test_f32le_classifier_render_manifest_decodes_unquantised() -> None:
    samples = np.array([1.0e-6, -0.3, 0.75], dtype=np.float32)
    raw_b64 = base64.b64encode(encode_pcm_samples(samples, PcmSampleEncoding.F32LE)).decode()
    handle = JournalPayloadHandle.from_mapping(
        {
            "journal_epoch": 0,
            "segment_id": "derived-mem-x",
            "stream_key": "node",
            "payload_offset_bytes": 0,
            "payload_length_bytes": 12,
            "segment_path": "",
        },
        journal_streams_dir=None,
    )
    decoded = _decode_classifier_render_audio(handle, _render_payload("f32le", 3), raw_b64)
    np.testing.assert_array_equal(decoded, samples)
    legacy_b64 = base64.b64encode(np.array([16384], dtype="<i2").tobytes()).decode()
    assert _decode_classifier_render_audio(handle, _render_payload("pcm16le", 1), legacy_b64).tolist() == [0.5]
    with pytest.raises(ValueError):
        _decode_classifier_render_audio(handle, _render_payload("mp3", 1), legacy_b64)


def test_pcm24le_raw_frames_keep_24_bit_resolution() -> None:
    channels = np.array([[3 / 8388608, -0.5], [0.25, -3 / 8388608]], dtype=np.float32)
    raw_b64 = base64.b64encode(encode_interleaved_channels(channels, PcmSampleEncoding.PCM24LE)).decode()
    np.testing.assert_array_equal(decode_interleaved_channels_b64(raw_b64, 2, PcmSampleEncoding.PCM24LE), channels)


def test_listening_writer_dithers_instead_of_truncating(tmp_path: Path) -> None:
    # 0.4 LSB tone: truncation (and rounding) erase it, dither keeps it on average.
    sample_count = 48_000
    tone = (0.4 / 32768.0) * np.sin(2 * np.pi * np.arange(sample_count) / 48.0)
    path = tmp_path / "clip.wav"
    write_wav_mono(path, tone.astype(np.float32), 48_000)
    with wave.open(str(path), "rb") as wav:
        levels = np.frombuffer(wav.readframes(sample_count), dtype="<i2").astype(np.float64)
    assert np.count_nonzero(levels) > 0
    gain = float(np.dot(levels / 32768.0, tone) / np.dot(tone, tone))
    assert abs(gain - 1.0) < 0.1
    # A full-scale negative value is no longer clipped to -32767 by truncation.
    assert np.frombuffer(listening_pcm16le_bytes(np.array([-1.0, 0.5])), dtype="<i2")[0] in (-32768, -32767)


class _AudioEchoClassifier:
    """Labels a render with its sample count and first sample."""

    def classify(self, samples: np.ndarray, sample_rate_hz: int) -> ClassificationResult:
        return ClassificationResult(label=f"{samples.size}:{float(samples[0])!r}", confidence=0.5, scores={}, features={})

    def close(self) -> None:
        pass


def test_helper_process_loop_answers_capabilities_then_both_encodings(monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    import minimappr.sidecar_classifier_helper as helper

    monkeypatch.setattr(helper.Settings, "from_env", classmethod(lambda cls: None))
    monkeypatch.setattr(helper, "create_clip_kind_routed_classifier", lambda settings: _AudioEchoClassifier())
    f32_b64 = base64.b64encode(np.array([1.0e-6, 0.5], dtype="<f4").tobytes()).decode()
    pcm16_b64 = base64.b64encode(np.array([16384], dtype="<i2").tobytes()).decode()
    lines = [
        {"request_id": 1, "capabilities_query": True},
        {"request_id": 2, "sample_encoding": "f32le", "samples_b64": f32_b64, "sample_rate_hz": 48000},
        {"request_id": 3, "pcm16le_b64": pcm16_b64, "sample_rate_hz": 48000},
    ]
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(json.dumps(line) + "\n" for line in lines)))
    output = io.StringIO()
    monkeypatch.setattr("sys.stdout", output)
    helper.main()
    responses = [json.loads(line) for line in output.getvalue().splitlines()]
    assert responses[0] == {"request_id": 1, "sample_encodings": ["pcm16le", "f32le"]}
    assert responses[1]["label"] == f"2:{float(np.float32(1.0e-6))!r}"
    assert responses[2]["label"] == "1:0.5"


def test_sidecar_environment_forwards_both_flags_default_off() -> None:
    assert server_sample_encoding_sidecar_environment(SimpleNamespace()) == {
        "MINIMAPPR_CLASSIFIER_RENDER_F32LE_ENABLED": "false",
        "MINIMAPPR_RAW_AUDIO_FRAME_PCM24LE_ENABLED": "false",
    }
    enabled = SimpleNamespace(classifier_render_f32le_enabled=True, raw_audio_frame_pcm24le_enabled=True)
    assert set(server_sample_encoding_sidecar_environment(enabled).values()) == {"true"}
