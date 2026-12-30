"""PCM sample codec: Python side of the shared parity fixture (plan 4E)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.utils.pcm_sample_codec import (
    PcmSampleCodecError,
    PcmSampleEncoding,
    TpdfDither,
    decode_interleaved_channels_b64,
    decode_pcm_samples,
    encode_interleaved_channels,
    encode_pcm_samples,
    parse_pcm_sample_encoding,
    tpdf_dither_lsb,
)

pytestmark = pytest.mark.parity

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "pcm_sample_codec_cases.json").read_text())


def _quantization(payload: dict) -> TpdfDither | None:
    if payload["kind"] == "round":
        return None
    return TpdfDither(seed=payload["seed"], first_sample_index=payload["first_sample_index"])


@pytest.mark.parametrize("case", FIXTURE["encode_cases"], ids=lambda case: case["name"])
def test_encode_cases_match_the_shared_fixture(case: dict) -> None:
    encoding = parse_pcm_sample_encoding(case["encoding"])
    samples = np.asarray(case["input_samples"], dtype=np.float32)
    raw = encode_pcm_samples(samples, encoding, _quantization(case["quantization"]))
    assert raw.hex() == case["expected_hex"]
    np.testing.assert_array_equal(decode_pcm_samples(raw, encoding), np.asarray(case["expected_decoded"], dtype=np.float32))


@pytest.mark.parametrize("case", FIXTURE["dither_cases"])
def test_dither_cases_match_the_shared_fixture(case: dict) -> None:
    values = tpdf_dither_lsb(case["seed"], case["first_sample_index"], len(case["expected_dither_lsb"]))
    assert values.tolist() == case["expected_dither_lsb"]


@pytest.mark.parametrize("case", FIXTURE["decode_cases"], ids=lambda case: case["name"])
def test_decode_cases_match_the_shared_fixture(case: dict) -> None:
    decoded = decode_pcm_samples(bytes.fromhex(case["hex"]), PcmSampleEncoding(case["encoding"]))
    assert decoded.astype(np.float64).tolist() == case["expected_decoded"]


@pytest.mark.parametrize("case", FIXTURE["misaligned_decode_cases"])
def test_misaligned_payloads_are_rejected(case: dict) -> None:
    with pytest.raises(PcmSampleCodecError):
        decode_pcm_samples(bytes.fromhex(case["hex"]), PcmSampleEncoding(case["encoding"]))


def test_non_finite_samples_encode_as_zero() -> None:
    raw = encode_pcm_samples(np.array([np.nan, np.inf, -np.inf], dtype=np.float32), PcmSampleEncoding.PCM16LE)
    assert raw == bytes(6)


def test_dither_is_triangular_with_zero_mean() -> None:
    draws = tpdf_dither_lsb(99, 0, 200_000)
    assert np.all(np.abs(draws) < 1.0)
    assert abs(draws.mean()) < 0.01
    assert abs(np.mean(draws**2) - 1.0 / 6.0) < 0.005


def test_interleaved_round_trip_is_frame_major() -> None:
    channels = np.array([[0.5, 0.25], [-0.5, -0.25]], dtype=np.float32)
    raw = encode_interleaved_channels(channels, PcmSampleEncoding.PCM24LE)
    assert decode_pcm_samples(raw, PcmSampleEncoding.PCM24LE).tolist() == [0.5, -0.5, 0.25, -0.25]
    restored = decode_interleaved_channels_b64(base64.b64encode(raw).decode(), 2, PcmSampleEncoding.PCM24LE)
    np.testing.assert_array_equal(restored, channels)


def test_unknown_encoding_is_an_error() -> None:
    with pytest.raises(PcmSampleCodecError):
        parse_pcm_sample_encoding("pcm8")
