"""MMB3 0x0040 / 0x0080 section decode parity (use-case plan 4A).

The fixture is written by the firmware host test
(``test_node_protocol_sections.cpp --write``) and also read by
``minimappr-core/src/binary_frame_sections_tests.rs`` and the sidecar's
``envelope_frame_sections_tests.rs``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from minimappr.api.binary_ingest import parse_binary_ingest_payload
from minimappr.api.binary_ingest_sections import (
    LEGACY_PCM16_AUDIO_SAMPLE_FORMAT,
    POSITION_FIX_HAS_BAKED_HEADING_FLAG,
    POSITION_FIX_SECTION_BYTES,
    REPORTED_POSITION_FIX_METADATA_KEY,
    AudioSampleFormat,
    ReportedPositionFix,
    decode_audio_sample_format_section,
    decode_position_fix_section,
)
from minimappr.models import GeoPoint, NodeType
from minimappr.sim.binary_ingest_encoder import (
    BinaryIngestFrame,
    BinaryIngestNodeHeader,
    encode_binary_ingest_payload,
)

pytestmark = pytest.mark.parity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "mmb3_frame_section_parity_cases.json"
SAMPLE_TOLERANCE = 1e-12
FIXTURE_CASES = json.loads(FIXTURE_PATH.read_text())["cases"]


def _expected_sample_format(expected: dict | None) -> AudioSampleFormat | None:
    if expected is None:
        return None
    sample_format = AudioSampleFormat(
        bits_per_sample=expected["bits_per_sample"],
        gain_shift_bits=expected["gain_shift_bits"],
        flags=expected["flags"],
    )
    assert sample_format.tpdf_dither is expected["tpdf_dither"]
    return sample_format


def test_fixture_has_the_nine_firmware_cases() -> None:
    assert len(FIXTURE_CASES) == 9


@pytest.mark.parametrize("case", FIXTURE_CASES, ids=[case["name"] for case in FIXTURE_CASES])
def test_fixture_case_decodes_to_firmware_values(case: dict) -> None:
    payload = parse_binary_ingest_payload(bytes.fromhex(case["payload_hex"]))
    assert len(payload.buffered_frames) == len(case["frames"])
    for buffered, expected in zip(payload.buffered_frames, case["frames"], strict=True):
        assert buffered.frame.sequence == expected["sequence"]
        assert buffered.frame.channels == expected["channels"]
        assert buffered.frame.samples_per_channel == expected["samples_per_channel"]
        assert buffered.audio_sample_format == _expected_sample_format(expected["audio_sample_format"])
        expected_fix = expected["position_fix"]
        if expected_fix is None:
            assert buffered.reported_position_fix is None
        else:
            assert buffered.reported_position_fix is not None
            assert buffered.reported_position_fix.as_json() == expected_fix
            assert buffered.reported_position_fix.has_fix is (expected_fix["latitude_deg"] is not None)
        interleaved = buffered.decoded_audio.T.reshape(-1).astype(np.float64)
        np.testing.assert_allclose(interleaved, expected["expected_samples"], rtol=0.0, atol=SAMPLE_TOLERANCE)

    first_fix = next((frame["position_fix"] for frame in case["frames"] if frame["position_fix"]), None)
    if first_fix is None:
        assert payload.reported_position_fix is None
        assert REPORTED_POSITION_FIX_METADATA_KEY not in payload.node.metadata
    else:
        assert payload.reported_position_fix.as_json() == first_fix
        assert payload.node.metadata[REPORTED_POSITION_FIX_METADATA_KEY] == first_fix


@pytest.mark.parametrize("case", FIXTURE_CASES, ids=[case["name"] for case in FIXTURE_CASES])
def test_section_encoders_round_trip_fixture_values(case: dict) -> None:
    for buffered in parse_binary_ingest_payload(bytes.fromhex(case["payload_hex"])).buffered_frames:
        if buffered.audio_sample_format is not None:
            encoded = buffered.audio_sample_format.encode_section()
            assert decode_audio_sample_format_section(encoded) == buffered.audio_sample_format
        if buffered.reported_position_fix is not None:
            encoded = buffered.reported_position_fix.encode_section()
            assert decode_position_fix_section(encoded) == buffered.reported_position_fix


def test_clear_flag_decodes_to_none_even_with_nonzero_bytes() -> None:
    section = bytearray(b"\xab" * POSITION_FIX_SECTION_BYTES)
    section[0:2] = POSITION_FIX_HAS_BAKED_HEADING_FLAG.to_bytes(2, "little")
    fix = decode_position_fix_section(bytes(section))
    assert not fix.has_fix
    assert fix.latitude_deg is None and fix.hdop is None and fix.satellites_used is None
    assert fix.baked_heading_deg is not None


@pytest.mark.parametrize(
    "payload",
    [bytes([16, 0, 0]), bytes([20, 0, 0, 0]), bytes([16, 16, 0, 0])],
)
def test_malformed_sample_format_sections_are_rejected(payload: bytes) -> None:
    with pytest.raises(ValueError):
        decode_audio_sample_format_section(payload)


def test_non_finite_position_fix_floats_decode_as_absent_like_the_rust_json() -> None:
    import struct

    section = struct.pack("<HddfffBBf", 0x7F, float("nan"), float("inf"), float("nan"), 1.2, float("-inf"), 7, 1, 90.0)
    fix = decode_position_fix_section(section)
    assert fix.latitude_deg is None and fix.longitude_deg is None and fix.altitude_msl_m is None
    assert fix.horizontal_accuracy_m is None
    assert fix.hdop == pytest.approx(1.2) and fix.satellites_used == 7 and fix.baked_heading_deg == 90.0
    # Node metadata must stay strict-JSON encodable (sidecar_json_http uses allow_nan=False).
    json.dumps(fix.as_json(), allow_nan=False)


def test_malformed_position_fix_section_is_rejected() -> None:
    with pytest.raises(ValueError):
        decode_position_fix_section(bytes(POSITION_FIX_SECTION_BYTES - 1))


def _sim_node() -> BinaryIngestNodeHeader:
    return BinaryIngestNodeHeader(
        node_id="sim-sections",
        node_type=NodeType.SIRITH_TETRA,
        sensor_offsets_m=[(0.0, 0.0, 0.0), (0.05, 0.0, 0.0)],
        position_geo=GeoPoint(lat=47.6, lon=-122.3, alt_m=10.0),
    )


@pytest.mark.parametrize(
    "sample_format",
    [
        AudioSampleFormat(bits_per_sample=24, gain_shift_bits=0, flags=0),
        AudioSampleFormat(bits_per_sample=24, gain_shift_bits=3, flags=0),
        AudioSampleFormat(bits_per_sample=16, gain_shift_bits=4, flags=1),
    ],
)
def test_sim_encoder_emits_both_sections_that_the_parser_reads_back(sample_format: AudioSampleFormat) -> None:
    rng = np.random.default_rng(7)
    # Stay inside the shifted full scale so nothing clips.
    headroom = 0.9 / (2**sample_format.gain_shift_bits)
    samples = rng.uniform(-headroom, headroom, size=(2, 64))
    position_fix = ReportedPositionFix(
        flags=0x77,
        latitude_deg=47.62051234567891,
        longitude_deg=-122.3493123456789,
        altitude_msl_m=56.25,
        hdop=0.875,
        horizontal_accuracy_m=None,
        satellites_used=11,
        gga_fix_quality=2,
        baked_heading_deg=120.5,
    )
    frames = [
        BinaryIngestFrame(
            channels_first_samples=samples[:, :32],
            start_time_ns=1_000_000_000,
            sample_rate_hz=48_000,
            start_sample_index=0,
            sequence=1,
            temperature_c=21.5,
            audio_sample_format=sample_format,
            reported_position_fix=position_fix,
        ),
        BinaryIngestFrame(
            channels_first_samples=samples[:, 32:],
            start_time_ns=1_000_666_667,
            sample_rate_hz=48_000,
            start_sample_index=32,
            sequence=2,
            audio_sample_format=sample_format,
        ),
    ]
    payload = parse_binary_ingest_payload(encode_binary_ingest_payload(_sim_node(), frames, format_version=3))
    assert payload.reported_position_fix == position_fix
    assert payload.buffered_frames[1].reported_position_fix is None
    assert payload.buffered_frames[0].environment.temperature_c == pytest.approx(21.5)
    decoded = np.concatenate([buffered.decoded_audio for buffered in payload.buffered_frames], axis=1)
    quantum = 2.0 ** -(sample_format.bits_per_sample - 1 + sample_format.gain_shift_bits)
    np.testing.assert_allclose(decoded, samples, rtol=0.0, atol=quantum)
    for buffered in payload.buffered_frames:
        assert buffered.audio_sample_format == sample_format


def test_sim_encoder_without_sections_is_legacy_pcm16() -> None:
    samples = np.linspace(-0.5, 0.5, 32).reshape(2, 16)
    frame = BinaryIngestFrame(
        channels_first_samples=samples, start_time_ns=1, sample_rate_hz=16_000, start_sample_index=0, sequence=1
    )
    legacy = encode_binary_ingest_payload(_sim_node(), [frame], format_version=3)
    explicit = encode_binary_ingest_payload(
        _sim_node(),
        [
            BinaryIngestFrame(
                channels_first_samples=samples,
                start_time_ns=1,
                sample_rate_hz=16_000,
                start_sample_index=0,
                sequence=1,
                audio_sample_format=LEGACY_PCM16_AUDIO_SAMPLE_FORMAT,
            )
        ],
        format_version=3,
    )
    parsed_legacy = parse_binary_ingest_payload(legacy)
    parsed_explicit = parse_binary_ingest_payload(explicit)
    assert parsed_legacy.buffered_frames[0].audio_sample_format is None
    assert len(explicit) == len(legacy) + 2 + 4  # one length-prefixed 4-byte section
    np.testing.assert_array_equal(
        parsed_legacy.buffered_frames[0].decoded_audio, parsed_explicit.buffered_frames[0].decoded_audio
    )


def test_v2_encoder_refuses_wave4_sections() -> None:
    frame = BinaryIngestFrame(
        channels_first_samples=np.zeros((1, 4)),
        start_time_ns=1,
        sample_rate_hz=16_000,
        start_sample_index=0,
        sequence=1,
        audio_sample_format=AudioSampleFormat(bits_per_sample=24, gain_shift_bits=0, flags=0),
    )
    with pytest.raises(ValueError):
        encode_binary_ingest_payload(_sim_node(), [frame], format_version=2)
