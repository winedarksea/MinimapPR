"""Binary ingest payload parser.

The firmware binary endpoint keeps the existing frame/timestamp semantics but
removes JSON/base64 overhead from the audio transport. Integers are little
endian; audio samples are interleaved signed 16-bit PCM unless an MMB3 frame
carries the 0x0040 sample-format section (packed 24-bit and/or a gain shift;
``binary_ingest_sections.py``).
"""

from __future__ import annotations

import logging
import struct
from dataclasses import dataclass

import numpy as np

from minimappr.api.binary_ingest_sections import (
    AUDIO_SAMPLE_FORMAT_SECTION_BIT,
    LEGACY_PCM16_AUDIO_SAMPLE_FORMAT,
    POSITION_FIX_SECTION_BIT,
    REPORTED_POSITION_FIX_METADATA_KEY,
    AudioSampleFormat,
    ReportedPositionFix,
    decode_audio_sample_format_section,
    decode_position_fix_section,
)
from minimappr.models import (
    AudioFrameIn,
    EnvironmentSampleIn,
    GeoPoint,
    NodeSpec,
    NodeType,
    TimeQuality,
    Vec3,
)


_SUPPORTED_MAGIC_VERSIONS = {b"MMB2": 2, b"MMB3": 3}

_logger = logging.getLogger(__name__)


@dataclass(slots=True)
class BinaryBufferedFrame:
    frame: AudioFrameIn
    environment: EnvironmentSampleIn | None
    decoded_audio: np.ndarray
    # MMB3 0x0040 / 0x0080 sections of this frame; None = section absent
    # (legacy pcm16 / no position source). decoded_audio is already scaled.
    audio_sample_format: AudioSampleFormat | None = None
    reported_position_fix: ReportedPositionFix | None = None


@dataclass(slots=True)
class BinaryIngestPayload:
    node: NodeSpec
    buffered_frames: list[BinaryBufferedFrame]
    sort_by_toa: bool
    # First 0x0080 section in the upload (firmware sends it on the first frame
    # only). Also mirrored into node.metadata[REPORTED_POSITION_FIX_METADATA_KEY].
    reported_position_fix: ReportedPositionFix | None = None


class _BinaryReader:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._offset = 0

    @property
    def remaining(self) -> int:
        return len(self._payload) - self._offset

    def read(self, length: int) -> bytes:
        if length < 0 or self._offset + length > len(self._payload):
            raise ValueError("Binary ingest payload ended unexpectedly")
        start = self._offset
        self._offset += length
        return self._payload[start:self._offset]

    def unpack(self, fmt: str):
        size = struct.calcsize(fmt)
        return struct.unpack_from(fmt, self.read(size))[0]

    def u8(self) -> int:
        return self.unpack("<B")

    def u16(self) -> int:
        return self.unpack("<H")

    def u32(self) -> int:
        return self.unpack("<I")

    def u64(self) -> int:
        return self.unpack("<Q")

    def i32(self) -> int:
        return self.unpack("<i")

    def i64(self) -> int:
        return self.unpack("<q")

    def f32(self) -> float:
        return self.unpack("<f")

    def f64(self) -> float:
        return self.unpack("<d")

    def string(self) -> str:
        length = self.u8()
        return self.read(length).decode("utf-8")


def parse_binary_ingest_payload(
    raw_payload: bytes,
    *,
    fallback_position_m: Vec3 | None = None,
) -> BinaryIngestPayload:
    reader = _BinaryReader(raw_payload)
    magic = reader.read(4)
    expected_version = _SUPPORTED_MAGIC_VERSIONS.get(magic)
    if expected_version is None:
        raise ValueError("Invalid binary ingest magic")
    version = reader.u8()
    if version != expected_version:
        raise ValueError(f"Unsupported binary ingest version {version}")

    sort_by_toa = bool(reader.u8())
    frame_count = reader.u16()
    if frame_count < 1 or frame_count > 2048:
        raise ValueError("Binary ingest frame count must be between 1 and 2048")

    node = _read_node(reader, fallback_position_m=fallback_position_m)
    buffered_frames = [_read_frame(reader, version=version) for _ in range(frame_count)]
    if reader.remaining != 0:
        raise ValueError("Binary ingest payload has trailing bytes")
    reported_position_fix = next(
        (buffered.reported_position_fix for buffered in buffered_frames if buffered.reported_position_fix is not None),
        None,
    )
    if reported_position_fix is not None:
        # Metadata is outside the node-row fingerprint, so a per-batch fix does
        # not churn persistence; it carries the fix to ingest's position logic.
        node.metadata[REPORTED_POSITION_FIX_METADATA_KEY] = reported_position_fix.as_json()
    return BinaryIngestPayload(
        node=node,
        buffered_frames=buffered_frames,
        sort_by_toa=sort_by_toa,
        reported_position_fix=reported_position_fix,
    )


def _read_node(reader: _BinaryReader, *, fallback_position_m: Vec3 | None = None) -> NodeSpec:
    node_id = reader.string()
    node_type_code = reader.u8()
    try:
        node_type = (
            NodeType.POINT,        # 0
            NodeType.SIRITH_TETRA,  # 1
            NodeType.ARRAY,         # 2
            NodeType.GATEWAY,       # 3
            NodeType.SIRITH_PLANAR,  # 4 (firmware nodeTypeToBinary)
        )[node_type_code]
    except IndexError as exc:
        raise ValueError(f"Unsupported binary node type {node_type_code}") from exc

    has_geo_position = bool(reader.u8())
    position_geo = None
    if has_geo_position:
        position_geo = GeoPoint(lat=reader.f32(), lon=reader.f32(), alt_m=reader.f32())

    sensor_count = reader.u8()
    if sensor_count < 1:
        raise ValueError("Binary node must declare at least one sensor")
    sensor_offsets_m = [(reader.f32(), reader.f32(), reader.f32()) for _ in range(sensor_count)]

    capability_count = reader.u8()
    capabilities = [reader.string() for _ in range(capability_count)]
    hardware = reader.string()
    firmware = reader.string()
    gps_signal = reader.string()
    position_source = reader.string()
    boot_count = reader.u32()

    metadata = {
        "hardware": hardware or "unknown",
        "firmware": firmware or "dev",
        "boot_count": boot_count,
    }
    gps_metadata = {}
    if gps_signal:
        gps_metadata["signal"] = gps_signal
    if position_source:
        gps_metadata["position_source"] = position_source

    # Legacy-firmware compatibility: older nodes predate the always-on static
    # fallback geo descriptor and report neither position_geo nor position_m.
    # NodeSpec (and downstream _normalize_node_spec) require a position, so such
    # frames are otherwise rejected with HTTP 400 and the node never registers.
    # When a server-side fallback is configured, stamp it as a local position so
    # the node is accepted; nodes that *do* send a position are untouched.
    position_m: Vec3 | None = None
    if position_geo is None and fallback_position_m is not None:
        position_m = (
            float(fallback_position_m[0]),
            float(fallback_position_m[1]),
            float(fallback_position_m[2]),
        )
        gps_metadata.setdefault("position_source", "server_legacy_fallback")
        gps_metadata["server_position_fallback"] = True

    if gps_metadata:
        metadata["gps"] = gps_metadata

    return NodeSpec(
        id=node_id,
        node_type=node_type,
        position_m=position_m,
        position_geo=position_geo,
        sensor_offsets_m=sensor_offsets_m,
        capabilities=capabilities,
        metadata=metadata,
        properties={},
    )


def _read_frame(reader: _BinaryReader, *, version: int) -> BinaryBufferedFrame:
    start_time_ns = reader.u64()
    end_time_ns = reader.u64()
    start_sample_index = reader.u64()
    end_sample_index = reader.u64()
    sample_rate_hz = reader.u32()
    channels = reader.u8()
    audio_source_type = reader.u8() if version >= 3 else 0
    sequence = reader.u64()
    toa_ns = reader.u64()
    tor_ns = reader.u64()
    time_quality = _read_time_quality(reader.u8())
    audio_sample_format: AudioSampleFormat | None = None
    reported_position_fix: ReportedPositionFix | None = None
    if version >= 3:
        samples_per_channel = reader.u32()
        timing_diagnostics, environment, audio_sample_format, reported_position_fix = _read_v3_sections(reader)
    else:
        timing_diagnostics = _read_timing_diagnostics(reader)
        environment = _read_environment(reader)
        samples_per_channel = reader.u32()
    if version >= 3:
        timing_diagnostics["audio_source_type"] = _read_audio_source_type(audio_source_type)

    if channels < 1:
        raise ValueError("Binary frame must have at least one channel")
    if samples_per_channel < 1:
        raise ValueError("Binary frame must include at least one sample")
    expected_end_sample_index = start_sample_index + samples_per_channel
    if end_sample_index != expected_end_sample_index:
        raise ValueError("Binary frame sample indices do not match samples_per_channel")

    sample_format = audio_sample_format or LEGACY_PCM16_AUDIO_SAMPLE_FORMAT
    raw_audio = reader.read(sample_format.audio_payload_byte_count(samples_per_channel, channels))
    decoded_audio = sample_format.decode_channels_first(
        raw_audio, samples_per_channel=samples_per_channel, channels=channels
    )

    frame = AudioFrameIn(
        start_time_ns=start_time_ns,
        utc_start_ns=start_time_ns,
        utc_end_ns=end_time_ns,
        start_sample_index=start_sample_index,
        end_sample_index=end_sample_index,
        sample_rate_hz=sample_rate_hz,
        channels=channels,
        encoding="pcm16le",
        samples_per_channel=samples_per_channel,
        samples_b64="AA==",
        sequence=sequence,
        time_quality=time_quality,
        toa_ns=toa_ns,
        tor_ns=tor_ns,
        timing_diagnostics=timing_diagnostics,
        source_type="raw_sensor",
    )
    return BinaryBufferedFrame(
        frame=frame,
        environment=environment,
        decoded_audio=decoded_audio,
        audio_sample_format=audio_sample_format,
        reported_position_fix=reported_position_fix,
    )


def _read_time_quality(value: int) -> TimeQuality:
    qualities = (
        TimeQuality.GPS_LOCKED,
        TimeQuality.GPS_HOLDOVER,
        TimeQuality.NTP_DISCIPLINED,
        TimeQuality.FREE_RUNNING,
    )
    try:
        return qualities[value]
    except IndexError as exc:
        raise ValueError(f"Unsupported binary time quality {value}") from exc


def _read_audio_source_type(value: int) -> str:
    sources = ("tdm", "i2s_mono", "pdm_direct", "synthetic", "silence")
    try:
        return sources[value]
    except IndexError as exc:
        raise ValueError(f"Unsupported binary audio source type {value}") from exc


def _section_reader(reader: _BinaryReader) -> _BinaryReader:
    return _BinaryReader(reader.read(reader.u16()))


def _read_v3_sections(
    reader: _BinaryReader,
) -> tuple[dict, EnvironmentSampleIn | None, AudioSampleFormat | None, ReportedPositionFix | None]:
    section_flags = reader.u16()
    timing_diagnostics: dict = {}
    environment: EnvironmentSampleIn | None = None
    audio_sample_format: AudioSampleFormat | None = None
    reported_position_fix: ReportedPositionFix | None = None
    for bit_index in range(16):
        section_bit = 1 << bit_index
        if section_flags & section_bit == 0:
            continue
        section = _section_reader(reader)
        if section_bit == 0x0001:
            timing_diagnostics.update(_read_timing_diagnostics_v3(section))
        elif section_bit == 0x0002:
            environment = _read_environment(section)
        elif section_bit == 0x0004:
            timing_diagnostics["transport_health"] = _read_transport_health(section)
        elif section_bit == 0x0008:
            timing_diagnostics["aux_sensors"] = _read_aux_sensors(section)
        elif section_bit == 0x0010:
            timing_diagnostics["clock_holdover"] = _read_clock_holdover(section)
        elif section_bit == AUDIO_SAMPLE_FORMAT_SECTION_BIT:
            audio_sample_format = decode_audio_sample_format_section(section.read(section.remaining))
        elif section_bit == POSITION_FIX_SECTION_BIT:
            reported_position_fix = decode_position_fix_section(section.read(section.remaining))
        else:
            # Forward-compatibility: a newer firmware may set section bits this
            # server does not understand. Consume the section (it was already
            # length-delimited by _section_reader) and warn rather than raising,
            # so old servers keep ingesting audio from new nodes. The strict
            # trailing-bytes check below only applies to sections we decoded.
            _logger.warning(
                "Binary ingest: skipping unknown section 0x%04x (%d bytes)",
                section_bit,
                section.remaining,
            )
            continue
        if section.remaining != 0:
            raise ValueError(f"Binary ingest section 0x{section_bit:04x} has trailing bytes")
    return timing_diagnostics, environment, audio_sample_format, reported_position_fix


def _read_timing_diagnostics_v3(reader: _BinaryReader) -> dict:
    return {
        "gps_anchor": bool(reader.u8()),
        "pps_edge_count": reader.u32(),
        "dma_ring_slot_index": reader.u32(),
        "pps_phase_error_ns": reader.i64(),
        "estimated_ppm": reader.f64(),
        "runner_frames_captured": reader.u64(),
        "runner_frames_dropped": reader.u64(),
        "runner_continuity_violations": reader.u64(),
        "runner_publish_errors": reader.u64(),
        "runner_queue_depth": reader.u32(),
        "runner_queue_overflows": reader.u64(),
        "runner_last_publish_status": reader.i32(),
        "packet_age_us": reader.u64(),
        "runner_last_publish_failure_stage": _read_publish_failure_stage(reader.u8()),
        "runner_last_publish_lwip_error": reader.i32(),
        "runner_consecutive_publish_failures": reader.u32(),
        "runner_publish_timeout_failures": reader.u64(),
        "runner_publish_connect_or_reset_failures": reader.u64(),
        "runner_publish_dns_failures": reader.u64(),
        "runner_publish_wifi_down_failures": reader.u64(),
    }


def _read_clock_holdover(reader: _BinaryReader) -> dict:
    """Decode the 25-byte clock holdover diagnostics section (bit 0x0010).

    Layout (little-endian): u8 flags, u32 holdover_age_ms, u32 predicted_error_ns,
    f32 lt_ppm, f32 lt_ppm_sigma, f32 temp_slope_ppm_per_c, f32 temp_resid_rms_ppm.
    """
    flags = reader.u8()
    holdover_age_ms = reader.u32()
    predicted_error_ns = reader.u32()
    lt_ppm = reader.f32()
    lt_ppm_sigma = reader.f32()
    temp_slope_ppm_per_c = reader.f32()
    temp_resid_rms_ppm = reader.f32()
    return {
        "holdover_active": bool(flags & 0x01),
        "lt_valid": bool(flags & 0x02),
        "temp_model_valid": bool(flags & 0x04),
        "temp_comp_applied": bool(flags & 0x08),
        "holdover_age_ms": holdover_age_ms,
        "predicted_error_ns": predicted_error_ns,
        "lt_ppm": lt_ppm,
        "lt_ppm_sigma": lt_ppm_sigma,
        "temp_slope_ppm_per_c": temp_slope_ppm_per_c,
        "temp_resid_rms_ppm": temp_resid_rms_ppm,
    }


def _read_transport_health(reader: _BinaryReader) -> dict:
    return {
        "ring_frames_high_water": reader.u16(),
        "ring_frames_capacity": reader.u16(),
        "queue_slots_high_water": reader.u16(),
        "queue_slots_capacity": reader.u16(),
        "publish_latency_last_ms": reader.u16(),
        "publish_latency_ewma_ms": reader.u16(),
        "publish_latency_max_ms": reader.u16(),
        "wifi_rssi_dbm": struct.unpack("<b", reader.read(1))[0],
        "heap_free_bytes": reader.u32(),
        "boot_id": reader.u32(),
    }


def _read_aux_sensors(reader: _BinaryReader) -> list[dict]:
    stream_count = reader.u8()
    streams = []
    for _ in range(stream_count):
        sensor_type = reader.u8()
        values_per_sample = reader.u8()
        sample_count = reader.u16()
        first_sample_utc_ns = reader.u64()
        sample_interval_us = reader.u32()
        if values_per_sample < 1:
            raise ValueError("Aux sensor stream must include at least one value per sample")
        values = [
            reader.f32()
            for _ in range(int(values_per_sample) * int(sample_count))
        ]
        streams.append(
            {
                "sensor_type": sensor_type,
                "values_per_sample": values_per_sample,
                "sample_count": sample_count,
                "first_sample_utc_ns": first_sample_utc_ns,
                "sample_interval_us": sample_interval_us,
                "values": values,
            }
        )
    return streams


def _read_timing_diagnostics(reader: _BinaryReader) -> dict:
    if not bool(reader.u8()):
        return {}
    return {
        "gps_anchor": bool(reader.u8()),
        "pps_edge_count": reader.u32(),
        "dma_ring_slot_index": reader.u32(),
        "pps_phase_error_ns": reader.i64(),
        "estimated_ppm": reader.f64(),
        "runner_frames_captured": reader.u64(),
        "runner_frames_dropped": reader.u64(),
        "runner_continuity_violations": reader.u64(),
        "runner_publish_errors": reader.u64(),
        "runner_queue_depth": reader.u32(),
        "runner_queue_overflows": reader.u64(),
        "runner_last_publish_status": reader.i32(),
        "packet_age_us": reader.u64(),
        "runner_last_publish_failure_stage": _read_publish_failure_stage(reader.u8()),
        "runner_last_publish_lwip_error": reader.i32(),
        "runner_consecutive_publish_failures": reader.u32(),
        "runner_publish_timeout_failures": reader.u64(),
        "runner_publish_connect_or_reset_failures": reader.u64(),
        "runner_publish_dns_failures": reader.u64(),
        "runner_publish_wifi_down_failures": reader.u64(),
    }


def _read_publish_failure_stage(value: int) -> str:
    stages = (
        "none",
        "dns",
        "connect",
        "send",
        "recv",
        "response_parse",
        "timeout",
        "wifi_disconnected",
    )
    try:
        return stages[value]
    except IndexError as exc:
        raise ValueError(f"Unsupported publish failure stage {value}") from exc


def _read_environment(reader: _BinaryReader) -> EnvironmentSampleIn | None:
    flags = reader.u8()
    if flags == 0:
        return None

    temperature_c = reader.f32() if flags & 0x01 else None
    humidity_fraction = reader.f32() if flags & 0x02 else None
    source = reader.string() if flags & 0x04 else None
    return EnvironmentSampleIn(
        temperature_c=temperature_c,
        humidity_fraction=humidity_fraction,
        source=source,
    )
