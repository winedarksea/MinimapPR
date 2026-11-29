"""Reads a raw recording store: manifest, per-node frames with exact timing.

Samples come back exactly as stored (PCM16 decodes to ``int16 / 32768``, the
capture's own float convention), so a write -> read round trip is bit-exact.
Placement on a listener timeline lives in ``timeline_block_reader``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minimappr.recording_store.frame_timing_log import (
    FrameTimingLogHeader,
    FrameTimingLogReader,
    RawStoreDropoutRecord,
    RawStoreFrameRecord,
)
from minimappr.recording_store.raw_store_config import PCM16_FULL_SCALE, RawSampleFormat
from minimappr.recording_store.raw_store_layout import SessionDirectoryLayout
from minimappr.recording_store.raw_store_status import (
    RAW_STORE_MANIFEST_KIND,
    RAW_STORE_MANIFEST_SCHEMA_VERSION,
)
from minimappr.recording_store.rf64_format import PcmFileLayout, read_pcm_file_layout

_PCM16_DECODE_SCALE = np.float32(1.0 / PCM16_FULL_SCALE)


class RawStoreReadError(RuntimeError):
    """The store is missing, inconsistent, or references audio that is not on disk."""


def decode_interleaved_samples(raw: bytes, channel_count: int, sample_format: RawSampleFormat) -> np.ndarray:
    """Little-endian interleaved bytes -> float32 ``(channel_count, n)``."""
    if sample_format is RawSampleFormat.PCM16:
        interleaved = np.frombuffer(raw, dtype="<i2").astype(np.float32) * _PCM16_DECODE_SCALE
    else:
        interleaved = np.frombuffer(raw, dtype="<f4").astype(np.float32)
    return np.ascontiguousarray(interleaved.reshape(-1, channel_count).T)


@dataclass(slots=True)
class NodeRawStreamReader:
    """One node's audio + timing log; open files only while iterating."""

    node_id: str
    audio_path: Path
    frame_timing_log: FrameTimingLogReader
    pcm_layout: PcmFileLayout
    available_sample_frames: int

    @property
    def header(self) -> FrameTimingLogHeader:
        return self.frame_timing_log.header

    @property
    def sample_rate_hz(self) -> int:
        return self.pcm_layout.sample_rate_hz

    @property
    def channel_count(self) -> int:
        return self.pcm_layout.channel_count

    def iter_frame_records(self) -> Iterator[RawStoreFrameRecord]:
        return self.frame_timing_log.iter_frames()

    def iter_dropouts(self) -> Iterator[RawStoreDropoutRecord]:
        return self.frame_timing_log.iter_dropouts()

    def iter_frames(self) -> Iterator[tuple[RawStoreFrameRecord, np.ndarray]]:
        """Every stored frame in write order with its float32 ``(channels, n)`` samples."""
        block_align = self.pcm_layout.block_align_bytes
        with open(self.audio_path, "rb") as audio_file:
            for record in self.frame_timing_log.iter_frames():
                end_sample_frame = record.file_sample_offset + record.sample_count
                if end_sample_frame > self.available_sample_frames:
                    raise RawStoreReadError(
                        f"{self.node_id}: frame at sample {record.file_sample_offset} extends past the "
                        f"{self.available_sample_frames} sample frames on disk"
                    )
                audio_file.seek(self.pcm_layout.data_offset_bytes + record.file_sample_offset * block_align)
                raw = audio_file.read(record.sample_count * block_align)
                yield record, decode_interleaved_samples(raw, self.channel_count, self.pcm_layout.sample_format)


def open_node_raw_stream(layout: SessionDirectoryLayout, node_id: str) -> NodeRawStreamReader:
    audio_path = layout.node_audio_path(node_id)
    timing_log_path = layout.node_frame_timing_log_path(node_id)
    if not audio_path.exists() or not timing_log_path.exists():
        raise RawStoreReadError(f"{node_id}: raw store has no audio/timing files (node delivered no frames)")
    frame_timing_log = FrameTimingLogReader(timing_log_path)
    with open(audio_path, "rb") as audio_file:
        pcm_layout = read_pcm_file_layout(audio_file)
    if frame_timing_log.header.sample_rate_hz != pcm_layout.sample_rate_hz:
        raise RawStoreReadError(f"{node_id}: timing log and audio disagree on sample rate")
    if len(frame_timing_log.header.channel_sensor_ids) != pcm_layout.channel_count:
        raise RawStoreReadError(f"{node_id}: timing log and audio disagree on channel count")
    # The file size, not the header, bounds what is readable: after a crash the
    # header lags by at most one refresh interval.
    on_disk_data_bytes = os.path.getsize(audio_path) - pcm_layout.data_offset_bytes
    return NodeRawStreamReader(
        node_id=node_id,
        audio_path=audio_path,
        frame_timing_log=frame_timing_log,
        pcm_layout=pcm_layout,
        available_sample_frames=max(0, on_disk_data_bytes) // pcm_layout.block_align_bytes,
    )


@dataclass(frozen=True, slots=True)
class RawRecordingStoreReader:
    session_directory: Path

    @property
    def layout(self) -> SessionDirectoryLayout:
        return SessionDirectoryLayout(Path(self.session_directory))

    def manifest(self) -> dict:
        manifest_path = self.layout.manifest_path
        if not manifest_path.exists():
            raise RawStoreReadError(f"{self.session_directory}: no raw store manifest")
        payload = json.loads(manifest_path.read_text())
        if payload.get("kind") != RAW_STORE_MANIFEST_KIND:
            raise RawStoreReadError(f"{manifest_path}: not a raw recording store manifest")
        if int(payload.get("schema_version", 0)) != RAW_STORE_MANIFEST_SCHEMA_VERSION:
            raise RawStoreReadError(f"{manifest_path}: unsupported schema_version {payload.get('schema_version')}")
        return payload

    def node_ids(self) -> list[str]:
        return [str(node["node_id"]) for node in self.manifest()["nodes"]]

    def open_node(self, node_id: str) -> NodeRawStreamReader:
        return open_node_raw_stream(self.layout, node_id)
