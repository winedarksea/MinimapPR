"""Writer state and per-node counters of a raw recording store, plus its manifest.

The manifest is the store's own index (``manifest.json`` in the session
directory); the block reader opens nodes from it. It is rewritten atomically
when the writer starts, and when it closes or fails.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path

RAW_STORE_MANIFEST_KIND = "minimappr_raw_recording_store"
RAW_STORE_MANIFEST_SCHEMA_VERSION = 1


class RawStoreWriterState(str, Enum):
    CREATED = "created"
    WRITING = "writing"
    CLOSED = "closed"
    # An I/O error (e.g. disk full) stopped all writing; ``error`` says why.
    FAILED = "failed"


class RawStoreDropReason(str, Enum):
    QUEUE_FULL = "queue_full"
    WRITER_NOT_ACCEPTING = "writer_not_accepting"  # failed or closed
    SAMPLE_RATE_MISMATCH = "sample_rate_mismatch"


@dataclass(slots=True)
class NodeRawStreamCounters:
    node_id: str
    audio_file: str
    frame_timing_log_file: str
    channel_sensor_ids: list[str]
    sample_format: str
    sample_rate_hz: int | None = None
    first_frame_start_time_ns: int | None = None
    frames_written: int = 0
    sample_frames_written: int = 0
    frames_with_missing_channels: int = 0
    duplicate_channel_writes: int = 0
    # PCM16 samples that were not exactly int16/32768 (rounded or clipped).
    inexact_sample_count: int = 0
    is_rf64: bool = False
    sensor_frames_dropped: dict[str, int] = field(default_factory=dict)
    # Drops counted above whose dropout record did not fit the pending-log bound.
    dropout_records_not_logged: int = 0

    def count_drop(self, reason: RawStoreDropReason) -> None:
        self.sensor_frames_dropped[reason.value] = self.sensor_frames_dropped.get(reason.value, 0) + 1


@dataclass(frozen=True, slots=True)
class RawStoreWriteStatus:
    session_id: str
    state: RawStoreWriterState
    error: str | None
    queued_sensor_frames: int
    nodes: tuple[NodeRawStreamCounters, ...]

    def to_manifest_payload(self) -> dict:
        return {
            "kind": RAW_STORE_MANIFEST_KIND,
            "schema_version": RAW_STORE_MANIFEST_SCHEMA_VERSION,
            "session_id": self.session_id,
            "writer_state": self.state.value,
            "error": self.error,
            "nodes": [asdict(node) for node in self.nodes],
        }


def write_manifest_atomically(manifest_path: Path, payload: dict) -> None:
    temporary_path = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary_path.write_text(json.dumps(payload, indent=2))
    os.replace(temporary_path, manifest_path)
