"""Streaming per-node frame timing log of a raw recording store (JSON lines).

Line 1 is a header; every following line is one record, in write order::

    {"record": "header", "schema_version": 1, "node_id": "n1", "sample_rate_hz": 48000,
     "channel_sensor_ids": ["n1:0", ...], "sample_format": "pcm16"}
    {"record": "frame", "file_sample_offset": 0, "sample_count": 960,
     "start_time_ns": 1764000000000000000, "time_quality": "gps_locked", "sequence": null,
     "source_start_sample_index": null, "missing_channel_indices": []}
    {"record": "dropout", "sensor_id": "n1:2", "start_time_ns": ..., "sample_count": 960,
     "reason": "queue_full"}

``file_sample_offset`` indexes the node's RF64 file, which holds only received
audio back to back: gaps are NOT padded on disk, they are where consecutive
frames' packet times do not meet (the block reader places frames on a listener
timeline by ``start_time_ns``). ``dropout`` records are frames the server saw
but could not store (explained, not inferred). Unlike the calibration table
(``calibration/frame_timing.py``) this log is append-only, so a 30-minute
recording never needs its timing held in memory.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, TextIO

FRAME_TIMING_LOG_SCHEMA_VERSION = 1
_HEADER_RECORD = "header"
_FRAME_RECORD = "frame"
_DROPOUT_RECORD = "dropout"
_COMPACT_JSON_SEPARATORS = (",", ":")


class FrameTimingLogError(ValueError):
    """The log is malformed or of an unsupported schema."""


@dataclass(frozen=True, slots=True)
class FrameTimingLogHeader:
    node_id: str
    sample_rate_hz: int
    channel_sensor_ids: tuple[str, ...]
    sample_format: str


class RawStoreFrameRecord(NamedTuple):
    file_sample_offset: int
    sample_count: int
    start_time_ns: int
    time_quality: str | None
    sequence: int | None
    # Sender's sample index for the frame's first sample, when it reported one.
    source_start_sample_index: int | None
    # Channels that never arrived for this frame (stored as zeros).
    missing_channel_indices: tuple[int, ...]


class RawStoreDropoutRecord(NamedTuple):
    sensor_id: str
    start_time_ns: int
    sample_count: int
    reason: str


class FrameTimingLogWriter:
    """Appends records to an open text file; flushing is the caller's cadence."""

    def __init__(self, file: TextIO, header: FrameTimingLogHeader) -> None:
        self._file = file
        self._write_line(
            {
                "record": _HEADER_RECORD,
                "schema_version": FRAME_TIMING_LOG_SCHEMA_VERSION,
                "node_id": header.node_id,
                "sample_rate_hz": header.sample_rate_hz,
                "channel_sensor_ids": list(header.channel_sensor_ids),
                "sample_format": header.sample_format,
            }
        )

    def write_frame(self, frame: RawStoreFrameRecord) -> None:
        payload = frame._asdict()
        payload["missing_channel_indices"] = list(frame.missing_channel_indices)
        self._write_line({"record": _FRAME_RECORD, **payload})

    def write_dropout(self, dropout: RawStoreDropoutRecord) -> None:
        self._write_line({"record": _DROPOUT_RECORD, **dropout._asdict()})

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def _write_line(self, payload: dict) -> None:
        self._file.write(json.dumps(payload, separators=_COMPACT_JSON_SEPARATORS))
        self._file.write("\n")


def _parse_header(line: str) -> FrameTimingLogHeader:
    payload = json.loads(line)
    if payload.get("record") != _HEADER_RECORD:
        raise FrameTimingLogError("frame timing log does not start with a header record")
    if int(payload.get("schema_version", 0)) != FRAME_TIMING_LOG_SCHEMA_VERSION:
        raise FrameTimingLogError(f"unsupported frame timing log schema_version {payload.get('schema_version')}")
    return FrameTimingLogHeader(
        node_id=str(payload["node_id"]),
        sample_rate_hz=int(payload["sample_rate_hz"]),
        channel_sensor_ids=tuple(str(sensor_id) for sensor_id in payload["channel_sensor_ids"]),
        sample_format=str(payload["sample_format"]),
    )


def _parse_record(payload: dict) -> RawStoreFrameRecord | RawStoreDropoutRecord:
    kind = payload.get("record")
    if kind == _FRAME_RECORD:
        sequence = payload.get("sequence")
        source_start_sample_index = payload.get("source_start_sample_index")
        return RawStoreFrameRecord(
            file_sample_offset=int(payload["file_sample_offset"]),
            sample_count=int(payload["sample_count"]),
            start_time_ns=int(payload["start_time_ns"]),
            time_quality=payload.get("time_quality"),
            sequence=None if sequence is None else int(sequence),
            source_start_sample_index=None if source_start_sample_index is None else int(source_start_sample_index),
            missing_channel_indices=tuple(int(index) for index in payload.get("missing_channel_indices", ())),
        )
    if kind == _DROPOUT_RECORD:
        return RawStoreDropoutRecord(
            sensor_id=str(payload["sensor_id"]),
            start_time_ns=int(payload["start_time_ns"]),
            sample_count=int(payload["sample_count"]),
            reason=str(payload["reason"]),
        )
    raise FrameTimingLogError(f"unknown frame timing log record {kind!r}")


@dataclass(slots=True)
class FrameTimingLogReader:
    """Lazily iterates one log; ``truncated_final_line`` is set if a crash cut the last line."""

    path: Path
    header: FrameTimingLogHeader = field(init=False)
    truncated_final_line: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        with open(self.path, encoding="utf-8") as file:
            first_line = file.readline()
        if not first_line.endswith("\n"):
            raise FrameTimingLogError(f"{self.path}: missing or truncated header line")
        self.header = _parse_header(first_line)

    def iter_records(self) -> Iterator[RawStoreFrameRecord | RawStoreDropoutRecord]:
        with open(self.path, encoding="utf-8") as file:
            file.readline()
            for line in file:
                if not line.endswith("\n"):
                    # Only the final line can lack its newline: a write cut short.
                    self.truncated_final_line = True
                    return
                yield _parse_record(json.loads(line))

    def iter_frames(self) -> Iterator[RawStoreFrameRecord]:
        for record in self.iter_records():
            if isinstance(record, RawStoreFrameRecord):
                yield record

    def iter_dropouts(self) -> Iterator[RawStoreDropoutRecord]:
        for record in self.iter_records():
            if isinstance(record, RawStoreDropoutRecord):
                yield record
