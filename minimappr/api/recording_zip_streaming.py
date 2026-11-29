"""Stream a ZIP of on-disk files chunk by chunk (raw stores may be many GB).

``zipfile`` writes to an unseekable sink in streaming mode (data descriptors,
ZIP64 forced), so the archive is produced as the files are read and never held
in memory: peak buffering is about one read chunk. Entries are STORED (PCM
audio barely compresses and deflating GBs would burn CPU for nothing).

The generator is synchronous; Starlette iterates it in its threadpool, so the
file IO stays off the event loop.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator


@dataclass(frozen=True, slots=True)
class RecordingDownloadStreamingConfig:
    # Bytes read from disk per step; also bounds the bytes buffered between yields.
    file_read_chunk_bytes: int = 1 << 20


DEFAULT_RECORDING_DOWNLOAD_STREAMING_CONFIG = RecordingDownloadStreamingConfig()


@dataclass(frozen=True, slots=True)
class ZipMember:
    archive_name: str
    # Exactly one of source_path / content.
    source_path: Path | None = None
    content: bytes | None = None


class _UnseekableChunkSink:
    """Write-only sink: ``tell`` works, ``seek`` does not -> zipfile streaming mode."""

    def __init__(self) -> None:
        self._pending: list[bytes] = []
        self._position = 0

    def write(self, data: bytes) -> int:
        chunk = bytes(data)
        self._pending.append(chunk)
        self._position += len(chunk)
        return len(chunk)

    def tell(self) -> int:
        return self._position

    def seek(self, *_args: object) -> int:
        raise OSError("streaming zip sink is not seekable")

    def flush(self) -> None:
        return None

    def drain(self) -> bytes:
        chunk = b"".join(self._pending)
        self._pending.clear()
        return chunk


def directory_zip_members(directory: Path, *, archive_prefix: str) -> list[ZipMember]:
    """Every regular file under ``directory`` (sorted), named ``<prefix>/<relative path>``."""
    directory = Path(directory)
    return [
        ZipMember(archive_name=f"{archive_prefix}/{path.relative_to(directory).as_posix()}", source_path=path)
        for path in sorted(directory.rglob("*"))
        if path.is_file() and not path.is_symlink()
    ]


def stream_zip_members(
    members: Iterable[ZipMember],
    config: RecordingDownloadStreamingConfig = DEFAULT_RECORDING_DOWNLOAD_STREAMING_CONFIG,
) -> Iterator[bytes]:
    sink = _UnseekableChunkSink()
    with zipfile.ZipFile(sink, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:  # type: ignore[arg-type]
        for member in members:
            with archive.open(member.archive_name, mode="w", force_zip64=True) as entry:
                if member.content is not None:
                    entry.write(member.content)
                else:
                    assert member.source_path is not None
                    with member.source_path.open("rb") as source:
                        while chunk := source.read(config.file_read_chunk_bytes):
                            entry.write(chunk)
                            pending = sink.drain()
                            if pending:
                                yield pending
            pending = sink.drain()
            if pending:
                yield pending
    tail = sink.drain()
    if tail:
        yield tail
