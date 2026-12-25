"""Speech-audio orphan sweep: keep ``speech_audio_dir`` and ``transcripts.audio_path`` consistent.

The retention pass (``recording_objects_retention._expire_speech_audio``) only
reaches audio a transcript row still points at. Two leaks remain, both swept
here on every housekeeping cycle:

1. Orphan files: audio in ``speech_audio_dir`` no row references (crash between
   the file write and the row insert, a row deleted without its file, legacy
   leftovers). Deleted once older than a grace period, so a file whose row is
   about to be inserted is not raced. With speech audio retention OFF nothing
   should be writing there at all (text only), so the grace is zero.
2. Dangling rows: ``audio_path`` set but the file is gone. ``audio_path`` is
   nulled (the text stays) so the audio route and the hand-off API's
   ``has_audio`` stop advertising audio that does not exist. Rows younger than
   the grace are left alone (a writer may insert the row before the file lands).

Only regular files (not symlinks) directly inside ``speech_audio_dir`` named the
way the utterance pipeline names them (``txt-*.wav``) are ever deleted, so a
mis-pointed ``speech_audio_dir`` cannot wipe someone else's audio. Filesystem work runs in a worker thread.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from minimappr.core.speech_contracts import TRANSCRIPT_ID_PREFIX
from minimappr.storage.transcript_relay_queries import (
    clear_transcript_audio_paths,
    list_transcript_audio_references,
)

logger = logging.getLogger(__name__)

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class SpeechAudioOrphanSweepConfig:
    # Age before an unreferenced file / a row with a missing file is treated as orphaned
    # while retention is on; covers the write-file / insert-row window of the utterance pipeline.
    orphan_grace_seconds: float = 300.0
    # The utterance pipeline writes ``<transcript id>.wav``; anything else in the directory is not ours to delete.
    audio_file_suffixes: tuple[str, ...] = (".wav",)
    audio_file_name_prefixes: tuple[str, ...] = (TRANSCRIPT_ID_PREFIX,)


@dataclass(frozen=True, slots=True)
class SpeechAudioOrphanSweepResult:
    audio_dir_present: bool
    grace_seconds_applied: float
    orphan_files_found: int
    orphan_files_deleted: int
    orphan_file_delete_errors: int
    dangling_rows_found: int
    dangling_rows_cleared: int

    def as_summary(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _AudioDirectoryScan:
    audio_dir_present: bool
    # resolved path -> mtime in ns
    candidate_files_mtime_ns: dict[str, int]
    # resolved referenced paths that exist on disk
    existing_referenced_paths: frozenset[str]


def _resolved(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve())


def _scan_audio_directory(
    audio_dir: Path, suffixes: tuple[str, ...], name_prefixes: tuple[str, ...], referenced_paths: list[str]
) -> _AudioDirectoryScan:
    existing_referenced_paths = frozenset(path for path in referenced_paths if os.path.isfile(path))
    if not audio_dir.is_dir():
        return _AudioDirectoryScan(False, {}, existing_referenced_paths)
    allowed_suffixes = {suffix.lower() for suffix in suffixes}
    candidate_files_mtime_ns: dict[str, int] = {}
    with os.scandir(audio_dir) as entries:
        for entry in entries:
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                continue
            if Path(entry.name).suffix.lower() not in allowed_suffixes:
                continue
            if not entry.name.startswith(name_prefixes):
                continue
            candidate_files_mtime_ns[_resolved(entry.path)] = entry.stat(follow_symlinks=False).st_mtime_ns
    return _AudioDirectoryScan(True, candidate_files_mtime_ns, existing_referenced_paths)


def _delete_files(paths: list[str]) -> int:
    """Unlink each path; returns the number that failed (logged, never raised)."""
    failures = 0
    for path in paths:
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            failures += 1
            logger.warning("speech audio orphan sweep: cannot delete %s", path, exc_info=True)
    return failures


async def run_speech_audio_orphan_sweep(
    *,
    settings,
    storage,
    now_ns: int,
    dry_run: bool,
    config: SpeechAudioOrphanSweepConfig | None = None,
) -> SpeechAudioOrphanSweepResult:
    """One sweep pass; ``dry_run`` counts without deleting files or touching rows."""
    sweep_config = config or SpeechAudioOrphanSweepConfig()
    speech_config = settings.speech_config()
    grace_seconds = sweep_config.orphan_grace_seconds if speech_config.audio_retention_enabled else 0.0
    grace_cutoff_ns = now_ns - int(grace_seconds * NANOSECONDS_PER_SECOND)

    references = await list_transcript_audio_references(storage)
    # Resolving touches the disk once per path: keep it off the event loop.
    resolved_reference_by_id = await asyncio.to_thread(
        lambda: {str(ref["id"]): _resolved(ref["audio_path"]) for ref in references}
    )
    scan = await asyncio.to_thread(
        _scan_audio_directory,
        Path(speech_config.audio_dir),
        sweep_config.audio_file_suffixes,
        sweep_config.audio_file_name_prefixes,
        list(resolved_reference_by_id.values()),
    )

    referenced_paths = set(resolved_reference_by_id.values())
    orphan_files = sorted(
        path
        for path, mtime_ns in scan.candidate_files_mtime_ns.items()
        if path not in referenced_paths and mtime_ns <= grace_cutoff_ns
    )
    dangling_row_ids = sorted(
        str(ref["id"])
        for ref in references
        if resolved_reference_by_id[str(ref["id"])] not in scan.existing_referenced_paths
        and int(ref["created_ns"]) <= grace_cutoff_ns
    )

    orphan_file_delete_errors = 0
    dangling_rows_cleared = 0
    if not dry_run:
        orphan_file_delete_errors = await asyncio.to_thread(_delete_files, orphan_files)
        dangling_rows_cleared = await clear_transcript_audio_paths(storage, dangling_row_ids)
    if orphan_files or dangling_row_ids:
        logger.info(
            "speech audio orphan sweep (dry_run=%s): %d orphan files, %d dangling rows",
            dry_run,
            len(orphan_files),
            len(dangling_row_ids),
        )
    return SpeechAudioOrphanSweepResult(
        audio_dir_present=scan.audio_dir_present,
        grace_seconds_applied=grace_seconds,
        orphan_files_found=len(orphan_files),
        orphan_files_deleted=0 if dry_run else len(orphan_files) - orphan_file_delete_errors,
        orphan_file_delete_errors=orphan_file_delete_errors,
        dangling_rows_found=len(dangling_row_ids),
        dangling_rows_cleared=dangling_rows_cleared,
    )
