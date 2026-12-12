"""Snippet orphan sweep: delete WAVs in ``snippet_dir`` that no detection row references.

``DetectionAssembler`` writes the snippet before its row and discards it when
the row write fails, but a crash between the two, a cancelled batch whose outer
commit failed, or legacy deletes that skipped the file still leave audio no row
owns -- invisible to every retention pass, which only reaches files through
rows. This sweep runs on every housekeeping cycle.

Only regular files directly inside ``snippet_dir`` named the way the assembler
names them (``det-*.wav``) are candidates, and only once older than the grace
period, so a file whose row is about to be inserted is never raced. Filesystem
work runs in a worker thread.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from minimappr.storage.detection_owned_files import unlink_file_paths

logger = logging.getLogger(__name__)

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class SnippetOrphanSweepConfig:
    # Covers the write-WAV / commit-row window of detection assembly, including
    # a classification backlog where one batch commit is delayed by minutes.
    orphan_grace_seconds: float = 3600.0
    # Detection ids are ``det-<hex>`` and the assembler writes ``<id>.wav``.
    snippet_file_name_prefixes: tuple[str, ...] = ("det-",)
    snippet_file_suffixes: tuple[str, ...] = (".wav",)


@dataclass(frozen=True, slots=True)
class SnippetOrphanSweepResult:
    snippet_dir_present: bool
    orphan_files_found: int
    orphan_files_deleted: int
    orphan_file_delete_errors: int

    def as_summary(self) -> dict[str, Any]:
        return asdict(self)


def _resolved(path: str | Path) -> str:
    return str(Path(path).expanduser().resolve())


def discard_unreferenced_snippet_file(snippet_path: str) -> None:
    """Remove a snippet whose row was never written (assembly failure path).

    Synchronous on purpose: it runs in an ``except BaseException`` branch where
    a cancelled task cannot await a worker thread. A single unlink is cheap.
    """
    try:
        Path(snippet_path).unlink(missing_ok=True)
    except OSError:
        # The orphan sweep reclaims it later; the original error matters more.
        logger.warning("cannot discard unreferenced snippet %s", snippet_path, exc_info=True)


def _scan_candidate_snippets(snippet_dir: Path, config: SnippetOrphanSweepConfig) -> dict[str, int] | None:
    """Resolved path -> mtime ns of candidate files, or None if the dir is absent."""
    if not snippet_dir.is_dir():
        return None
    allowed_suffixes = {suffix.lower() for suffix in config.snippet_file_suffixes}
    candidates: dict[str, int] = {}
    with os.scandir(snippet_dir) as entries:
        for entry in entries:
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                continue
            if Path(entry.name).suffix.lower() not in allowed_suffixes:
                continue
            if not entry.name.startswith(config.snippet_file_name_prefixes):
                continue
            try:
                mtime_ns = entry.stat(follow_symlinks=False).st_mtime_ns
            except FileNotFoundError:
                continue  # removed mid-scan (retention pass, assembly discard)
            candidates[_resolved(entry.path)] = mtime_ns
    return candidates


async def run_snippet_orphan_sweep(
    *,
    settings,
    storage,
    now_ns: int,
    dry_run: bool,
    config: SnippetOrphanSweepConfig | None = None,
) -> SnippetOrphanSweepResult:
    """One sweep pass; ``dry_run`` counts without deleting."""
    sweep_config = config or SnippetOrphanSweepConfig()
    grace_cutoff_ns = now_ns - int(sweep_config.orphan_grace_seconds * NANOSECONDS_PER_SECOND)
    # References are read before the scan: a row committed after this read has
    # a file younger than the grace (unless write-to-commit exceeds it), so it is skipped.
    referenced_paths = {_resolved(path) for path in await storage.list_detection_snippet_paths()}
    candidates = await asyncio.to_thread(_scan_candidate_snippets, Path(settings.snippet_dir), sweep_config)
    if candidates is None:
        return SnippetOrphanSweepResult(False, 0, 0, 0)
    orphan_files = sorted(
        path
        for path, mtime_ns in candidates.items()
        if path not in referenced_paths and mtime_ns <= grace_cutoff_ns
    )
    outcome = await asyncio.to_thread(unlink_file_paths, orphan_files, dry_run=dry_run)
    if orphan_files:
        logger.info("snippet orphan sweep (dry_run=%s): %d orphan files", dry_run, len(orphan_files))
    return SnippetOrphanSweepResult(
        snippet_dir_present=True,
        orphan_files_found=len(orphan_files),
        orphan_files_deleted=outcome.deleted_files,
        orphan_file_delete_errors=outcome.delete_errors,
    )
