"""Snippet orphan sweep: delete WAVs in ``snippet_dir`` that no detection row references.

``DetectionAssembler`` writes the snippet before its row and discards it when
the row write fails, but a crash between the two, a cancelled batch whose outer
commit failed, or legacy deletes that skipped the file still leave audio no row
owns -- invisible to every retention pass, which only reaches files through
rows. Housekeeping runs this sweep on its own, slower interval: listing the
directory and every reference costs far more than the leak it repairs.

Only regular files directly inside ``snippet_dir`` named the way the assembler
names them (``det-*.wav``) are candidates, and only once older than the grace
period, so a file whose row is about to be inserted is never raced. Files are
matched to rows by name: ids are unique, and resolving tens of thousands of
paths is what used to stall the event loop. Filesystem work runs in a worker
thread.

References are read in pages, so the list is not one snapshot. Whatever looks
orphaned is therefore looked up once more just before it is deleted.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterable, Awaitable, Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from minimappr.storage.detection_owned_files import FileUnlinkOutcome, unlink_file_paths

logger = logging.getLogger(__name__)

# Of these files, the ones a row references right now.
PathsStillReferenced = Callable[[list[str]], Awaitable[set[str]]]

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class SnippetOrphanSweepConfig:
    # Covers the write-WAV / commit-row window of detection assembly, including
    # a classification backlog where one batch commit is delayed by minutes.
    orphan_grace_seconds: float = 3600.0
    # Detection ids are ``det-<hex>`` and the assembler writes ``<id>.wav``.
    snippet_file_name_prefixes: tuple[str, ...] = ("det-",)
    snippet_file_suffixes: tuple[str, ...] = (".wav",)
    # Bounds the time between that last lookup and the delete.
    files_per_delete_batch: int = 200


@dataclass(frozen=True, slots=True)
class SnippetOrphanSweepResult:
    snippet_dir_present: bool
    orphan_files_found: int
    orphan_files_deleted: int
    orphan_file_delete_errors: int

    def as_summary(self) -> dict[str, Any]:
        return asdict(self)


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
    """Path -> mtime ns of candidate files, or None if the dir is absent."""
    if not snippet_dir.is_dir():
        return None
    allowed_suffixes = {suffix.lower() for suffix in config.snippet_file_suffixes}
    candidates: dict[str, int] = {}
    with os.scandir(snippet_dir) as entries:
        for entry in entries:
            if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
                continue
            if os.path.splitext(entry.name)[1].lower() not in allowed_suffixes:
                continue
            if not entry.name.startswith(config.snippet_file_name_prefixes):
                continue
            try:
                mtime_ns = entry.stat(follow_symlinks=False).st_mtime_ns
            except FileNotFoundError:
                continue  # removed mid-scan (retention pass, assembly discard)
            candidates[entry.path] = mtime_ns
    return candidates


def _find_orphan_files(
    snippet_dir: Path, config: SnippetOrphanSweepConfig, referenced_names: set[str], grace_cutoff_ns: int
) -> list[str] | None:
    candidates = _scan_candidate_snippets(snippet_dir, config)
    if candidates is None:
        return None
    return sorted(
        path
        for path, mtime_ns in candidates.items()
        if os.path.basename(path) not in referenced_names and mtime_ns <= grace_cutoff_ns
    )


def _stored_spellings(path: str) -> set[str]:
    """How a row may spell this file: as configured, or resolved."""
    return {path, os.path.realpath(path)}


async def _delete_if_still_unreferenced(
    paths_still_referenced: PathsStillReferenced, orphan_files: list[str], *, grace_cutoff_ns: int, batch_size: int
) -> FileUnlinkOutcome:
    totals = FileUnlinkOutcome()
    for start in range(0, len(orphan_files), batch_size):
        batch = orphan_files[start : start + batch_size]
        referenced = await paths_still_referenced(batch)
        outcome = await asyncio.to_thread(
            unlink_file_paths,
            [path for path in batch if path not in referenced],
            # Rewritten since the scan: its row may still be on the way.
            modified_before_ns=grace_cutoff_ns + 1,
        )
        totals.deleted_files += outcome.deleted_files
        totals.delete_errors += outcome.delete_errors
    return totals


async def run_snippet_orphan_sweep(
    *,
    settings,
    storage,
    now_ns: int,
    dry_run: bool,
    config: SnippetOrphanSweepConfig | None = None,
) -> SnippetOrphanSweepResult:
    """One sweep pass; ``dry_run`` counts without deleting."""

    async def paths_still_referenced(paths: list[str]) -> set[str]:
        spellings = await asyncio.to_thread(lambda: {path: _stored_spellings(path) for path in paths})
        referenced = await storage.paths_referenced_by_rows([name for names in spellings.values() for name in names])
        return {path for path in paths if not spellings[path].isdisjoint(referenced)}

    return await sweep_unreferenced_files(
        directory=Path(settings.snippet_dir).expanduser(),
        reference_pages=storage.iter_detection_snippet_path_pages(),
        paths_still_referenced=paths_still_referenced,
        now_ns=now_ns,
        dry_run=dry_run,
        config=config or SnippetOrphanSweepConfig(),
    )


async def sweep_unreferenced_files(
    *,
    directory: Path,
    reference_pages: AsyncIterable[list[str]],
    paths_still_referenced: PathsStillReferenced,
    now_ns: int,
    dry_run: bool,
    config: SnippetOrphanSweepConfig,
) -> SnippetOrphanSweepResult:
    """``reference_pages``: paths or names of every file a row references."""
    sweep_config = config
    grace_cutoff_ns = now_ns - int(sweep_config.orphan_grace_seconds * NANOSECONDS_PER_SECOND)
    # References are read before the scan: a row committed after this read has
    # a file younger than the grace (unless write-to-commit exceeds it), so it is skipped.
    # An error here must propagate: a partial list would make live audio look orphaned.
    referenced_names: set[str] = set()
    async for page in reference_pages:
        referenced_names.update(os.path.basename(path) for path in page)
    orphan_files = await asyncio.to_thread(
        _find_orphan_files, directory, sweep_config, referenced_names, grace_cutoff_ns
    )
    if orphan_files is None:
        return SnippetOrphanSweepResult(False, 0, 0, 0)
    outcome = FileUnlinkOutcome()
    if not dry_run:
        outcome = await _delete_if_still_unreferenced(
            paths_still_referenced, orphan_files, grace_cutoff_ns=grace_cutoff_ns, batch_size=sweep_config.files_per_delete_batch
        )
    if orphan_files:
        logger.info("orphan sweep of %s (dry_run=%s): %d orphan files", directory, dry_run, len(orphan_files))
    return SnippetOrphanSweepResult(
        snippet_dir_present=True,
        orphan_files_found=len(orphan_files),
        orphan_files_deleted=outcome.deleted_files,
        orphan_file_delete_errors=outcome.delete_errors,
    )
