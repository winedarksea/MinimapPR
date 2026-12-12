"""Files a detection row owns, and unlinking them outside the write guard.

A detection owns its snippet WAV and, once promoted, its training example
(audio, manifest, embedding). Deleting the row cascades the
``training_examples`` row away, so any path not collected *before* the DELETE is
orphaned on disk for good. Callers collect under the write guard, delete the
rows, release the guard, then unlink here: filesystem stats must not hold the
single SQLite writer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

TRAINING_EXAMPLE_FILE_PATH_COLUMNS: tuple[str, ...] = ("audio_path", "manifest_path", "embedding_path")

_DETECTION_OWNED_FILES_SELECT = """
    SELECT d.snippet_path AS snippet_path,
           te.audio_path AS audio_path,
           te.manifest_path AS manifest_path,
           te.embedding_path AS embedding_path
    FROM detections d
    LEFT JOIN training_examples te ON te.detection_id = d.id
"""


def _owned_paths_from_row(row: Any) -> list[str]:
    return [
        str(row[column])
        for column in ("snippet_path", *TRAINING_EXAMPLE_FILE_PATH_COLUMNS)
        if row[column]
    ]


async def collect_detection_owned_file_paths(db: Any, where_sql: str, params: tuple[Any, ...]) -> list[str]:
    """Paths owned by detections matching ``where_sql`` (columns qualified ``d.``)."""
    rows = await (await db.execute(f"{_DETECTION_OWNED_FILES_SELECT} WHERE {where_sql}", params)).fetchall()
    return [path for row in rows for path in _owned_paths_from_row(row)]


@dataclass(slots=True)
class FileUnlinkOutcome:
    existing_files: int = 0
    deleted_files: int = 0
    delete_errors: int = 0


def unlink_file_paths(paths: Iterable[str], *, dry_run: bool = False) -> FileUnlinkOutcome:
    """Unlink each existing path; errors are counted and logged, never raised.

    Blocking: run via ``asyncio.to_thread``. ``dry_run`` only counts files that
    exist, so the cleanup report can say what a real run would remove.
    """
    outcome = FileUnlinkOutcome()
    for raw_path in dict.fromkeys(paths):
        path = Path(raw_path)
        if not path.exists():
            continue
        outcome.existing_files += 1
        if dry_run:
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError:
            outcome.delete_errors += 1
            logger.warning("cannot delete %s", path, exc_info=True)
            continue
        outcome.deleted_files += 1
    return outcome
