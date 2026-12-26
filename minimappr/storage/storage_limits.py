"""Sizes the database may keep, as set in the server's settings."""

from __future__ import annotations

from dataclasses import dataclass

# About a day of the busiest site.
DEFAULT_DETECTION_LIST_CHANGES_KEPT = 50_000
# A list of calls left open for longer has to be begun again.
DEFAULT_DETECTION_LIST_CHANGES_RETENTION_SECONDS = 86_400
DEFAULT_SQLITE_JOURNAL_SIZE_LIMIT_BYTES = 67_108_864


@dataclass(frozen=True, slots=True)
class StorageLimits:
    detection_list_changes_kept: int = DEFAULT_DETECTION_LIST_CHANGES_KEPT
    # The write-ahead log grows past it when it must, and is cut back to it afterwards.
    sqlite_journal_size_limit_bytes: int = DEFAULT_SQLITE_JOURNAL_SIZE_LIMIT_BYTES
