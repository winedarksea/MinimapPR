"""Batch sizes and scan position shared by the housekeeping passes.

Every pass works in small batches and releases both the write guard and the
shared connection between them, so an ingest write never waits for more than
one batch however much data has expired.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RetentionBatchConfig:
    # Rows read, judged and released together by the policy pass. Each row binds
    # up to 11 parameters in the re-check; SQLite's oldest default limit is 999.
    policy_rows_per_batch: int = 90
    rows_per_delete_batch: int = 100
    # Deleting a detection also touches six referencing tables.
    file_owning_rows_per_delete_batch: int = 25
    # Rows past their age limit that a policy rule keeps, judged again per cycle and
    # age scan: about a tenth of a second, and 300,000 of them within 40 minutes.
    kept_rows_judged_per_cycle: int = 2000
    # A dropped track takes its updates with it and is unset on its detections.
    tracks_per_delete_batch: int = 5
    # The other process holds SQLite's write lock: how long one attempt may keep
    # the write guard waiting, the pause before the next, and when to leave the
    # rest to the next cycle.
    write_lock_wait_ms: int = 25
    write_lock_retry_seconds: float = 0.1
    write_lock_give_up_seconds: float = 5.0
    # Read from the snippet_path index alone, so far cheaper per row.
    snippet_paths_per_page: int = 2000


# Rows ``PRAGMA optimize`` samples per index. Without a limit older SQLite
# versions read whole tables while holding the write lock.
SQLITE_ANALYSIS_ROW_LIMIT = 400

RETENTION_BATCHES = RetentionBatchConfig()

# Sorts before every (text key, rowid) pair.
SCAN_START: tuple[str, int] = ("", -1)


@dataclass(slots=True)
class PolicyScanProgress:
    """Lets a policy pass cover ``rows_per_call`` rows per call instead of all.

    Owned by the periodic caller and moved by the pass. Positions are index
    keys, not offsets, so rows added or removed between calls cannot shift
    others past the position; a row that lands or changes behind it is judged
    on the next time round. In memory only: a restart starts over.
    """

    rows_per_call: int
    snippet_position: tuple[str, int] = SCAN_START
    artifact_position: tuple[str, int] = SCAN_START
    snippet_passes_completed: int = 0

    def __post_init__(self) -> None:
        if self.rows_per_call < 1:
            raise ValueError("rows_per_call must be >= 1")
