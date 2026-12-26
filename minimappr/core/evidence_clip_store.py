"""Evidence clips: one file per kept call, written in the background.

General over *why* a call is kept (its ``category``, see ``evidence_clip_config.py``).
A caller that keeps something other than alert audio builds an ``EvidenceClipRequest``
with its own category and ``score``: when that category's quota for the period is full,
a higher score replaces the lowest and a lower one is not saved. A random sample
is a category of its own with a random score.

Contract:
- ``submit`` never waits for the disk; past ``max_pending_clips`` the clip is refused.
- A clip that may not be judged yet (``not_before_monotonic``) holds up no other.
- ``permit`` is asked right before the write and can still say no (privacy), and
  ``barred_since`` right after the row: what it knows arrives at any time.
- Nothing is written below the free-space floor: the database shares the disk.
- A file appears under its final name only when complete, and before its row; if the
  row is refused the file is removed. No file work happens under the write guard.
- Unfinished work at shutdown is dropped after ``drain``'s time limit.
"""

from __future__ import annotations

import asyncio
import errno
import logging
import os
import shutil
import time
import uuid
from collections import Counter, deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from minimappr.core.assembly import _collapse_long_exact_zero_runs
from minimappr.core.evidence_clip_config import BYTES_PER_MEGABYTE, NANOSECONDS_PER_SECOND, EvidenceClipConfig
from minimappr.core.heard_call_evidence import HeldClipAudio
from minimappr.storage.detection_owned_files import unlink_file_paths
from minimappr.storage.evidence_clip_queries import (
    EVIDENCE_NOT_SAVED_PREFIX,
    EVIDENCE_SAVED,
    EvidenceClipRow,
)
from minimappr.storage.retention_batching import RETENTION_BATCHES
from minimappr.storage.retention_write_batch import run_to_completion
from minimappr.utils.audio import write_wav_mono

logger = logging.getLogger(__name__)

EVIDENCE_CLIP_ID_PREFIX = "evd-"
EVIDENCE_CLIP_SUFFIX = ".wav"
# A write in progress; left behind only by a crash, then the orphan sweep takes it.
PARTIAL_FILE_SUFFIX = ".partial"
# Below this share of lost audio the gaps stay as they are, as in detection snippets.
MISSING_RATIO_THAT_CLOSES_GAPS = 0.05
PCM16_BYTES_PER_SAMPLE = 2
DISK_FULL_ERROR_NUMBERS = frozenset({errno.ENOSPC, errno.EDQUOT})

NOT_SAVED_QUEUE_FULL = f"{EVIDENCE_NOT_SAVED_PREFIX}too_many_waiting"
NOT_SAVED_WRITE_FAILED = f"{EVIDENCE_NOT_SAVED_PREFIX}write_failed"
NOT_SAVED_DISK_SPACE_LOW = f"{EVIDENCE_NOT_SAVED_PREFIX}disk_space_low"
NOT_SAVED_SHUTDOWN = f"{EVIDENCE_NOT_SAVED_PREFIX}server_stopped"

# None: may be saved. Otherwise the reason it may not.
PermitCheck = Callable[[], Awaitable[str | None]]
# The same without waiting, so nothing can change between its answer and acting on it.
ImmediatePermitCheck = Callable[[], str | None]


@dataclass(frozen=True, eq=False)
class EvidenceClipRequest:
    category: str
    # Higher is kept in favour of lower once the category's quota is full.
    score: float
    event_time_ns: int
    label: str
    audio: HeldClipAudio = field(repr=False)
    label_confidence: float | None = None
    detection_id: str | None = None
    source_node_id: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    # Alerts this clip explains; it is linked from them and, for ``owned_by_alerts``, lives with them.
    alert_ids: tuple[str, ...] = ()
    permit: PermitCheck | None = None
    # Not judged before this ``time.monotonic()``, for a check that needs late information.
    not_before_monotonic: float = 0.0
    barred_since: ImmediatePermitCheck | None = None

    @property
    def must_wait(self) -> bool:
        return self.not_before_monotonic > time.monotonic()


class EvidenceClipStore:
    def __init__(self, *, storage: Any, config_provider: Callable[[], EvidenceClipConfig]) -> None:
        self._storage = storage
        self._config_provider = config_provider
        self._pending: deque[EvidenceClipRequest] = deque()
        self._writer_task: asyncio.Task[None] | None = None
        self._outcomes: Counter[str] = Counter()
        self._submitted = asyncio.Event()
        # From the first clip refused for lack of space to the next one written.
        self._disk_space_low = False

    @property
    def busy(self) -> bool:
        return self._writer_task is not None and not self._writer_task.done()

    def snapshot(self) -> dict[str, Any]:
        return {
            "pending_clips": len(self._pending),
            "outcomes": dict(self._outcomes),
            "disk_space_low": self._disk_space_low,
        }

    def submit(self, request: EvidenceClipRequest) -> str | None:
        """Queue a clip; returns the refusal status when it cannot be."""
        self._config_provider().policy_for(request.category)  # an unknown category is a bug: fail here
        # Counted apart: a burst of clips that have to wait must not use up the room of the others.
        same_kind = sum(pending.must_wait == request.must_wait for pending in self._pending)
        if same_kind >= self._config_provider().max_pending_clips:
            self._outcomes[NOT_SAVED_QUEUE_FULL] += 1
            return NOT_SAVED_QUEUE_FULL
        self._pending.append(request)
        self._submitted.set()
        if not self.busy:
            self._writer_task = asyncio.create_task(self._write_pending(), name="evidence-clip-writer")
        return None

    async def join(self) -> None:
        while self.busy:
            await asyncio.wait({self._writer_task})

    async def drain(self, timeout_seconds: float) -> bool:
        """Finish pending clips (shutdown). False: gave up; those alerts say so if storage still answers."""
        task = self._writer_task
        if task is None or task.done():
            return True
        await asyncio.wait({task}, timeout=timeout_seconds)
        if task.done():
            return True
        abandoned = list(self._pending)
        self._pending.clear()
        task.cancel()
        await asyncio.wait({task}, timeout=timeout_seconds)
        logger.warning("evidence clips: gave up on %d waiting clip(s) at shutdown", len(abandoned))
        try:
            await asyncio.wait_for(
                self._storage.set_alert_evidence_status(
                    [alert_id for request in abandoned for alert_id in request.alert_ids], NOT_SAVED_SHUTDOWN
                ),
                timeout=timeout_seconds,
            )
        except Exception:  # noqa: BLE001 - shutdown goes on; the alerts then read "interrupted"
            logger.warning("evidence clips: cannot mark abandoned clips", exc_info=True)
        return False

    async def _write_pending(self) -> None:
        while self._pending:
            request = next((pending for pending in self._pending if not pending.must_wait), None)
            if request is None:
                await self._wait_for_next_due_or_submitted()
                continue
            self._pending.remove(request)
            try:
                status = await run_to_completion(self._save(request))
            except Exception:  # noqa: BLE001 - the writer must outlive any disk or storage error
                logger.exception("evidence clip for %s (%s) was not saved", request.label, request.category)
                status = NOT_SAVED_WRITE_FAILED
            self._outcomes[status] += 1
            if status != EVIDENCE_SAVED:
                await self._mark_not_saved(request, status)

    async def _wait_for_next_due_or_submitted(self) -> None:
        self._submitted.clear()
        due_at = min(pending.not_before_monotonic for pending in self._pending)
        try:
            await asyncio.wait_for(self._submitted.wait(), timeout=max(0.0, due_at - time.monotonic()))
        except TimeoutError:
            pass  # the next one is due

    async def _mark_not_saved(self, request: EvidenceClipRequest, status: str) -> None:
        try:
            await self._storage.set_alert_evidence_status(request.alert_ids, status)
        except Exception:  # noqa: BLE001 - see above
            logger.warning("evidence clips: cannot record %s", status, exc_info=True)

    async def _save(self, request: EvidenceClipRequest) -> str:
        config = self._config_provider()
        policy = config.policy_for(request.category)
        withheld_reason = await request.permit() if request.permit is not None else None
        if withheld_reason is not None:
            return f"{EVIDENCE_NOT_SAVED_PREFIX}{withheld_reason}"
        quota_period = policy.quota_period(request.event_time_ns)
        min_spacing_ns = int(policy.min_spacing_seconds * NANOSECONDS_PER_SECOND)
        refusal = await self._storage.evidence_quota_refusal(
            category=request.category,
            quota_period=quota_period,
            event_time_ns=request.event_time_ns,
            score=request.score,
            max_clips=policy.max_clips_per_period,
            min_spacing_ns=min_spacing_ns,
        )
        if refusal is not None:
            return refusal

        clip_id = f"{EVIDENCE_CLIP_ID_PREFIX}{uuid.uuid4().hex}"
        clip_path = config.clip_dir / f"{clip_id}{EVIDENCE_CLIP_SUFFIX}"
        try:
            has_space = await asyncio.to_thread(_leaves_free_space, clip_path, request.audio, config.min_free_disk_bytes)
            if has_space:
                await asyncio.to_thread(_write_clip_file, clip_path, request.audio)
        except OSError as error:
            if error.errno not in DISK_FULL_ERROR_NUMBERS:
                raise
            has_space = False
        self._note_disk_space(has_space, config)
        if not has_space:
            return NOT_SAVED_DISK_SPACE_LOW
        row = EvidenceClipRow(
            id=clip_id,
            category=request.category,
            quota_period=quota_period,
            score=float(request.score),
            event_time_ns=request.event_time_ns,
            created_ns=time.time_ns(),
            label=request.label,
            label_confidence=request.label_confidence,
            detection_id=request.detection_id,
            source_node_id=request.source_node_id,
            file_name=clip_path.name,
            clip_ns=int(request.audio.duration_seconds * NANOSECONDS_PER_SECOND),
            details=request.details,
        )
        try:
            outcome = await self._storage.insert_evidence_clip(
                row,
                max_clips=policy.max_clips_per_period,
                min_spacing_ns=min_spacing_ns,
                alert_ids=request.alert_ids,
            )
        except Exception:
            # Not on cancellation: the commit may have landed. The orphan sweep decides then.
            await asyncio.to_thread(unlink_file_paths, [str(clip_path)])
            raise
        released = [str(config.clip_dir / name) for name in outcome.replaced_file_names]
        if outcome.status != EVIDENCE_SAVED:
            released.append(str(clip_path))
        if released:
            await asyncio.to_thread(unlink_file_paths, released)
        barred_reason = request.barred_since() if request.barred_since is not None else None
        if outcome.status == EVIDENCE_SAVED and barred_reason is not None:
            status = f"{EVIDENCE_NOT_SAVED_PREFIX}{barred_reason}"
            await remove_evidence_clips(self._storage, config, [clip_id], alert_status=status)
            return status
        return outcome.status

    async def withdraw(self, clip_ids: Sequence[str], *, alert_status: str) -> int:
        """Delete clips already saved; their alerts then say why. Returns how many there were."""
        removed, _errors = await remove_evidence_clips(
            self._storage, self._config_provider(), clip_ids, alert_status=alert_status
        )
        return removed

    def _note_disk_space(self, has_space: bool, config: EvidenceClipConfig) -> None:
        if has_space == (not self._disk_space_low):
            return
        self._disk_space_low = not has_space
        if has_space:
            logger.info("evidence clips: enough disk space again, clips are saved")
        else:
            logger.warning(
                "evidence clips: not saved while %s has less than %d MB free",
                config.clip_dir,
                config.min_free_disk_bytes // BYTES_PER_MEGABYTE,
            )


async def remove_evidence_clips(
    storage: Any, config: EvidenceClipConfig, clip_ids: Sequence[str], *, alert_status: str
) -> tuple[int, int]:
    """Rows first, in small batches, then their files off the event loop: (clips removed, files not deleted)."""

    async def remove_batch(batch: Sequence[str]) -> tuple[int, int]:
        file_names = await storage.withdraw_evidence_clips(batch, alert_status=alert_status)
        outcome = await asyncio.to_thread(unlink_file_paths, [str(config.clip_dir / name) for name in file_names])
        return len(file_names), outcome.delete_errors

    removed = delete_errors = 0
    batch_rows = RETENTION_BATCHES.file_owning_rows_per_delete_batch
    for start in range(0, len(clip_ids), batch_rows):
        batch_removed, batch_errors = await run_to_completion(remove_batch(clip_ids[start : start + batch_rows]))
        removed += batch_removed
        delete_errors += batch_errors
    return removed, delete_errors


def _leaves_free_space(clip_path: Path, audio: HeldClipAudio, min_free_bytes: int) -> bool:
    """Blocking. Asked of the nearest directory that exists: the first clip creates its own."""
    directory = next(parent for parent in clip_path.absolute().parents if parent.exists())
    clip_bytes = audio.samples.size * PCM16_BYTES_PER_SAMPLE
    return min_free_bytes <= 0 or shutil.disk_usage(directory).free - clip_bytes >= min_free_bytes


def _write_clip_file(clip_path: Path, audio: HeldClipAudio) -> None:
    """Blocking. Complete under the final name, or not there at all."""
    samples = audio.samples
    if audio.missing_ratio > MISSING_RATIO_THAT_CLOSES_GAPS:
        samples = _collapse_long_exact_zero_runs(samples, sample_rate_hz=audio.sample_rate_hz)
    partial_path = clip_path.with_name(clip_path.name + PARTIAL_FILE_SUFFIX)
    try:
        write_wav_mono(partial_path, samples, audio.sample_rate_hz)
        # The row commits right after: a power cut must not leave it an empty file.
        with open(partial_path, "rb+") as partial_file:
            os.fsync(partial_file.fileno())
        os.replace(partial_path, clip_path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise
