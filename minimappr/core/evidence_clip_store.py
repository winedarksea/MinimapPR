"""Evidence clips: one file per kept call, written in the background.

General over *why* a call is kept (its ``category``, see ``evidence_clip_config.py``).
A caller that keeps something other than alert audio builds an ``EvidenceClipRequest``
with its own category and ``score``: when that category's quota for the period is full,
a higher score replaces the lowest and a lower one is not saved. A random sample
is a category of its own with a random score.

Contract:
- ``submit`` never waits for the disk; past ``max_pending_clips`` the clip is refused.
- ``permit`` is asked right before the write and can still say no (privacy).
- A file appears under its final name only when complete, and before its row; if the
  row is refused the file is removed. No file work happens under the write guard.
- Unfinished work at shutdown is dropped after ``drain``'s time limit.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from collections import Counter, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from minimappr.core.assembly import _collapse_long_exact_zero_runs
from minimappr.core.evidence_clip_config import EvidenceClipConfig
from minimappr.core.heard_call_evidence import HeldClipAudio
from minimappr.storage.detection_owned_files import unlink_file_paths
from minimappr.storage.evidence_clip_queries import (
    EVIDENCE_NOT_SAVED_PREFIX,
    EVIDENCE_SAVED,
    NOT_SAVED_QUOTA,
    EvidenceClipRow,
)
from minimappr.storage.retention_write_batch import run_to_completion
from minimappr.utils.audio import write_wav_mono

logger = logging.getLogger(__name__)

EVIDENCE_CLIP_ID_PREFIX = "evd-"
EVIDENCE_CLIP_SUFFIX = ".wav"
# A write in progress; left behind only by a crash, then the orphan sweep takes it.
PARTIAL_FILE_SUFFIX = ".partial"
# Below this share of lost audio the gaps stay as they are, as in detection snippets.
MISSING_RATIO_THAT_CLOSES_GAPS = 0.05

NOT_SAVED_QUEUE_FULL = f"{EVIDENCE_NOT_SAVED_PREFIX}too_many_waiting"
NOT_SAVED_WRITE_FAILED = f"{EVIDENCE_NOT_SAVED_PREFIX}write_failed"
NOT_SAVED_SHUTDOWN = f"{EVIDENCE_NOT_SAVED_PREFIX}server_stopped"

# None: may be saved. Otherwise the reason it may not.
PermitCheck = Callable[[], Awaitable[str | None]]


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
    contains_speech: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    # Alerts this clip explains; it is linked from them and, for ``owned_by_alerts``, lives with them.
    alert_ids: tuple[str, ...] = ()
    permit: PermitCheck | None = None
    # Not judged before this ``time.monotonic()``, for a check that needs late information.
    not_before_monotonic: float = 0.0


class EvidenceClipStore:
    def __init__(self, *, storage: Any, config_provider: Callable[[], EvidenceClipConfig]) -> None:
        self._storage = storage
        self._config_provider = config_provider
        self._pending: deque[EvidenceClipRequest] = deque()
        self._writer_task: asyncio.Task[None] | None = None
        self._outcomes: Counter[str] = Counter()

    @property
    def busy(self) -> bool:
        return self._writer_task is not None and not self._writer_task.done()

    def snapshot(self) -> dict[str, Any]:
        return {"pending_clips": len(self._pending), "outcomes": dict(self._outcomes)}

    def submit(self, request: EvidenceClipRequest) -> str | None:
        """Queue a clip; returns the refusal status when it cannot be."""
        self._config_provider().policy_for(request.category)  # an unknown category is a bug: fail here
        if len(self._pending) >= self._config_provider().max_pending_clips:
            self._outcomes[NOT_SAVED_QUEUE_FULL] += 1
            return NOT_SAVED_QUEUE_FULL
        self._pending.append(request)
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
            wait_seconds = self._pending[0].not_before_monotonic - time.monotonic()
            if wait_seconds > 0.0:
                await asyncio.sleep(wait_seconds)
            request = self._pending.popleft()
            try:
                status = await run_to_completion(self._save(request))
            except Exception:  # noqa: BLE001 - the writer must outlive any disk or storage error
                logger.exception("evidence clip for %s (%s) was not saved", request.label, request.category)
                status = NOT_SAVED_WRITE_FAILED
            self._outcomes[status] += 1
            if status != EVIDENCE_SAVED:
                await self._mark_not_saved(request, status)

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
        if not await self._storage.evidence_quota_admits(
            category=request.category,
            quota_period=quota_period,
            score=request.score,
            max_clips=policy.max_clips_per_period,
        ):
            return NOT_SAVED_QUOTA

        clip_id = f"{EVIDENCE_CLIP_ID_PREFIX}{uuid.uuid4().hex}"
        clip_path = config.clip_dir / f"{clip_id}{EVIDENCE_CLIP_SUFFIX}"
        await asyncio.to_thread(_write_clip_file, clip_path, request.audio)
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
            contains_speech=request.contains_speech,
            details=request.details,
        )
        try:
            outcome = await self._storage.insert_evidence_clip(
                row, max_clips=policy.max_clips_per_period, alert_ids=request.alert_ids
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
        return outcome.status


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
