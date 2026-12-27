"""The labeller's answers: one JSON file, rewritten atomically on every key press.

Beside it, ``<name>.history.jsonl`` keeps every answer ever given, and ``<name>.lock`` lets only one
server at a time write: each holds all answers in memory, so a second would erase the first's work.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import threading
from pathlib import Path
from typing import Any

from minimappr.training.shared_file_lock import try_lock_exclusive
from scripts.coyote_review.common import write_json_atomically

# "yes" means coyote; it keeps that name because the first round was saved with it.
POSITIVE_ANSWER_LABELS = {"yes": "coyote", "drone": "drone"}
ANSWERS = (*POSITIVE_ANSWER_LABELS, "no", "unsure")
MARK_SOURCES = ("hand", "excerpt")


class AnswerConflictError(Exception):
    """The clip's answer changed after the page read it."""

    def __init__(self, current: dict[str, Any] | None) -> None:
        super().__init__("this clip was answered elsewhere since the page loaded it")
        self.current = current


class AnswerStore:
    def __init__(self, path: Path, durations_seconds: dict[str, float]) -> None:
        # Resolved, so two spellings of one file share a lock.
        path = path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._history_path = path.with_suffix(".history.jsonl")
        # The operating system drops the lock when the process ends, so a crash cannot leave it held.
        self._lock_descriptor: int | None = os.open(path.with_suffix(".lock"), os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try_lock_exclusive(self._lock_descriptor)
        except BlockingIOError as exc:
            os.close(self._lock_descriptor)
            raise RuntimeError(
                f"another review server is already using {path}; use its page, or stop it first"
            ) from exc
        self._durations_seconds = durations_seconds
        self._lock = threading.Lock()
        self._answers: dict[str, dict[str, Any]] = {}
        if path.exists():
            # A damaged file must stop the page, not start an empty one that overwrites the work.
            try:
                self._answers = json.loads(path.read_text(encoding="utf-8"))
            except ValueError:
                self.close()
                raise

    def close(self) -> None:
        if self._lock_descriptor is not None:
            os.close(self._lock_descriptor)
            self._lock_descriptor = None

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return dict(self._answers)

    def record(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and save one answer; raises ValueError for anything the page should not send.

        ``base_version`` is the version of this clip's answer the page was showing, 0 for none. An
        outdated one raises AnswerConflictError, so a tab left open cannot replace a newer answer.
        """
        item = payload.get("item")
        if item not in self._durations_seconds:
            raise ValueError("unknown clip")
        answer = payload.get("answer")
        if answer not in ANSWERS:
            raise ValueError(f"answer must be one of {ANSWERS}")
        base_version = payload.get("base_version")
        if type(base_version) is not int:
            raise ValueError("base_version must be a whole number; reload the page")
        start, end = payload.get("start_seconds"), payload.get("end_seconds")
        mark_source = payload.get("mark_source")
        if (start is None) != (end is None):
            raise ValueError("a mark needs both a start and an end")
        if start is not None:
            start, end = float(start), float(end)
            if not (math.isfinite(start) and math.isfinite(end) and 0.0 <= start < end):
                raise ValueError("the end mark must come after the start mark")
            if end > self._durations_seconds[item] + 0.01:
                raise ValueError("the mark is past the end of the clip")
            if mark_source not in MARK_SOURCES:
                raise ValueError(f"mark_source must be one of {MARK_SOURCES}")
        saved = {
            "version": base_version + 1,
            "answer": answer,
            "start_seconds": start,
            "end_seconds": end,
            "mark_source": mark_source if start is not None else None,
            "heard_full_clip": bool(payload.get("heard_full_clip")),
            "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
        with self._lock:
            current = self._answers.get(item)
            if base_version != (current["version"] if current else 0):
                raise AnswerConflictError(current)
            # History first: a crash in between then leaves an extra line, never a missing one.
            with self._history_path.open("a", encoding="utf-8") as history:
                history.write(json.dumps({"item": item, **saved}) + "\n")
                history.flush()
                os.fsync(history.fileno())
            updated = {**self._answers, item: saved}
            write_json_atomically(self._path, updated)
            self._answers = updated
        return saved
