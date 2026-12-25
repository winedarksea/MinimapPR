"""The labeller's answers: one JSON file, rewritten atomically on every key press."""

from __future__ import annotations

import datetime
import json
import math
import threading
from pathlib import Path
from typing import Any

from scripts.coyote_review.common import write_json_atomically

ANSWERS = ("yes", "no", "unsure")
MARK_SOURCES = ("hand", "excerpt")


class AnswerStore:
    def __init__(self, path: Path, durations_seconds: dict[str, float]) -> None:
        self._path = path
        self._durations_seconds = durations_seconds
        self._lock = threading.Lock()
        self._answers: dict[str, dict[str, Any]] = {}
        if path.exists():
            # A damaged file must stop the page, not start an empty one that overwrites the work.
            self._answers = json.loads(path.read_text(encoding="utf-8"))

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return dict(self._answers)

    def record(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and save one answer; raises ValueError for anything the page should not send."""
        item = payload.get("item")
        if item not in self._durations_seconds:
            raise ValueError("unknown clip")
        answer = payload.get("answer")
        if answer not in ANSWERS:
            raise ValueError(f"answer must be one of {ANSWERS}")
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
            "answer": answer,
            "start_seconds": start,
            "end_seconds": end,
            "mark_source": mark_source if start is not None else None,
            "heard_full_clip": bool(payload.get("heard_full_clip")),
            "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        }
        with self._lock:
            updated = {**self._answers, item: saved}
            write_json_atomically(self._path, updated)
            self._answers = updated
        return saved
