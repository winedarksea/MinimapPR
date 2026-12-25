"""Periodic counts of the pipeline's ordinary drops.

Most events end in a drop by design (too quiet, below the display threshold, a
duplicate). A line for each says nothing new, so after the first one per reason
they are only counted. Reasons not listed here may mean a fault and keep their
own rate-limited warning with details.
"""

from __future__ import annotations

import logging
import time
from typing import Callable

logger = logging.getLogger(__name__)

ORDINARY_DROP_REASONS: frozenset[str] = frozenset(
    {
        # localization
        "low_energy",
        "no_window",
        "onset_span_uncovered",
        "position_out_of_range",
        "gdop_above_ceiling",
        "low_localization_confidence",
        # classification
        "chunk_suppressed",
        "report_window_saturated",
        "texture_gate_flagged",
        "empty_classification",
        "cross_reporter_duplicate_merged",
        # rules
        "suppressed_by_zone",
        "below_display_threshold",
        "unknown_zero_confidence",
    }
)


class PipelineDropSummary:
    def __init__(self, interval_seconds: float, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._interval_seconds = interval_seconds
        self._clock = clock
        self._reasons_seen: set[tuple[str, str]] = set()
        self._counts: dict[tuple[str, str], int] = {}
        self._window_started_seconds = clock()

    def count(self, stage: str, reason: str) -> bool:
        """Count one ordinary drop; True when it is the first of its kind and worth its own line."""
        key = (stage, reason)
        self._counts[key] = self._counts.get(key, 0) + 1
        is_first = key not in self._reasons_seen
        self._reasons_seen.add(key)
        return is_first

    def log_if_due(self) -> None:
        if self._clock() - self._window_started_seconds >= self._interval_seconds:
            self.log_now()

    def log_now(self) -> None:
        now_seconds = self._clock()
        counts, self._counts = self._counts, {}
        window_seconds, self._window_started_seconds = now_seconds - self._window_started_seconds, now_seconds
        if counts:
            logger.info(
                "Pipeline drops in the last %.0f s: %s",
                window_seconds,
                ", ".join(f"{stage} {reason}={count}" for (stage, reason), count in sorted(counts.items())),
            )
