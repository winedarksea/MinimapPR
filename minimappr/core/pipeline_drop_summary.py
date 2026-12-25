"""Periodic counts of the pipeline's ordinary drops.

Many events end in a drop by design (a duplicate, nothing recognised, below the
display threshold). A line for each says nothing new, so after the first one per reason
they are only counted. Reasons not listed here may mean a fault and keep their
own rate-limited warning with details.
"""

from __future__ import annotations

import logging
import time
from typing import Callable

logger = logging.getLogger(__name__)

# Only outcomes that say something about the sound or a setting, never about missing
# audio, timing or geometry. Those (no_window, onset_span_uncovered, low_energy: no
# usable microphone on the node that triggered; position_out_of_range: an unphysical
# solve) can start hours after boot and must warn then.
ORDINARY_DROP_REASONS: frozenset[str] = frozenset(
    {
        # The sound is still reported, with a direction or as heard-only instead of a position.
        "gdop_above_ceiling",  # the array cannot resolve range there
        "low_localization_confidence",  # faint or far
        # The same sound was already classified or reported.
        "chunk_suppressed",
        "report_window_saturated",  # over the per-window cap
        "cross_reporter_duplicate_merged",
        # The classifier ran and answered; when it cannot, the reason is
        # backend_failure or classification_unavailable.
        "empty_classification",
        "texture_gate_flagged",  # label demoted as noise-like
        "unknown_zero_confidence",  # stored, only not broadcast
        # The operator's own settings.
        "suppressed_by_zone",
        "below_display_threshold",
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
