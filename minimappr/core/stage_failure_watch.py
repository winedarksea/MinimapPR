"""Whether a pipeline stage fails, judged by its last results at any rate of sounds.

Counted in results, not in minutes: at two sounds a second and at one in ten minutes
the same number of results tells the same. Two kinds of evidence:

* a run: many failures in a row, or a few over a long time, without one success;
* a share: more failures among the last results than a mostly working stage has by chance.

A fault stays until results speak against it. Silence is no success.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

_NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True, slots=True)
class StageFailureLimits:
    """Settings: ``detection_health_*``, described in core/detection_progress_settings.py."""

    stall_seconds: float = 60.0
    failure_share: float = 0.6
    failure_end_share: float = 0.45
    failure_window_max_items: int = 150
    # This many equal results in a row are taken as proof, of a fault and of its end.
    failure_run_items: int = 15
    # Fewer failures in a row are, when they lasted this long.
    failure_min_items: int = 4
    failure_sparse_seconds: float = 900.0
    # How far the share of few results must be above ``failure_end_share``, in standard
    # errors: 8 failures of 8, 15 of 18 or 26 of 36 are enough, 6 of 10 are not.
    share_standard_errors: float = 3.0


class StageFailureWatch:
    def __init__(self, limits: StageFailureLimits) -> None:
        self.limits = limits
        self._last_finished_ns = 0
        # Equal results in a row, up to now.
        self._run_has_failed = False
        self._run_count = 0
        self._run_started_ns = 0
        # A fault ended with one success, and no long run of them has confirmed it yet.
        self._is_recovery_unconfirmed = False
        self._forget()

    def _forget(self) -> None:
        self._last_results: deque[bool] = deque()
        self._failed_count = 0
        self._suspected_ns: int | None = None
        # Of the fault that is suspected or found.
        self._fault_began_ns: int | None = None
        self.is_failing = False

    def item_finished(self, *, started_ns: int, finished_ns: int, has_failed: bool) -> None:
        if self._run_count == 0 or has_failed != self._run_has_failed:
            if self.is_failing and self._has_failed_all_along() and not self._is_recovery_unconfirmed:
                # It works again. Not believed twice: that stage fails most of the time.
                self._forget()
                self._is_recovery_unconfirmed = True
            self._run_has_failed, self._run_count, self._run_started_ns = has_failed, 0, started_ns
        self._run_count += 1
        self._last_finished_ns = finished_ns
        self._add_result(has_failed)
        self._judge()

    def _add_result(self, has_failed: bool) -> None:
        self._last_results.append(has_failed)
        self._failed_count += has_failed
        if len(self._last_results) > self.limits.failure_window_max_items:
            self._failed_count -= self._last_results.popleft()

    def _judge(self) -> None:
        if self._is_long_run():
            if self._run_has_failed:
                self.is_failing = True
                if self._fault_began_ns is None:
                    self._fault_began_ns = self._run_started_ns
            else:
                self._forget()
                self._is_recovery_unconfirmed = False
            return
        failed_share = self._failed_count / len(self._last_results)
        if failed_share < self.limits.failure_end_share:
            self.is_failing, self._suspected_ns, self._fault_began_ns = False, None, None
        elif self._suspected_ns is None:
            if self._run_has_failed and self._is_mostly_failing(failed_share):
                self._suspected_ns = self._last_finished_ns
                if self._fault_began_ns is None:
                    self._fault_began_ns = self._run_started_ns
        elif self._last_finished_ns - self._suspected_ns >= self.limits.stall_seconds * _NANOSECONDS_PER_SECOND:
            self.is_failing = True

    def _is_long_run(self) -> bool:
        """Up to the last result, not to now: a short burst and then silence proves nothing."""
        lasted_seconds = (self._last_finished_ns - self._run_started_ns) / _NANOSECONDS_PER_SECOND
        if self._run_count >= self.limits.failure_run_items and lasted_seconds >= self.limits.stall_seconds:
            return True
        return (
            self._run_has_failed
            and self._run_count >= self.limits.failure_min_items
            and lasted_seconds >= self.limits.failure_sparse_seconds
        )

    def _is_mostly_failing(self, failed_share: float) -> bool:
        end_share = self.limits.failure_end_share
        standard_error = math.sqrt(end_share * (1.0 - end_share) / len(self._last_results))
        return (
            failed_share >= self.limits.failure_share
            and failed_share - end_share >= self.limits.share_standard_errors * standard_error
        )

    def _has_failed_all_along(self) -> bool:
        """A long run of failures, and no success since the fault began."""
        return (
            self._run_has_failed
            and self._fault_began_ns is not None
            and self._run_started_ns <= self._fault_began_ns
            and self._is_long_run()
        )

    @property
    def has_only_failures(self) -> bool:
        return self.is_failing and (self._failed_count == len(self._last_results) or self._has_failed_all_along())

    @property
    def fault_began_ns(self) -> int | None:
        """At the latest: a stage that mostly fails may have begun before it was noticed."""
        return self._fault_began_ns if self.is_failing else None
