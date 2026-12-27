"""Whether a pipeline stage fails, judged by its last results.

One rule for a call every half second and one an hour, because only results are counted:
a fault begins when the last results have too many failures for a stage that fails at
``working_share``, and ends when they have too many successes for one that fails at
``failing_share``. "The last results" are the 1, 2, ... or ``MAX_REMEMBERED_RESULTS``
newest ones, whichever tell most. The time between the results tells nothing, so silence
changes nothing. The wanted behaviour is a table in docs/ux_review_progress.md, 1F.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from itertools import islice

_NANOSECONDS_PER_SECOND = 1_000_000_000
# A stage that fails at 70 % needs about 80 results to be told from one that fails at 40 %.
MAX_REMEMBERED_RESULTS = 250
# In a row, before a fault is reported. Fewer than end a report (13), but a stage that fails at
# 70 % has them once in 20,000 sounds. Bursts that end with a few successes are no repair.
REPAIR_LIKE_SUCCESSES = 8


@dataclass(frozen=True, slots=True)
class StageFailureLimits:
    # Settings: detection_health_*, described in core/detection_progress_settings.py.
    stall_seconds: float = 60.0
    failures_in_a_row: int = 17
    # Not settings: the grid of the table was simulated for these two.
    working_share: float = 0.4
    failing_share: float = 0.7


def _evidence_against(assumed_share: float, count: int, total: int) -> float:
    """Log likelihood ratio of ``count`` of ``total`` against a share of at most ``assumed_share``."""
    share = count / total
    if share <= assumed_share:
        return 0.0
    evidence = share * math.log(share / assumed_share)
    if share < 1.0:
        evidence += (1.0 - share) * math.log((1.0 - share) / (1.0 - assumed_share))
    return evidence * total


class StageFailureWatch:
    def __init__(self, limits: StageFailureLimits) -> None:
        self.limits = limits
        # (started, has failed), newest last.
        self._last_results: deque[tuple[int, bool]] = deque(maxlen=MAX_REMEMBERED_RESULTS)
        # What that many failures in a row amount to; other mixes must amount to as much.
        self._enough_evidence = limits.failures_in_a_row * math.log(1.0 / limits.working_share) - 1e-9
        self._fault_began_ns: int | None = None
        self._successes_in_a_row = 0
        # Counted from the first failure after what looked like a repair; None: no such one.
        self._results_since_relapse: int | None = None
        self._has_had_success_in_fault = False
        self.is_failing = False

    def item_finished(self, *, started_ns: int, finished_ns: int, has_failed: bool) -> None:
        self._last_results.append((started_ns, has_failed))
        self._note_relapse(has_failed)
        if has_failed:
            self._look_for_fault(finished_ns)
        elif self._fault_began_ns is not None:
            self._has_had_success_in_fault = True
            first = self._first_of_telling_results(False, 1.0 - self.limits.failing_share)
            if first is not None:
                self._forget_results_before(first)
                self._fault_began_ns = None
                self.is_failing = False

    def _note_relapse(self, has_failed: bool) -> None:
        """A burst of failures that was repaired before it was reported must not be reported,
        by its age alone, with the next single failure."""
        if self._results_since_relapse is not None:
            self._results_since_relapse += 1
        if not has_failed:
            self._successes_in_a_row += 1
            return
        if self._successes_in_a_row >= REPAIR_LIKE_SUCCESSES:
            self._results_since_relapse = 1
        self._successes_in_a_row = 0

    def _fails_again_since_relapse(self) -> bool:
        """Half the evidence is enough, as there is the burst as well."""
        if self._results_since_relapse is None:
            return True
        evidence, _count = self._most_telling_results(True, self.limits.working_share, self._results_since_relapse)
        return evidence >= self._enough_evidence / 2

    def _look_for_fault(self, now_ns: int) -> None:
        if self.is_failing:
            return
        first = self._first_of_telling_results(True, self.limits.working_share)
        if first is None:
            return
        if self._fault_began_ns is None:
            self._forget_results_before(first)
            self._results_since_relapse = None
            self._fault_began_ns = self._last_results[0][0]
            self._has_had_success_in_fault = any(not has_failed for _started_ns, has_failed in self._last_results)
        # Shorter than that it may be a hiccup.
        has_lasted = now_ns - self._fault_began_ns >= self.limits.stall_seconds * _NANOSECONDS_PER_SECOND
        self.is_failing = has_lasted and self._fails_again_since_relapse()

    def _forget_results_before(self, first: int) -> None:
        """At each change: old results would count against the new state, and it would flicker."""
        for _ in range(first):
            self._last_results.popleft()

    def _first_of_telling_results(self, wanted: bool, assumed_share: float) -> int | None:
        """Index of the first of the newest results that hold enough evidence, and most of it."""
        evidence, count = self._most_telling_results(wanted, assumed_share, len(self._last_results))
        return len(self._last_results) - count if evidence >= self._enough_evidence else None

    def _most_telling_results(self, wanted: bool, assumed_share: float, among_newest: int) -> tuple[float, int]:
        """(evidence, how many of the newest results hold it)."""
        best_evidence, best_count = 0.0, 0
        wanted_count = 0
        for total, (_started_ns, has_failed) in enumerate(islice(reversed(self._last_results), among_newest), start=1):
            if has_failed is not wanted:
                continue
            wanted_count += 1
            evidence = _evidence_against(assumed_share, wanted_count, total)
            if evidence >= best_evidence:
                best_evidence, best_count = evidence, total
        return best_evidence, best_count

    @property
    def has_only_failures(self) -> bool:
        """No success since the fault began."""
        return self.is_failing and not self._has_had_success_in_fault

    @property
    def fault_began_ns(self) -> int | None:
        return self._fault_began_ns if self.is_failing else None
