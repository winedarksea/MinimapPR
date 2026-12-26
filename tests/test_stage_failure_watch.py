"""A failing stage is told from a mostly working one at any rate of sounds, and steadily."""

from __future__ import annotations

import random
from collections.abc import Iterable

import pytest

from minimappr.core.stage_failure_watch import StageFailureLimits, StageFailureWatch

SECOND_NS = 1_000_000_000
SOUND_PERIODS_SECONDS = (0.5, 5.0, 60.0)


def _feed(watch: StageFailureWatch, has_failed: Iterable[bool], *, period_s: float, start_s: float = 1.0) -> list:
    """[(second, state)] of each change; state: None, "all" or "most"."""
    changes = []
    for number, failed in enumerate(has_failed):
        second = start_s + number * period_s
        finished_ns = int(second * SECOND_NS)
        watch.item_finished(started_ns=finished_ns, finished_ns=finished_ns, has_failed=failed)
        state = None if not watch.is_failing else "all" if watch.has_only_failures else "most"
        if state != (changes[-1][1] if changes else None):
            changes.append((second, state))
    return changes


def _random_results(share: float, count: int, seed: int) -> list[bool]:
    generator = random.Random(seed)
    return [generator.random() < share for _ in range(count)]


@pytest.mark.parametrize("period_s", SOUND_PERIODS_SECONDS)
@pytest.mark.parametrize("sounds_before", [0, 1000])
def test_a_stage_that_fails_at_70_percent_is_reported_steadily(period_s: float, sounds_before: int) -> None:
    cleared_count_by_seed = {}
    for seed in range(20):
        watch = StageFailureWatch(StageFailureLimits())
        assert _feed(watch, [False] * sounds_before, period_s=period_s) == []
        changes = _feed(watch, _random_results(0.7, 3000, seed), period_s=period_s, start_s=1 + sounds_before * period_s)
        assert changes[0][0] - sounds_before * period_s <= 200 + 200 * period_s, (seed, changes)
        assert watch.is_failing
        cleared_count_by_seed[seed] = sum(state is None for _second, state in changes)
    # Seed 19 begins with 15 failures in a row: its first success looks like a repair, but only once.
    assert {seed: count for seed, count in cleared_count_by_seed.items() if count} in ({}, {19: 1})


@pytest.mark.parametrize("period_s", SOUND_PERIODS_SECONDS)
def test_a_stage_that_fails_at_40_percent_is_not_reported(period_s: float) -> None:
    for seed in range(20):
        assert _feed(StageFailureWatch(StageFailureLimits()), _random_results(0.4, 3000, seed), period_s=period_s) == []


@pytest.mark.parametrize("period_s", [200.0, 600.0, 1800.0])
def test_a_quiet_site_that_only_fails_stays_reported_until_a_success(period_s: float) -> None:
    watch = StageFailureWatch(StageFailureLimits())
    changes = _feed(watch, [False] * 5 + [True] * 30 + [False], period_s=period_s)
    assert [state for _second, state in changes] == ["all", None]
    assert changes[0][0] <= 6 * period_s + max(900 + period_s, 3 * period_s)
    assert changes[1][0] == 1 + 35 * period_s


def test_a_few_failures_in_a_short_time_are_a_hiccup() -> None:
    assert _feed(StageFailureWatch(StageFailureLimits()), [True] * 40, period_s=1.0) == []
    assert _feed(StageFailureWatch(StageFailureLimits()), [False] * 9 + [True] * 6 + [False] * 9, period_s=30.0) == []


def test_a_repaired_stage_that_mostly_failed_is_healthy_after_a_run_of_successes() -> None:
    watch = StageFailureWatch(StageFailureLimits())
    assert _feed(watch, _random_results(0.7, 300, 1), period_s=30.0)
    changes = _feed(watch, [False] * 20, period_s=30.0, start_s=10_000)
    assert [state for _second, state in changes] == ["most", None]
    assert changes[1][0] - 10_000 <= 15 * 30


def test_the_fault_began_with_the_first_failure() -> None:
    watch = StageFailureWatch(StageFailureLimits())
    _feed(watch, [False] * 100 + [True] * 30, period_s=30.0, start_s=0)
    assert watch.fault_began_ns == 3000 * SECOND_NS


def test_the_memory_is_bounded() -> None:
    watch = StageFailureWatch(StageFailureLimits(failure_window_max_items=20))
    _feed(watch, [False, True] * 500, period_s=1.0)
    assert len(watch._last_results) == 20
    assert watch._failed_count == sum(watch._last_results)
