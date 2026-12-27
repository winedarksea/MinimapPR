"""A failing stage is told from a mostly working one at any rate of sounds, and steadily.

A reduced, seeded version of the table "When a stage is reported as failing" in
docs/ux_review_progress.md, 1F.
"""

from __future__ import annotations

import random
from collections.abc import Iterable

import pytest

from minimappr.core.stage_failure_watch import MAX_REMEMBERED_RESULTS, StageFailureLimits, StageFailureWatch

SECOND_NS = 1_000_000_000
SOUND_PERIODS_SECONDS = (0.5, 5.0, 60.0, 360.0, 3600.0)
HEALTHY_SOUNDS_BEFORE = (0, 300)
SEEDS = range(6)
SOUND_COUNT = 700


class _Stage:
    """A watch that is fed one result every ``period_s``."""

    def __init__(self, period_s: float, healthy_sounds_before: int = 0) -> None:
        self.watch = StageFailureWatch(StageFailureLimits())
        self.period_s = period_s
        self.second = 0.0
        assert self.feed([False] * healthy_sounds_before) == []

    def feed(self, results: Iterable[bool]) -> list[tuple[int, str | None]]:
        """[(number of the sound, state)] of each change; state: None, "all" or "most"."""
        changes = []
        state = self._state()
        for number, has_failed in enumerate(results, start=1):
            self.second += self.period_s
            finished_ns = int(self.second * SECOND_NS)
            self.watch.item_finished(started_ns=finished_ns, finished_ns=finished_ns, has_failed=has_failed)
            if self._state() != state:
                state = self._state()
                changes.append((number, state))
        return changes

    def _state(self) -> str | None:
        return None if not self.watch.is_failing else "all" if self.watch.has_only_failures else "most"


def _sounds_in_a_minute(period_s: float) -> int:
    """A fast site also waits until the failures have lasted that long."""
    return 1 + int(StageFailureLimits().stall_seconds / period_s)


def _random_results(share: float, seed: int) -> list[bool]:
    generator = random.Random(seed)
    return [generator.random() < share for _ in range(SOUND_COUNT)]


@pytest.mark.parametrize("period_s", SOUND_PERIODS_SECONDS)
@pytest.mark.parametrize("failure_share", [0.0, 0.1, 0.3, 0.4])
def test_up_to_40_percent_failures_are_never_reported(period_s: float, failure_share: float) -> None:
    for seed in SEEDS:
        assert _Stage(period_s).feed(_random_results(failure_share, seed)) == [], seed


@pytest.mark.parametrize("period_s", SOUND_PERIODS_SECONDS)
@pytest.mark.parametrize("healthy_sounds_before", HEALTHY_SOUNDS_BEFORE)
@pytest.mark.parametrize(("failure_share", "reported_within"), [(0.7, 200), (0.9, 60)])
def test_from_70_percent_failures_the_report_comes_and_stays(
    period_s: float, healthy_sounds_before: int, failure_share: float, reported_within: int
) -> None:
    for seed in SEEDS:
        stage = _Stage(period_s, healthy_sounds_before)
        changes = stage.feed(_random_results(failure_share, seed))
        assert changes[0][0] <= reported_within + _sounds_in_a_minute(period_s), (seed, changes)
        assert all(state is not None for _number, state in changes), (seed, changes)


@pytest.mark.parametrize("period_s", SOUND_PERIODS_SECONDS)
@pytest.mark.parametrize("healthy_sounds_before", HEALTHY_SOUNDS_BEFORE)
def test_only_failures_are_reported_with_the_17th(period_s: float, healthy_sounds_before: int) -> None:
    changes = _Stage(period_s, healthy_sounds_before).feed([True] * SOUND_COUNT)
    assert changes == [(max(17, _sounds_in_a_minute(period_s)), "all")]


@pytest.mark.parametrize("period_s", SOUND_PERIODS_SECONDS)
@pytest.mark.parametrize("failure_share", [0.5, 0.6])
def test_between_them_the_report_does_not_flicker(period_s: float, failure_share: float) -> None:
    for seed in SEEDS:
        for healthy_sounds_before in HEALTHY_SOUNDS_BEFORE:
            changes = _Stage(period_s, healthy_sounds_before).feed(_random_results(failure_share, seed))
            assert sum(state is None for _number, state in changes) <= 3, (seed, changes)


@pytest.mark.parametrize("period_s", SOUND_PERIODS_SECONDS)
@pytest.mark.parametrize("failure_share", [0.7, 0.9, 1.0])
def test_after_a_repair_the_report_ends_with_the_13th_success_at_the_latest(
    period_s: float, failure_share: float
) -> None:
    for seed in SEEDS:
        stage = _Stage(period_s)
        stage.feed(_random_results(failure_share, seed))
        changes = [change for change in stage.feed([False] * 100) if change[1] != "most"]
        assert len(changes) == 1 and changes[0][1] is None and changes[0][0] <= 13, (seed, changes)


@pytest.mark.parametrize("period_s", SOUND_PERIODS_SECONDS)
def test_one_success_among_failures_does_not_end_the_report(period_s: float) -> None:
    stage = _Stage(period_s)
    assert [state for _number, state in stage.feed([True] * 200)] == ["all"]
    assert [state for _number, state in stage.feed(([False] + [True] * 9) * 20)] == ["most"]


@pytest.mark.parametrize("is_failing", [False, True])
def test_silence_changes_nothing(is_failing: bool) -> None:
    stage = _Stage(30.0)
    stage.feed([is_failing] * 100)
    stage.second += 1_000_000
    assert stage.feed([is_failing]) == []
    assert stage.watch.is_failing is is_failing


@pytest.mark.parametrize("burst", [17, 30, 50, 200])
@pytest.mark.parametrize(("success_count", "failures_to_report"), [(8, 9), (12, 9), (13, 17)])
@pytest.mark.parametrize("silence_s", [1.0, 20.0, 40.0, 3600.0])
def test_a_burst_that_was_repaired_unreported_needs_new_failures(
    burst: int, success_count: int, failures_to_report: int, silence_s: float
) -> None:
    stage = _Stage(0.1)
    assert stage.feed([True] * burst + [False] * success_count) == []
    stage.period_s = silence_s
    assert stage.feed([True] * (failures_to_report - 1)) == []
    stage.second += 60
    # A short burst no longer counts for much; 17 are enough without any.
    assert stage.feed([True] * (18 - failures_to_report))[0][1] is not None


@pytest.mark.parametrize("pause_s", [31.0, 45.0, 600.0, 3600.0])
@pytest.mark.parametrize("failures", [4, 8, 9, 12, 19, 39])
@pytest.mark.parametrize("successes", [1, 2, 3])
def test_traffic_in_bursts_that_end_with_successes_is_reported_and_stays(
    failures: int, successes: int, pause_s: float
) -> None:
    if failures / (failures + successes) < 0.7:
        pytest.skip("in the grey zone")
    stage = _Stage(0.25)
    changes, number_before = [], 0
    for _burst in range(100):
        stage.second += pause_s
        changes += [(number_before + number, state) for number, state in stage.feed([True] * failures + [False] * successes)]
        number_before += failures + successes
    # Two bursts of the longest, or as many sounds as a steady stage with that share needs.
    assert changes[0][0] <= 85, changes
    assert all(state is not None for _number, state in changes), changes


def test_a_burst_that_goes_on_is_reported_after_a_minute() -> None:
    stage = _Stage(0.1)
    assert stage.feed([True] * 50) == []
    stage.second += 70
    assert stage.feed([True]) == [(1, "all")]


def test_a_few_failures_in_a_short_time_are_a_hiccup() -> None:
    assert _Stage(1.0).feed([True] * 40) == []
    assert _Stage(30.0).feed([False] * 9 + [True] * 6 + [False] * 9) == []


def test_the_fault_began_with_the_first_failure() -> None:
    stage = _Stage(30.0)
    stage.feed([False] * 100 + [True] * 30)
    assert stage.watch.fault_began_ns == 101 * 30 * SECOND_NS


def test_the_memory_is_bounded() -> None:
    stage = _Stage(1.0)
    stage.feed([False, True] * 500)
    assert len(stage.watch._last_results) == MAX_REMEMBERED_RESULTS
