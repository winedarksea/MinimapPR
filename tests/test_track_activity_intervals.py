"""M8 track activity intervals: gap merging, label rule, bounded memory, write retry."""

from __future__ import annotations

from types import SimpleNamespace

from minimappr.core.track_activity_intervals import (
    TrackActivityIntervalAccumulator,
    TrackActivityIntervalConfig,
    record_classified_track_activity,
    track_activity_interval_config_from_seconds,
)
from tests.trajectory_recorder_fakes import SECOND_NS

GAP_NS = 3 * SECOND_NS
SPAN_NS = SECOND_NS // 10


def _accumulator(**overrides) -> TrackActivityIntervalAccumulator:
    values = dict(merge_gap_ns=GAP_NS, observation_span_ns=SPAN_NS)
    values.update(overrides)
    return TrackActivityIntervalAccumulator(TrackActivityIntervalConfig(**values))


def _spans(intervals) -> list[tuple[str, int, int, str | None]]:
    return sorted((item.track_id, item.start_ns, item.end_ns, item.label) for item in intervals)


def test_config_from_seconds_uses_the_settings_units() -> None:
    config = track_activity_interval_config_from_seconds(merge_gap_seconds=3.0, observation_span_seconds=0.08)
    assert (config.merge_gap_ns, config.observation_span_ns) == (3 * SECOND_NS, 80_000_000)


def test_observations_closer_than_the_gap_extend_one_interval_and_farther_ones_split() -> None:
    accumulator = _accumulator()
    for time_ns in (0, 2 * SECOND_NS, 4 * SECOND_NS):
        accumulator.observe_classification(track_id="t", time_ns=time_ns, label="robin", label_category="wildlife", node_id="n")
    accumulator.observe_classification(track_id="t", time_ns=10 * SECOND_NS, label="robin", label_category="wildlife", node_id="n")
    assert _spans(accumulator.take_changed_intervals()) == [
        ("t", 0, 4 * SECOND_NS + SPAN_NS, "robin"),
        ("t", 10 * SECOND_NS, 10 * SECOND_NS + SPAN_NS, "robin"),
    ]


def test_extension_rewrites_the_same_interval_id() -> None:
    accumulator = _accumulator()
    accumulator.observe_applied_solve(track_id="t", time_ns=0, node_id="n")
    [first] = accumulator.take_changed_intervals()
    assert accumulator.take_changed_intervals() == []
    accumulator.observe_applied_solve(track_id="t", time_ns=SECOND_NS, node_id="n")
    [second] = accumulator.take_changed_intervals()
    assert second.interval_id == first.interval_id and second.end_ns == SECOND_NS + SPAN_NS


def test_out_of_order_observation_extends_the_start_backwards() -> None:
    accumulator = _accumulator()
    accumulator.observe_applied_solve(track_id="t", time_ns=5 * SECOND_NS, node_id="n")
    accumulator.observe_applied_solve(track_id="t", time_ns=4 * SECOND_NS, node_id="n")
    assert _spans(accumulator.take_changed_intervals()) == [("t", 4 * SECOND_NS, 5 * SECOND_NS + SPAN_NS, None)]


def test_classification_adopts_the_unlabelled_interval_of_its_own_solve() -> None:
    accumulator = _accumulator()
    accumulator.observe_applied_solve(track_id="t", time_ns=0, node_id="n")
    accumulator.observe_classification(track_id="t", time_ns=0, label="robin", label_category="wildlife", node_id="n")
    [interval] = accumulator.take_changed_intervals()
    assert (interval.label, interval.label_category) == ("robin", "wildlife")


def test_a_different_label_on_the_same_track_opens_its_own_interval() -> None:
    accumulator = _accumulator()
    accumulator.observe_classification(track_id="t", time_ns=0, label="robin", label_category="wildlife", node_id="n")
    accumulator.observe_classification(track_id="t", time_ns=SECOND_NS, label="wren", label_category="wildlife", node_id="n")
    assert [item[3] for item in _spans(accumulator.take_changed_intervals())] == ["robin", "wren"]


def test_solve_after_a_label_inherits_it_and_extends_the_latest_interval() -> None:
    accumulator = _accumulator()
    accumulator.observe_classification(track_id="t", time_ns=0, label="robin", label_category="wildlife", node_id="n")
    accumulator.observe_applied_solve(track_id="t", time_ns=SECOND_NS, node_id="n")
    accumulator.observe_applied_solve(track_id="t", time_ns=9 * SECOND_NS, node_id="n")
    assert _spans(accumulator.take_changed_intervals()) == [
        ("t", 0, SECOND_NS + SPAN_NS, "robin"),
        ("t", 9 * SECOND_NS, 9 * SECOND_NS + SPAN_NS, "robin"),
    ]


def test_tracks_never_share_an_interval() -> None:
    accumulator = _accumulator()
    accumulator.observe_applied_solve(track_id="a", time_ns=0, node_id="n")
    accumulator.observe_applied_solve(track_id="b", time_ns=0, node_id="n")
    assert [item[0] for item in _spans(accumulator.take_changed_intervals())] == ["a", "b"]


def test_closed_intervals_are_evicted_only_after_their_write() -> None:
    accumulator = _accumulator()
    accumulator.observe_applied_solve(track_id="old", time_ns=0, node_id="n")
    accumulator.observe_applied_solve(track_id="new", time_ns=20 * SECOND_NS, node_id="n")
    taken = accumulator.take_changed_intervals()
    accumulator.requeue_unwritten(taken)  # the write failed
    accumulator.evict_closed_written_intervals()
    assert accumulator.open_interval_count() == 2
    assert len(accumulator.take_changed_intervals()) == 2
    accumulator.evict_closed_written_intervals()
    assert accumulator.open_interval_count() == 1  # "old" is more than the gap behind


def test_over_capacity_evicts_the_oldest_open_interval_and_counts_it() -> None:
    accumulator = _accumulator(max_open_intervals=2)
    for index in range(3):
        accumulator.observe_applied_solve(track_id=f"t{index}", time_ns=index, node_id="n")
    assert accumulator.open_interval_count() == 2
    assert accumulator.intervals_evicted_over_capacity == 1
    assert [item[0] for item in _spans(accumulator.take_changed_intervals())] == ["t1", "t2"]


class _ActivitySpy:
    def __init__(self) -> None:
        self.calls = []

    def record_track_activity(self, **kwargs) -> None:
        self.calls.append(kwargs)


def test_classified_activity_skips_abstentions_and_missing_tracks() -> None:
    spy = _ActivitySpy()
    labelled = {"timestamp_ns": 7, "label": "robin", "label_category": "wildlife", "confidence": 0.9, "source_node_id": "n"}
    record_classified_track_activity(spy, SimpleNamespace(id="t"), labelled)
    record_classified_track_activity(spy, None, labelled)
    record_classified_track_activity(spy, SimpleNamespace(id="t"), {**labelled, "label": "unknown"})
    record_classified_track_activity(spy, SimpleNamespace(id="t"), {**labelled, "confidence": 0.0})
    assert spy.calls == [
        {"track_id": "t", "time_ns": 7, "label": "robin", "label_category": "wildlife", "node_id": "n"}
    ]
