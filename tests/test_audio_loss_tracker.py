from __future__ import annotations

import pytest

from minimappr.core.audio_loss_events import (
    NANOSECONDS_PER_SECOND,
    LossSettled,
    OutageStarted,
    OutageWithdrawn,
)
from minimappr.core.audio_loss_tracker import AudioLossTracker
from tests.audio_outage_fixtures import ManualClock, SimulatedNode, sent_now


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock()


@pytest.fixture
def tracker(clock: ManualClock) -> AudioLossTracker:
    return AudioLossTracker(monotonic_seconds=clock.monotonic)


def _run_on(node: SimulatedNode, tracker: AudioLossTracker, seconds: float = 12.0) -> list:
    """Stream normally until every gap has settled, collecting like the recorder does."""
    events = []
    for _ in range(round(seconds)):
        node.stream(tracker.observe, 1.0)
        events += tracker.collect()
    return events


@pytest.mark.parametrize("with_index, with_sequence", [(True, True), (True, False), (False, True), (False, False)])
def test_an_outage_is_one_loss_of_the_right_length(clock, tracker, with_index, with_sequence) -> None:
    node = SimulatedNode(clock, sends_sample_index=with_index, sends_sequence=with_sequence)
    node.stream(tracker.observe, 5.0)
    last_heard_ns = clock.wall_ns()
    lost = node.capture_seconds(4.0)
    node.counters = {"runner_publish_timeout_failures": 9}

    events = _run_on(node, tracker)

    assert len(events) == 1
    (loss,) = events
    assert isinstance(loss, LossSettled) and loss.is_outage and not loss.node_restarted
    assert loss.lost_seconds == pytest.approx(4.0)
    assert loss.lost_frames == (len(lost) if with_sequence else None)
    assert loss.window.server_start_ns == last_heard_ns
    assert loss.window.server_end_ns == pytest.approx(last_heard_ns + 4.1 * NANOSECONDS_PER_SECOND, abs=1000)
    assert loss.window.capture_start_ns == pytest.approx(lost[0].capture_start_ns, abs=1000)
    assert loss.window.capture_end_ns == pytest.approx(lost[-1].capture_end_ns, abs=1000)
    assert loss.window.before_diagnostics["runner_publish_timeout_failures"] == 4
    assert loss.window.after_diagnostics["runner_publish_timeout_failures"] == 9


def test_audio_sent_from_the_buffer_first_does_not_hide_the_outage_start(clock, tracker) -> None:
    # The node keeps the batch it could not send, with the counters from before
    # the outage, drops what followed, and uploads the kept batch first.
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 5.0)
    last_heard_ns = clock.wall_ns()
    kept = node.capture_seconds(0.4)
    node.capture_seconds(5.0)
    node.counters = {"runner_publish_timeout_failures": 9}
    for frame in sent_now(clock, kept):
        tracker.observe(frame)

    (loss,) = _run_on(node, tracker)

    assert loss.lost_seconds == pytest.approx(5.0)
    assert loss.window.server_start_ns == last_heard_ns
    assert loss.window.before_diagnostics["runner_publish_timeout_failures"] == 4
    assert loss.window.after_diagnostics["runner_publish_timeout_failures"] == 9


def test_short_gaps_are_losses_but_not_outages(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 1.0)
    for _ in range(3):
        node.capture_seconds(0.5)
        node.stream(tracker.observe, 1.0)

    events = _run_on(node, tracker)

    assert [event.is_outage for event in events] == [False] * 3
    assert sum(event.lost_seconds for event in events) == pytest.approx(1.5)


def test_exactly_the_minimum_is_not_an_outage(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 1.0)
    node.capture_seconds(2.0)
    assert [event.is_outage for event in _run_on(node, tracker)] == [False]


def test_late_audio_that_fills_the_gap_is_no_loss(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 1.0)
    late = node.capture_seconds(5.0)
    node.stream(tracker.observe, 3.0)
    for frame in reversed(sent_now(clock, late)):
        tracker.observe(frame)
    assert _run_on(node, tracker) == []


def test_only_the_part_that_stayed_missing_counts(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 1.0)
    missing = node.capture_seconds(5.0)
    node.stream(tracker.observe, 1.0)
    for frame in missing[10:20]:
        tracker.observe(frame)
        tracker.observe(frame)  # A second copy changes nothing.

    (loss,) = _run_on(node, tracker)

    assert loss.lost_seconds == pytest.approx(4.0)
    assert loss.lost_frames == 40


def test_a_reboot_has_unknown_loss_not_an_enormous_gap(clock, tracker) -> None:
    node = SimulatedNode(clock, samples=10**12, sequence=10**9)
    node.stream(tracker.observe, 2.0)
    clock.seconds += 6.0
    node.reboot(boot_session="boot-2", boot_id=78)

    (loss,) = _run_on(node, tracker)

    assert loss.node_restarted and loss.is_outage
    assert loss.lost_seconds is None and loss.lost_frames is None
    assert loss.window.duration_seconds() == pytest.approx(6.1)


@pytest.mark.parametrize("boot_id", [78, None])
def test_a_power_cut_that_repeats_the_boot_count_is_still_a_reboot(clock, tracker, boot_id) -> None:
    node = SimulatedNode(clock, boot_id=77 if boot_id else None)
    node.stream(tracker.observe, 60.0)
    clock.seconds += 6.0
    node.reboot(boot_session="boot-1", boot_id=boot_id)

    events = _run_on(node, tracker, seconds=30.0)

    assert [event.lost_seconds for event in events] == [None]
    assert events[0].window.duration_seconds() == pytest.approx(6.1)
    # Losses are measured again afterwards.
    node.capture_seconds(3.0)
    assert [event.lost_seconds for event in _run_on(node, tracker)] == [pytest.approx(3.0)]


def test_a_straggler_from_before_the_reboot_is_not_another_reboot(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 20.0)
    straggler = node.capture()
    clock.seconds += 6.0
    node.reboot(boot_session="boot-2", boot_id=78)
    node.stream(tracker.observe, 1.0)
    tracker.observe(straggler)
    assert len(_run_on(node, tracker)) == 1


@pytest.mark.parametrize("bits", [16, 32])
def test_sequence_wrap_is_no_gap(clock, tracker, bits) -> None:
    node = SimulatedNode(clock, sends_sample_index=False, sequence=2**bits - 20)

    def observe(frame) -> None:
        frame.sequence %= 2**bits
        tracker.observe(frame)

    node.stream(observe, 1.5)
    assert tracker.collect() == []
    node.capture_seconds(3.0)  # Lost, across the wrap.
    node.stream(observe, 5.0)
    late = node.capture()
    node.stream(observe, 1.0)
    observe(late)
    for _ in range(12):
        node.stream(observe, 1.0)
    assert [event.lost_seconds for event in tracker.collect()] == [pytest.approx(3.0)]


@pytest.mark.parametrize("step_seconds", [3600.0, 3.0, -3.0, -3600.0])
@pytest.mark.parametrize("with_index", [True, False])
def test_a_clock_step_is_no_loss(clock, tracker, step_seconds, with_index) -> None:
    node = SimulatedNode(clock, sends_sample_index=with_index, sends_sequence=with_index)
    node.stream(tracker.observe, 5.0)
    node.clock_error_ns += round(step_seconds * NANOSECONDS_PER_SECOND)
    assert _run_on(node, tracker, seconds=30.0) == []


def test_an_impossible_index_jump_is_not_reported_as_loss(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 5.0)
    node.samples += 10**9
    assert _run_on(node, tracker) == []


def test_store_and_forward_upload_keeps_its_own_gaps(clock, tracker) -> None:
    # Hours of audio uploaded at once: the capture clock vouches for the gap.
    node = SimulatedNode(clock)
    stored = node.capture_seconds(5.0)
    node.capture_seconds(60.0)
    stored += node.capture_seconds(5.0)
    clock.seconds += 3600.0
    for frame in sent_now(clock, stored):
        tracker.observe(frame)
    clock.seconds += 10.0
    settled = [event for event in tracker.collect() if isinstance(event, LossSettled)]
    assert [event.lost_seconds for event in settled] == [pytest.approx(60.0)]


def test_nodes_are_independent(clock, tracker) -> None:
    steady, lossy = SimulatedNode(clock), SimulatedNode(clock, node_id="node-b", samples=5_000_000, sequence=900)
    lossy.stream(tracker.observe, 1.0)
    steady.stream(tracker.observe, 1.0)
    lossy.capture_seconds(4.0)
    lossy.stream(tracker.observe, 1.0)
    events = _run_on(steady, tracker, seconds=9.0) + _run_on(lossy, tracker, seconds=9.0)
    losses = [event for event in events if isinstance(event, LossSettled) and event.node_id == "node-b"]
    assert losses[0].lost_seconds == pytest.approx(4.0)


def test_a_node_that_stays_away_is_ongoing_and_ends_as_the_same_outage(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 1.0)
    node.capture_seconds(9.5)
    assert tracker.collect() == []
    node.capture_seconds(1.0)
    (started,) = tracker.collect()
    assert isinstance(started, OutageStarted)
    node.capture_seconds(600.0)
    assert tracker.collect() == []

    (loss,) = _run_on(node, tracker)

    assert loss.outage_id == started.outage_id
    assert loss.lost_seconds == pytest.approx(610.5)


def test_a_silence_that_lost_nothing_is_withdrawn(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 1.0)
    held = node.capture_seconds(11.0)
    (started,) = tracker.collect()
    for frame in sent_now(clock, held):
        tracker.observe(frame)
    assert _run_on(node, tracker) == [OutageWithdrawn(node.node_id, started.outage_id)]


def test_a_reboot_ends_an_ongoing_outage(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 1.0)
    clock.seconds += 60.0
    (started,) = tracker.collect()
    node.reboot(boot_session="boot-2", boot_id=78)
    (loss,) = _run_on(node, tracker)
    assert (loss.outage_id, loss.node_restarted, loss.lost_seconds) == (started.outage_id, True, None)


def test_audio_the_node_never_captured_has_no_missing_frames(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 1.0)
    sequence = node.sequence
    node.capture_seconds(3.0)
    node.sequence = sequence
    (loss,) = _run_on(node, tracker)
    assert (loss.lost_seconds, loss.lost_frames) == (pytest.approx(3.0), 0)
