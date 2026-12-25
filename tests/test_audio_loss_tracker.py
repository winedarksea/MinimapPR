from __future__ import annotations

from dataclasses import replace

import pytest

from minimappr.core.audio_loss_events import (
    NANOSECONDS_PER_SECOND,
    LossSettled,
    OutageStarted,
    OutageWithdrawn,
)
from minimappr.core.audio_loss_tracker import AudioLossTracker
from tests.audio_outage_fixtures import FRAME_SAMPLES, ManualClock, SimulatedNode, sent_now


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
    node.capture_seconds(3.0)  # Right after it: only measurable if the new stream still stands.
    assert [event.lost_seconds for event in _run_on(node, tracker)] == [None, pytest.approx(3.0)]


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


@pytest.mark.parametrize("second_pause_seconds", [0.6, 1.5])
def test_uploads_that_falter_again_do_not_hide_the_outage(clock, tracker, second_pause_seconds) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 5.0)
    last_heard_ns, last_heard_seconds = clock.wall_ns(), clock.seconds
    held = node.capture_seconds(0.4)
    node.capture_seconds(30.0)
    for frame in sent_now(clock, held):
        tracker.observe(frame)
    node.capture_seconds(second_pause_seconds)

    (loss,) = _run_on(node, tracker)

    assert loss.lost_seconds == pytest.approx(30.0 + second_pause_seconds, abs=0.11)
    assert loss.window.server_start_ns == last_heard_ns
    assert loss.window.monotonic_start_seconds == pytest.approx(last_heard_seconds)
    assert loss.window.duration_seconds() >= 30.0


@pytest.mark.parametrize("backlog_seconds", [3.0, 9.0])
def test_a_backlog_that_drains_slowly_still_belongs_to_its_outage(clock, tracker, backlog_seconds) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 5.0)
    last_heard_ns = clock.wall_ns()
    held = node.capture_seconds(backlog_seconds)
    lost = node.capture_seconds(30.0)
    resumed_ns = clock.wall_ns()
    for frame in held:  # As slowly as it was captured, while live audio is dropped.
        lost.append(node.capture())
        tracker.observe(*sent_now(clock, [frame]))

    (loss,) = _run_on(node, tracker)

    assert loss.lost_frames == len(lost)
    assert loss.window.server_start_ns == last_heard_ns
    assert loss.window.server_end_ns == pytest.approx(resumed_ns, abs=0.11 * NANOSECONDS_PER_SECOND)


def test_a_gap_after_the_backlog_is_through_is_not_blamed_on_the_old_pause(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 5.0)
    held = node.capture_seconds(1.5)
    for frame in sent_now(clock, held):
        tracker.observe(frame)
    node.stream(tracker.observe, 1.0)
    # The node keeps sending but loses audio before sending it.
    node.samples += 3 * 16_000
    (loss,) = _run_on(node, tracker)
    assert loss.lost_seconds == pytest.approx(3.0)
    assert loss.window.duration_seconds() == pytest.approx(0.0)


def test_regular_slow_uploads_never_grow_into_one_long_pause(clock, tracker) -> None:
    node = SimulatedNode(clock)
    for index in range(200):
        batch = node.capture_seconds(1.0)
        clock.seconds += 0.05 if index % 2 else -0.05  # Upload times jitter.
        for frame in sent_now(clock, batch):
            tracker.observe(frame)
    node.capture_seconds(4.0)
    (loss,) = _run_on(node, tracker)
    assert loss.lost_seconds == pytest.approx(4.0)
    # From the last batch on: that it came 0.1 s late is jitter, not an earlier break.
    assert loss.window.duration_seconds() == pytest.approx(4.1, abs=0.06)


@pytest.mark.parametrize("batch_seconds", [0.1, 1.0])
def test_a_count_that_fell_short_does_not_tie_later_losses_to_an_old_outage(clock, tracker, batch_seconds) -> None:
    node = SimulatedNode(clock)

    def stream(seconds: float) -> list:
        events = []
        for _ in range(round(seconds / batch_seconds)):
            for frame in sent_now(clock, node.capture_seconds(batch_seconds)):
                tracker.observe(frame)
            events += tracker.collect()
        return events

    stream(5.0)
    node.capture_seconds(30.0)
    node.samples -= 16_000  # Its audio clock stood still for a second.
    node.sequence -= 10
    first = stream(60.0)
    node.samples += 3 * 16_000  # Lost inside the node, which keeps sending.
    second = stream(14.0)
    node.capture_seconds(5.0)
    third = stream(14.0)

    assert [event.lost_seconds for event in first + second + third] == [pytest.approx(s) for s in (29.0, 3.0, 5.0)]
    assert second[0].window.duration_seconds() <= batch_seconds + 0.01
    assert third[0].window.duration_seconds() == pytest.approx(5.0 + batch_seconds)


def test_uploads_after_an_unannounced_reset_do_not_lengthen_the_outage(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 60.0)
    clock.seconds += 30.0
    node.reboot(boot_session=node.boot_session, boot_id=node.boot_id)
    events = []
    for _ in range(6):
        for frame in sent_now(clock, node.capture_seconds(3.0)):
            tracker.observe(frame)
        events += tracker.collect()
    (loss,) = [event for event in events if isinstance(event, LossSettled)]
    assert loss.lost_seconds is None
    assert loss.window.duration_seconds() == pytest.approx(33.0)


def test_a_reboot_during_the_backlog_is_kept_apart_from_the_outage_before(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 5.0)
    held = node.capture_seconds(3.0)
    node.capture_seconds(30.0)
    (started,) = tracker.collect()
    for frame in sent_now(clock, held[:10]):
        tracker.observe(frame)
    clock.seconds += 6.0
    node.reboot(boot_session="boot-2", boot_id=78)

    outage, reboot = _run_on(node, tracker)

    assert (outage.outage_id, outage.node_restarted, outage.lost_seconds) == (started.outage_id, False, None)
    assert outage.window.duration_seconds() == pytest.approx(33.0)
    assert (reboot.node_restarted, reboot.lost_seconds) == (True, None)
    assert reboot.window.duration_seconds() == pytest.approx(6.1)


def test_a_reboot_after_everything_arrived_does_not_revive_the_silence_before(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 5.0)
    held = node.capture_seconds(12.0)
    (started,) = tracker.collect()
    for frame in sent_now(clock, held):
        tracker.observe(frame)
    node.stream(tracker.observe, 1.0)
    clock.seconds += 6.0
    node.reboot(boot_session="boot-2", boot_id=78)
    withdrawn, reboot = _run_on(node, tracker)
    assert withdrawn == OutageWithdrawn(node.node_id, started.outage_id)
    assert reboot.node_restarted and reboot.window.duration_seconds() == pytest.approx(6.1)


def test_a_second_outage_during_the_backlog_lengthens_the_first(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 5.0)
    held = node.capture_seconds(3.0)
    node.capture_seconds(30.0)
    for frame in sent_now(clock, held[:10]):
        tracker.observe(frame)
    node.capture_seconds(30.0)
    (loss,) = _run_on(node, tracker)
    assert loss.lost_seconds == pytest.approx(62.0)
    assert loss.window.duration_seconds() == pytest.approx(63.1)


def test_a_reboot_right_after_the_backlog_does_not_make_it_a_loss(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 5.0)
    held = node.capture_seconds(4.0)
    clock.seconds += 0.2  # All but the last moment arrived.
    for frame in sent_now(clock, held):
        tracker.observe(frame)
    clock.seconds += 6.0
    node.reboot(boot_session="boot-2", boot_id=78)
    (reboot,) = _run_on(node, tracker)
    assert reboot.node_restarted and reboot.window.duration_seconds() == pytest.approx(6.1)


def test_older_audio_a_full_node_drops_belongs_to_the_pause_that_filled_it(clock, tracker) -> None:
    node = SimulatedNode(clock)
    node.stream(tracker.observe, 20.0)
    held = []
    for _ in range(5):  # Falls behind, but never pauses for long.
        held += node.capture_seconds(1.5)
        tracker.observe(*sent_now(clock, [held.pop(0)]))
    held += node.capture_seconds(5.0)
    # What it dropped for lack of room is older than the pause that just ended.
    for frame in sent_now(clock, held[30:]):
        tracker.observe(frame)
    (loss,) = _run_on(node, tracker)
    assert loss.lost_seconds == pytest.approx(3.0)
    assert loss.window.duration_seconds() == pytest.approx(5.0)


def test_a_node_behind_since_its_reboot_is_not_taken_for_live(clock, tracker) -> None:
    node = SimulatedNode(clock)
    held = node.capture_seconds(20.0)  # Before the server first hears of it.
    for frame in sent_now(clock, held[:20]):
        tracker.observe(frame)
    node.capture_seconds(10.0)
    for frame in sent_now(clock, held[20:]):
        tracker.observe(frame)
    (loss,) = _run_on(node, tracker)
    assert loss.lost_seconds == pytest.approx(10.0)
    assert loss.window.duration_seconds() == pytest.approx(10.0)


def _outage_with_backlog(node: SimulatedNode, tracker: AudioLossTracker) -> list:
    held = node.capture_seconds(2.0)
    node.capture_seconds(3.0)
    for frame in sent_now(node.clock, held):
        tracker.observe(frame)
    return _run_on(node, tracker)


def test_a_count_that_fell_far_short_is_forgotten_in_time(clock, tracker) -> None:
    node = SimulatedNode(clock)
    for _ in range(5):
        node.stream(tracker.observe, 5.0)
        clock.seconds += 1.9  # Neither captured nor counted.
    node.stream(tracker.observe, 700.0)
    tracker.collect()
    (loss,) = _outage_with_backlog(node, tracker)
    assert loss.lost_seconds == pytest.approx(3.0)
    assert loss.window.duration_seconds() == pytest.approx(5.0)


def test_live_audio_is_found_again_when_the_frame_length_changes(clock, tracker) -> None:
    node = SimulatedNode(clock, sends_sample_index=False)
    for _ in range(300):
        clock.seconds += 0.1
        tracker.observe(replace(node.capture(), sample_count=2 * FRAME_SAMPLES))
    (loss,) = _outage_with_backlog(node, tracker)
    assert loss.lost_seconds == pytest.approx(3.0)
    assert loss.window.duration_seconds() == pytest.approx(5.0)


def test_an_outage_right_after_another_is_not_merged_with_it(clock, tracker) -> None:
    node = SimulatedNode(clock)

    def upload(batch) -> None:
        for frame in sent_now(clock, batch):
            tracker.observe(frame)

    for _ in range(20):
        upload(node.capture_seconds(1.0))
    node.capture_seconds(38.0)
    batch = node.capture_seconds(1.0)
    node_is_behind = node.capture_seconds(0.6)  # The link returns within a batch, for one upload.
    upload(batch)
    node.capture_seconds(7.0)
    upload(node.capture_seconds(1.0))
    first, second = _run_on(node, tracker)
    assert first.window.duration_seconds() == pytest.approx(39.6)
    assert second.lost_seconds == pytest.approx(7.0 + 0.1 * len(node_is_behind))
    assert second.window.duration_seconds() == pytest.approx(8.0)


def test_one_stall_after_an_outage_is_not_how_the_node_uploads(clock, tracker) -> None:
    node = SimulatedNode(clock)

    def upload(count: int) -> None:
        for frame in sent_now(clock, [held.pop(0) for _ in range(count)]):
            tracker.observe(frame)

    node.stream(tracker.observe, 20.0)
    held = node.capture_seconds(10.0)
    upload(2)
    held += node.capture_seconds(1.6)
    upload(78)  # 2 s of the first outage are still to come when the second begins.
    held += node.capture_seconds(5.0)
    del held[:50]
    upload(len(held))
    (loss,) = _run_on(node, tracker)
    assert loss.lost_seconds == pytest.approx(5.0)
    assert loss.window.duration_seconds() == pytest.approx(16.6)
