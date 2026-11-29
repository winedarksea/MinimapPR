"""Nearest-node selection: hysteresis, dwell, coverage gaps, explicit reasons."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.object_render.listener_frame_trajectories import listener_pose_for_node
from minimappr.object_render.nearest_node_selection import (
    NearestNodeSelectionConfig,
    NodeCoverage,
    NodeSelectionReason,
    node_coverage_from_timeline_blocks,
    select_nearest_node_segments,
)
from minimappr.object_render.source_propagation_timing import NANOSECONDS_PER_SECOND
from minimappr.recording_store import RawRecordingStoreReader, RawRecordingStoreWriter, TimelineBlockReader
from tests.cross_node_render_test_support import T0_NS, full_coverage, node_pose, propagation_for_waypoints
from tests.recording_store_test_support import (
    FRAME_DURATION_NS,
    FRAME_SAMPLES,
    append_node_frame,
    pcm16_exact_frame,
    sensor_ids_for_node,
)

NODE_A = node_pose("a", (0.0, 0.0, 1.5))
NODE_B = node_pose("b", (60.0, 0.0, 1.5))
LISTENER = listener_pose_for_node(NODE_A)
SECOND_NS = NANOSECONDS_PER_SECOND


def _select(propagation, *, seconds, coverages=None, config=NearestNodeSelectionConfig()):
    return select_nearest_node_segments(
        source_id="bird-1",
        propagation=propagation,
        node_poses=[NODE_A, NODE_B],
        listener_pose=LISTENER,
        node_coverages=coverages or {"a": full_coverage("a"), "b": full_coverage("b")},
        start_time_ns=T0_NS,
        end_time_ns=T0_NS + int(seconds * SECOND_NS),
        config=config,
    )


def _assert_contiguous(selection, seconds):
    segments = selection.segments
    assert segments[0].start_time_ns == T0_NS
    assert segments[-1].end_time_ns == T0_NS + int(seconds * SECOND_NS)
    for earlier, later in zip(segments, segments[1:]):
        assert earlier.end_time_ns == later.start_time_ns
        assert earlier.node_id != later.node_id


def test_stationary_source_near_one_node_uses_it_throughout():
    selection = _select(propagation_for_waypoints([(0.0, (5.0, 3.0, 2.0))]), seconds=3.0)
    assert [(s.node_id, s.reason) for s in selection.segments] == [("a", NodeSelectionReason.INITIAL_NEAREST)]
    assert selection.switch_count == 0 and selection.suppressed_switch_count == 0
    assert selection.segments[0].distance_at_start_m == pytest.approx(np.sqrt(25 + 9 + 0.25))


def test_flyby_switches_once_past_the_hysteresis_point():
    propagation = propagation_for_waypoints([(0.0, (5.0, 5.0, 3.0)), (4.0, (55.0, 5.0, 3.0))])
    config = NearestNodeSelectionConfig()
    selection = _select(propagation, seconds=4.0, config=config)
    _assert_contiguous(selection, 4.0)
    assert [s.node_id for s in selection.segments] == ["a", "b"]
    switch = selection.segments[1]
    assert switch.reason is NodeSelectionReason.CLOSER_NODE_BEYOND_HYSTERESIS
    # At the switch B is >= 20 % nearer than A, and it happened within one step of that point.
    switch_seconds = (switch.start_time_ns - T0_NS) / SECOND_NS
    emission = propagation.emission_times(np.array([switch_seconds, switch_seconds - config.decision_step_seconds]), NODE_A.position_site_m)
    distance_a = propagation.track.distances_to(emission, NODE_A.position_site_m)
    distance_b = propagation.track.distances_to(emission, NODE_B.position_site_m)
    assert distance_b[0] <= config.switch_distance_ratio * distance_a[0]
    assert distance_b[1] > config.switch_distance_ratio * distance_a[1]
    assert switch.distance_at_start_m == pytest.approx(distance_b[0])
    # The midpoint crossing (equal distance) came well before the switch.
    assert selection.suppressed_switch_count > 0


def _midpoint_jitter_propagation(seconds=5.0, amplitude_m=3.0, period_s=0.2):
    times = np.arange(0.0, seconds + 1e-9, period_s / 2)
    waypoints = [(t, (30.0 + (amplitude_m if index % 2 else -amplitude_m), 4.0, 2.0)) for index, t in enumerate(times)]
    return propagation_for_waypoints(waypoints)


def test_hysteresis_prevents_flapping_at_the_midpoint():
    selection = _select(_midpoint_jitter_propagation(), seconds=5.0)
    assert selection.switch_count == 0
    assert selection.suppressed_switch_count > 10  # the nearest node changed many times; we held


def test_without_hysteresis_the_same_scene_flaps():
    no_hysteresis = NearestNodeSelectionConfig(switch_distance_ratio=1.0, minimum_dwell_seconds=0.0)
    selection = _select(_midpoint_jitter_propagation(), seconds=5.0, config=no_hysteresis)
    assert selection.switch_count >= 40  # ~one switch per 0.1 s half-period


def test_minimum_dwell_holds_a_fresh_choice():
    # Ratio would allow switching on every swing; the dwell alone limits switches to one per 0.5 s.
    config = NearestNodeSelectionConfig(switch_distance_ratio=1.0, minimum_dwell_seconds=0.5)
    selection = _select(_midpoint_jitter_propagation(), seconds=5.0, config=config)
    durations = [(s.end_time_ns - s.start_time_ns) / SECOND_NS for s in selection.segments[:-1]]
    assert all(duration >= 0.5 - 1e-9 for duration in durations)
    assert selection.switch_count <= 10


def test_coverage_gap_on_current_node_switches_and_returns():
    propagation = propagation_for_waypoints([(0.0, (5.0, 3.0, 2.0))])
    gap_start, gap_end = T0_NS + 1 * SECOND_NS, T0_NS + 2 * SECOND_NS
    coverages = {
        "a": NodeCoverage("a", ((T0_NS - SECOND_NS, gap_start), (gap_end, T0_NS + 10 * SECOND_NS))),
        "b": full_coverage("b"),
    }
    selection = _select(propagation, seconds=4.0, coverages=coverages)
    _assert_contiguous(selection, 4.0)
    assert [(s.node_id, s.reason) for s in selection.segments] == [
        ("a", NodeSelectionReason.INITIAL_NEAREST),
        ("b", NodeSelectionReason.CURRENT_NODE_UNAVAILABLE),
        ("a", NodeSelectionReason.CLOSER_NODE_BEYOND_HYSTERESIS),
    ]
    # Leaves A before its capture span (+ margin) reaches the gap, returns once A covers again and the dwell passed.
    a_capture_delay_ns = int(np.sqrt(25 + 9 + 0.25) / 343.2 * SECOND_NS)
    assert selection.segments[1].start_time_ns + a_capture_delay_ns < gap_start
    assert selection.segments[2].start_time_ns + a_capture_delay_ns >= gap_end


def test_no_coverage_gives_explicit_silence_then_recovers():
    propagation = propagation_for_waypoints([(0.0, (5.0, 3.0, 2.0))])
    coverages = {
        "a": NodeCoverage("a", ((T0_NS + 2 * SECOND_NS, T0_NS + 10 * SECOND_NS),)),
        "b": NodeCoverage("b", ()),
    }
    selection = _select(propagation, seconds=3.0, coverages=coverages)
    assert [(s.node_id, s.reason) for s in selection.segments] == [
        (None, NodeSelectionReason.NO_NODE_AVAILABLE),
        ("a", NodeSelectionReason.NODE_AVAILABLE_AGAIN),
    ]
    assert selection.segments[0].distance_at_start_m is None
    assert selection.node_ids_used == ("a",)


def test_missing_node_coverage_raises():
    with pytest.raises(ValueError, match="no coverage"):
        _select(propagation_for_waypoints([(0.0, (5.0, 3.0, 2.0))]), seconds=1.0, coverages={"a": full_coverage("a")})


@pytest.mark.parametrize(
    "kwargs",
    [{"decision_step_seconds": 0.0}, {"switch_distance_ratio": 0.0}, {"switch_distance_ratio": 1.1},
     {"minimum_dwell_seconds": -1.0}, {"coverage_margin_seconds": -0.1}],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        NearestNodeSelectionConfig(**kwargs)


def test_coverage_from_raw_store_blocks_marks_the_lost_frame(tmp_path):
    sensors = sensor_ids_for_node("n1", 2)
    writer = RawRecordingStoreWriter(session_id="s", session_directory=tmp_path / "s", node_channel_map={"n1": sensors})
    writer.start()
    rng = np.random.default_rng(3)
    for slot in [0, 1, 2, 4, 5]:  # slot 3 lost
        append_node_frame(writer, sensors, T0_NS + slot * FRAME_DURATION_NS, pcm16_exact_frame(rng, 2))
    writer.close(timeout_seconds=10)
    node_reader = RawRecordingStoreReader(tmp_path / "s").open_node("n1")
    reader = TimelineBlockReader(node_reader, timeline_start_time_ns=T0_NS, block_sample_count=FRAME_SAMPLES * 2 + 7)
    coverage = node_coverage_from_timeline_blocks("n1", reader.blocks(), timeline=reader.timeline)
    assert coverage.covered_intervals_ns == (
        (T0_NS, T0_NS + 3 * FRAME_DURATION_NS),
        (T0_NS + 4 * FRAME_DURATION_NS, T0_NS + 6 * FRAME_DURATION_NS),
    )
    assert coverage.covers(T0_NS + 10, T0_NS + 3 * FRAME_DURATION_NS)
    assert not coverage.covers(T0_NS + 2 * FRAME_DURATION_NS, T0_NS + 4 * FRAME_DURATION_NS + 1)
