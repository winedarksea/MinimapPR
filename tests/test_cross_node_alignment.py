"""Cross-node alignment on analytic scenes: exact retarded-time placement, crossfades, time quality."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.object_render.cross_node_alignment import (
    LEVELS_NOT_MATCHED_NOTE,
    CrossNodeAlignmentConfig,
    NodeTimeQualitySummary,
    _segment_weights,
    align_stems_to_listener_timeline,
    fractional_delay_read,
    node_time_quality_summary,
)
from minimappr.object_render.listener_frame_trajectories import listener_pose_at_site_point, listener_pose_for_node
from minimappr.object_render.nearest_node_selection import (
    NearestNodeSelection,
    NodeSelectionReason,
    NodeSelectionSegment,
    select_nearest_node_segments,
)
from minimappr.object_render.source_propagation_timing import NANOSECONDS_PER_SECOND, EmissionTimeSolveError
from minimappr.recording_store import RawRecordingStoreReader, RawRecordingStoreWriter
from tests.cross_node_render_test_support import (
    SAMPLE_RATE_HZ,
    T0_NS,
    BandLimitedSource,
    cross_correlation_lag_samples,
    full_coverage,
    mono_stem,
    node_pose,
    propagation_for_waypoints,
    receiver_signal,
    residual_snr_db,
)
from tests.recording_store_test_support import FRAME_DURATION_NS, append_node_frame, pcm16_exact_frame, sensor_ids_for_node

NODE_A = node_pose("a", (0.0, 0.0, 1.5))
NODE_B = node_pose("b", (60.0, 0.0, 1.5))
POSES = {"a": NODE_A, "b": NODE_B}
GPS = {node_id: NodeTimeQualitySummary(node_id, {"gps_locked": 100}) for node_id in POSES}
SECOND_NS = NANOSECONDS_PER_SECOND
# Stems start before the listener window so capture times are inside them (B is up to ~0.2 s late).
STEM_LEAD_NS = SECOND_NS // 2


def _stems(source, propagation, seconds, start_offsets_ns=None):
    """Per-node stems; ``start_offsets_ns`` shifts a node's first packet time (its own timeline)."""
    count = int((seconds + 1.0) * SAMPLE_RATE_HZ)
    stems = {}
    for node_id, pose in POSES.items():
        start_ns = T0_NS - STEM_LEAD_NS + (start_offsets_ns or {}).get(node_id, 0)
        samples = receiver_signal(source, propagation, pose.position_site_m, start_time_ns=start_ns, sample_count=count)
        stems[node_id] = mono_stem(node_id, samples, start_ns)
    return stems


def _single_node_selection(node_id, seconds, listener_id="a"):
    segment = NodeSelectionSegment(node_id, T0_NS, T0_NS + int(seconds * SECOND_NS), NodeSelectionReason.INITIAL_NEAREST, None)
    return NearestNodeSelection("bird-1", listener_id, (segment,), 1, 0, 0)


def _truth(source, propagation, listener_position, seconds):
    return receiver_signal(source, propagation, listener_position, start_time_ns=T0_NS, sample_count=int(seconds * SAMPLE_RATE_HZ))


def test_fractional_delay_read_is_band_limited_exact():
    tone_hz = 6000.0
    samples = np.sin(2 * np.pi * tone_hz * np.arange(4000) / SAMPLE_RATE_HZ)
    positions = np.linspace(500.0, 3500.0, 977)  # arbitrary fractions
    values, outside = fractional_delay_read(samples, positions, kernel_taps=64, kaiser_beta=8.6)
    expected = np.sin(2 * np.pi * tone_hz * positions / SAMPLE_RATE_HZ)
    assert residual_snr_db(expected, values) > 70.0
    assert outside == 0
    _, outside = fractional_delay_read(samples, np.array([-1.0, 10.0, 4000.5]), kernel_taps=64, kaiser_beta=8.6)
    assert outside == 2


@pytest.mark.parametrize("node_b_start_offset_ns", [0, 7_777, 123_456_789])  # off-grid packet start times
def test_far_node_stem_lands_on_listener_timeline_stationary(node_b_start_offset_ns):
    seconds = 1.5
    source = BandLimitedSource.random(seed=1)
    propagation = propagation_for_waypoints([(0.0, (8.0, 6.0, 3.0))])
    stems = _stems(source, propagation, seconds, {"b": node_b_start_offset_ns})
    aligned = align_stems_to_listener_timeline(
        selection=_single_node_selection("b", seconds), node_stems=stems,
        node_poses=POSES, listener_pose=listener_pose_for_node(NODE_A), propagation=propagation,
        node_time_quality=GPS, sample_rate_hz=SAMPLE_RATE_HZ,
    )
    truth = _truth(source, propagation, NODE_A.position_site_m, seconds)
    lag, peak = cross_correlation_lag_samples(truth, aligned.samples)
    assert abs(lag) < 0.01 and peak > 0.9999
    assert residual_snr_db(truth, aligned.samples) > 60.0
    usage = aligned.node_usage[0]
    expected_offset = (np.linalg.norm(np.subtract((8, 6, 3), NODE_B.position_site_m))
                       - np.linalg.norm(np.subtract((8, 6, 3), NODE_A.position_site_m))) / 343.2
    assert usage.minimum_capture_offset_seconds == pytest.approx(expected_offset, abs=1e-9)
    assert usage.outside_stem_sample_count == 0
    assert aligned.all_used_nodes_gps_pps and aligned.notes == ()


def test_moving_source_with_node_switch_matches_listener_truth():
    seconds = 4.0
    source = BandLimitedSource.random(seed=2)
    propagation = propagation_for_waypoints([(-1.0, (-7.5, 5.0, 3.0)), (5.0, (67.5, 5.0, 3.0))])  # 12.5 m/s
    listener = listener_pose_at_site_point("site-listener", (20.0, -10.0, 1.7), compass_heading_deg=0.0)
    selection = select_nearest_node_segments(
        source_id="bird-1", propagation=propagation, node_poses=[NODE_A, NODE_B], listener_pose=listener,
        node_coverages={"a": full_coverage("a"), "b": full_coverage("b")},
        start_time_ns=T0_NS, end_time_ns=T0_NS + int(seconds * SECOND_NS),
    )
    assert [s.node_id for s in selection.segments] == ["a", "b"]
    aligned = align_stems_to_listener_timeline(
        selection=selection, node_stems=_stems(source, propagation, seconds), node_poses=POSES,
        listener_pose=listener, propagation=propagation, node_time_quality=GPS, sample_rate_hz=SAMPLE_RATE_HZ,
    )
    truth = _truth(source, propagation, listener.position_site_m, seconds)
    assert residual_snr_db(truth, aligned.samples) > 55.0  # Doppler-varying delay resampled exactly
    switch_index = int((selection.segments[1].start_time_ns - T0_NS) * SAMPLE_RATE_HZ // SECOND_NS)
    crossfade = slice(switch_index - 480, switch_index + 480)
    assert residual_snr_db(truth[crossfade], aligned.samples[crossfade]) > 55.0
    for window_start in range(0, truth.size - 9600, 9600):
        window = slice(window_start, window_start + 9600)
        lag, _ = cross_correlation_lag_samples(truth[window], aligned.samples[window])
        assert abs(lag) < 0.01
    assert aligned.crossfade_count == 1
    assert {u.node_id for u in aligned.node_usage} == {"a", "b"}
    assert aligned.notes == (LEVELS_NOT_MATCHED_NOTE,)


def test_silence_segment_and_short_segments_keep_unity_partition():
    boundaries = [0.100, 0.105, 0.300]  # second segment shorter than the 20 ms crossfade
    times = np.linspace(0.0, 0.4, 4001)
    weights = _segment_weights(times, 4, boundaries, 0.020)
    np.testing.assert_allclose(weights.sum(axis=0), 1.0, atol=1e-12)
    assert np.all(weights >= 0.0)
    hard = _segment_weights(times, 4, boundaries, 0.0)
    assert set(np.unique(hard)) <= {0.0, 1.0}


def test_no_node_segment_renders_silence():
    seconds = 1.0
    source = BandLimitedSource.random(seed=3)
    propagation = propagation_for_waypoints([(0.0, (8.0, 6.0, 3.0))])
    half = T0_NS + SECOND_NS // 2
    segments = (
        NodeSelectionSegment("a", T0_NS, half, NodeSelectionReason.INITIAL_NEAREST, 10.0),
        NodeSelectionSegment(None, half, T0_NS + SECOND_NS, NodeSelectionReason.NO_NODE_AVAILABLE, None),
    )
    aligned = align_stems_to_listener_timeline(
        selection=NearestNodeSelection("bird-1", "a", segments, 100, 1, 0), node_stems=_stems(source, propagation, seconds),
        node_poses=POSES, listener_pose=listener_pose_for_node(NODE_A), propagation=propagation,
        node_time_quality=GPS, sample_rate_hz=SAMPLE_RATE_HZ,
    )
    middle = SAMPLE_RATE_HZ // 2
    assert np.all(aligned.samples[middle + 480 :] == 0.0)
    assert np.any(aligned.samples[: middle - 480] != 0.0)
    assert aligned.crossfade_count == 1


def test_missing_inputs_and_rate_mismatch_raise():
    propagation = propagation_for_waypoints([(0.0, (8.0, 6.0, 3.0))])
    stems = _stems(BandLimitedSource.random(seed=4, tone_count=4), propagation, 0.1)
    kwargs = dict(selection=_single_node_selection("b", 0.1), node_stems=stems, node_poses=POSES,
                  listener_pose=listener_pose_for_node(NODE_A), propagation=propagation, sample_rate_hz=SAMPLE_RATE_HZ)
    with pytest.raises(ValueError, match="time quality"):
        align_stems_to_listener_timeline(node_time_quality={"a": GPS["a"]}, **kwargs)
    with pytest.raises(ValueError, match="Hz"):
        align_stems_to_listener_timeline(node_time_quality=GPS, **{**kwargs, "sample_rate_hz": 44_100})


def test_supersonic_trajectory_raises():
    propagation = propagation_for_waypoints([(0.0, (0.0, 10.0, 0.0)), (0.01, (100.0, 10.0, 0.0))])
    with pytest.raises(EmissionTimeSolveError):
        propagation.emission_times(np.linspace(0.0, 0.5, 50), (50.0, 0.0, 0.0))


def test_time_quality_summary_from_raw_store_and_note(tmp_path):
    sensors = sensor_ids_for_node("b", 1)
    writer = RawRecordingStoreWriter(session_id="s", session_directory=tmp_path / "s", node_channel_map={"b": sensors})
    writer.start()
    rng = np.random.default_rng(5)
    qualities = ["gps_locked", "gps_locked", "ntp_disciplined", None, "gps_holdover"]
    for slot, quality in enumerate(qualities):
        append_node_frame(writer, sensors, T0_NS + slot * FRAME_DURATION_NS, pcm16_exact_frame(rng, 1), time_quality=quality)
    writer.close(timeout_seconds=10)
    node_reader = RawRecordingStoreReader(tmp_path / "s").open_node("b")
    summary = node_time_quality_summary(node_reader)
    assert dict(summary.frame_count_by_time_quality) == {"gps_locked": 2, "ntp_disciplined": 1, "unknown": 1, "gps_holdover": 1}
    assert not summary.all_frames_gps_pps
    windowed = node_time_quality_summary(node_reader, start_time_ns=T0_NS, end_time_ns=T0_NS + 2 * FRAME_DURATION_NS)
    assert dict(windowed.frame_count_by_time_quality) == {"gps_locked": 2} and windowed.all_frames_gps_pps
    late = node_time_quality_summary(node_reader, start_time_ns=T0_NS + 4 * FRAME_DURATION_NS)
    assert late.all_frames_gps_pps  # holdover still counts as GPS-PPS

    propagation = propagation_for_waypoints([(0.0, (8.0, 6.0, 3.0))])
    aligned = align_stems_to_listener_timeline(
        selection=_single_node_selection("b", 0.1), node_stems=_stems(BandLimitedSource.random(seed=6, tone_count=4), propagation, 0.1),
        node_poses=POSES, listener_pose=listener_pose_for_node(NODE_A), propagation=propagation,
        node_time_quality={"b": summary}, sample_rate_hz=SAMPLE_RATE_HZ,
    )
    assert not aligned.all_used_nodes_gps_pps
    assert any("not all GPS-PPS" in note for note in aligned.notes)


@pytest.mark.parametrize(
    "kwargs",
    [{"fractional_delay_kernel_taps": 3}, {"fractional_delay_kernel_taps": 0}, {"fractional_delay_kaiser_beta": -1.0},
     {"switch_crossfade_seconds": -0.1}, {"block_sample_count": 0}],
)
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        CrossNodeAlignmentConfig(**kwargs)
