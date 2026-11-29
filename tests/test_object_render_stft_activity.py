"""STFT frame grid, activity masks, the activity gate and steering vectors (R4)."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.object_render.activity_frames import (
    activity_gate_for_samples,
    frames_overlapping_sample_spans,
    source_activity_frames,
)
from minimappr.object_render.steering_vectors import (
    angular_separation_deg,
    near_field_steering_vectors,
    source_positions_at_times,
)
from minimappr.object_render.stft_block_processing import (
    StftFrameGrid,
    analyse_frame_block,
    iterate_frame_blocks,
    overlap_add_frame_block,
)
from minimappr.object_render.types import SourceDirectionSample
from tests.object_render_simulation import (
    CENTRED_POSITIONS_M,
    SAMPLE_RATE_HZ,
    START_TIME_NS,
    source_position,
    static_trajectory,
)


@pytest.mark.parametrize(("size", "hop", "block"), [(1024, 256, 7), (512, 256, 3), (64, 16, 100)])
def test_wola_reconstructs_input_for_any_block_size(size: int, hop: int, block: int) -> None:
    rng = np.random.default_rng(0)
    signals = rng.standard_normal((3, 10_001))
    grid = StftFrameGrid(size, hop, signals.shape[1])
    output = np.zeros_like(signals)
    for first_frame, frame_count in iterate_frame_blocks(grid, block):
        overlap_add_frame_block(analyse_frame_block(signals, grid, first_frame, frame_count), grid, first_frame, output)
    np.testing.assert_allclose(output, signals, atol=1e-12)


def test_grid_rejects_non_integer_overlap() -> None:
    with pytest.raises(ValueError):
        StftFrameGrid(1024, 300, 100)


def test_frame_overlap_mask_matches_brute_force() -> None:
    grid = StftFrameGrid(64, 16, 1000)
    spans = np.array([[100, 101], [500, 640]])
    starts = grid.frame_start_samples(np.arange(grid.frame_count))
    expected = np.zeros(grid.frame_count, bool)
    for span_start, span_end in spans:
        expected |= (starts < span_end) & (starts + grid.stft_size > span_start)
    np.testing.assert_array_equal(frames_overlapping_sample_spans(grid, spans), expected)


def test_guarded_activity_widens_silent_exclusion() -> None:
    grid = StftFrameGrid(1024, 256, SAMPLE_RATE_HZ * 2)
    trajectory = static_trajectory("s", 0.0, 0.0, 5.0, [(0.5, 1.0)])
    activity = source_activity_frames(
        trajectory, grid, start_time_ns=START_TIME_NS, sample_rate_hz=SAMPLE_RATE_HZ, guard_samples=2400
    )
    assert activity.guarded_active.sum() > activity.active.sum()
    assert not np.any(activity.active & activity.silent_for_covariance)


def test_activity_gate_is_unity_inside_and_fades_outside() -> None:
    gate = activity_gate_for_samples(np.array([[100, 200]]), 0, 300, fade_samples=20)
    np.testing.assert_array_equal(gate[100:200], 1.0)
    assert np.all(gate[:79] == 0.0) and np.all(gate[221:] == 0.0)
    assert np.all(np.diff(gate[79:101]) >= 0.0) and np.all(np.diff(gate[199:222]) <= 0.0)
    # Block-wise evaluation matches whole-signal evaluation.
    np.testing.assert_array_equal(
        np.concatenate([activity_gate_for_samples(np.array([[100, 200]]), start, 50, 20) for start in range(0, 300, 50)]),
        gate,
    )


def test_steering_vector_is_unity_at_reference_and_advances_nearer_capsules() -> None:
    position = source_position(30.0, 10.0, 4.0)
    steering = near_field_steering_vectors(position[None, :], np.array([0.0, 2000.0]), CENTRED_POSITIONS_M, 343.2)[0]
    np.testing.assert_allclose(np.abs(steering[0]), np.linalg.norm(position) / np.linalg.norm(position - CENTRED_POSITIONS_M, axis=1))
    nearest = int(np.argmin(np.linalg.norm(position - CENTRED_POSITIONS_M, axis=1)))
    assert np.angle(steering[1, nearest]) > 0.0  # arrives before the centroid -> phase lead


def test_trajectory_interpolation_holds_ends_and_preserves_distance() -> None:
    trajectory = static_trajectory("s", 0.0, 0.0, 5.0, [(0.0, 1.0)])
    second = SourceDirectionSample(START_TIME_NS + 10**9, 90.0, 0.0, 7.0, 90.0, 0.0, 7.0, True)
    moving = type(trajectory)(
        trajectory.source_id, None, trajectory.node_id, trajectory.origin, trajectory.samples + (second,), trajectory.activity_intervals
    )
    positions = source_positions_at_times(moving, np.array([START_TIME_NS - 1e9, START_TIME_NS + 5e8, START_TIME_NS + 3e9]))
    np.testing.assert_allclose(positions[0], source_position(0.0, 0.0, 5.0), atol=1e-12)
    np.testing.assert_allclose(positions[2], source_position(90.0, 0.0, 7.0), atol=1e-12)
    assert np.linalg.norm(positions[1]) == pytest.approx(6.0)
    assert angular_separation_deg(positions[1], source_position(45.0, 0.0, 1.0))[0] == pytest.approx(0.0, abs=1e-9)
