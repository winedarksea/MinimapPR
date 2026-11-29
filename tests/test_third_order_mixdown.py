"""Third-order mixdown: bed in ACN 0-3, objects encoded at order 3, blockwise == one-shot."""

from __future__ import annotations

import numpy as np
import pytest

from minimappr.export.third_order_mixdown import (
    ArrayFirstOrderBedSource,
    ThirdOrderMixdown,
    ThirdOrderMixdownRenderConfig,
    ThirdOrderMixdownTimeline,
)
from minimappr.sim.separation.spatial_direction_metrics import (
    compute_signed_direction_error,
    estimate_direction_signed_steered_response,
)
from minimappr.spatial_audio.higher_order_object_encoding import (
    ObjectEncodingConfig,
    encode_mono_stem_along_trajectory,
)
from tests.third_order_mixdown_test_support import (
    SAMPLE_RATE_HZ,
    TIMELINE_START_NS,
    band_limited_noise,
    object_stem_along_directions,
    segment_start_ns,
    sequential_static_objects_mixdown,
)


def _full_mix(mixdown: ThirdOrderMixdown) -> np.ndarray:
    return np.concatenate(list(mixdown.blocks()), axis=1)


def test_bed_occupies_acn_0_to_3_unscaled_and_higher_orders_stay_silent_without_objects() -> None:
    bed = np.random.default_rng(3).standard_normal((4, 50_000)).astype(np.float32) * 0.1
    mixdown = ThirdOrderMixdown(
        ArrayFirstOrderBedSource(bed), [], ThirdOrderMixdownTimeline(TIMELINE_START_NS, SAMPLE_RATE_HZ),
        ThirdOrderMixdownRenderConfig(processing_block_samples=4096),
    )
    mix = _full_mix(mixdown)
    assert mix.shape == (16, 50_000)
    np.testing.assert_array_equal(mix[:4], bed)
    assert not np.any(mix[4:])


@pytest.mark.parametrize("processing_block_samples", [1024, 8192, 131072])
def test_blockwise_moving_object_matches_one_shot_encode(processing_block_samples: int) -> None:
    samples = band_limited_noise(40_000, seed=7)
    stem = object_stem_along_directions(
        "moving", samples, TIMELINE_START_NS, [(-60.0, 10.0), (0.0, 30.0), (90.0, -20.0)]
    )
    mixdown = ThirdOrderMixdown(
        ArrayFirstOrderBedSource(np.zeros((4, 40_000), dtype=np.float32)),
        [stem],
        ThirdOrderMixdownTimeline(TIMELINE_START_NS, SAMPLE_RATE_HZ),
        ThirdOrderMixdownRenderConfig(processing_block_samples=processing_block_samples),
    )
    sample_index = mixdown.timeline.sample_index_for_time_ns(stem.trajectory.block_times_ns)
    reference = encode_mono_stem_along_trajectory(
        samples,
        [(int(index), tuple(direction)) for index, direction in zip(sample_index, stem.trajectory.listener_unit_direction)],
        config=ObjectEncodingConfig(ambisonic_order=3),
    )
    np.testing.assert_allclose(_full_mix(mixdown), reference, atol=1e-6)


def test_objects_are_placed_on_the_timeline_by_their_start_time_and_clipped_at_the_end() -> None:
    segment = 12_000
    late_start_ns = segment_start_ns(3, segment)
    stem = object_stem_along_directions("late", band_limited_noise(2 * segment, seed=2), late_start_ns, [(45.0, 0.0)] * 2)
    mixdown = ThirdOrderMixdown(
        ArrayFirstOrderBedSource(np.zeros((4, 4 * segment), dtype=np.float32)),
        [stem],
        ThirdOrderMixdownTimeline(TIMELINE_START_NS, SAMPLE_RATE_HZ),
        ThirdOrderMixdownRenderConfig(processing_block_samples=4096),
    )
    mix = _full_mix(mixdown)
    assert not np.any(mix[:, : 3 * segment])
    assert np.any(mix[0, 3 * segment :])
    (report,) = mixdown.object_placement_reports()
    assert report.timeline_start_sample == 3 * segment
    assert report.rendered_sample_count == segment
    assert report.samples_outside_timeline == segment


@pytest.mark.parametrize("direction_deg", [(30.0, 0.0), (-135.0, 20.0), (100.0, -45.0), (-15.0, -70.0)])
def test_encoded_object_direction_reads_back_at_order_three(direction_deg: tuple[float, float]) -> None:
    mix = _full_mix(sequential_static_objects_mixdown([direction_deg], segment_samples=24_000))
    estimate = estimate_direction_signed_steered_response(mix, SAMPLE_RATE_HZ)
    error = compute_signed_direction_error(estimate.azimuth_deg, estimate.elevation_deg, *direction_deg)
    assert estimate.ambisonic_order_used == 3
    assert error.great_circle_error_deg < 0.5


def test_trajectory_activity_gain_is_applied_only_when_configured() -> None:
    samples = np.ones(24_000, dtype=np.float32) * 0.1
    stem = object_stem_along_directions("gated", samples, TIMELINE_START_NS, [(0.0, 0.0)] * 2)
    timeline = ThirdOrderMixdownTimeline(TIMELINE_START_NS, SAMPLE_RATE_HZ)
    bed = ArrayFirstOrderBedSource(np.zeros((4, 24_000), dtype=np.float32))
    ungated = _full_mix(ThirdOrderMixdown(bed, [stem], timeline))
    gated = _full_mix(
        ThirdOrderMixdown(bed, [stem], timeline, ThirdOrderMixdownRenderConfig(apply_trajectory_activity_gain=True))
    )
    np.testing.assert_allclose(ungated[0], 0.1, atol=1e-7)
    assert gated[0, 0] == pytest.approx(0.0, abs=1e-6)  # raised-cosine fade-in at the interval start
    assert gated[0, 12_000] == pytest.approx(0.1, abs=1e-6)


def test_duplicate_source_ids_and_wrong_order_are_rejected() -> None:
    stem = object_stem_along_directions("dup", band_limited_noise(4800, seed=1), TIMELINE_START_NS, [(0.0, 0.0)] * 2)
    bed = ArrayFirstOrderBedSource(np.zeros((4, 4800), dtype=np.float32))
    timeline = ThirdOrderMixdownTimeline(TIMELINE_START_NS, SAMPLE_RATE_HZ)
    with pytest.raises(ValueError, match="duplicate"):
        ThirdOrderMixdown(bed, [stem, stem], timeline)
    with pytest.raises(ValueError, match="order"):
        ThirdOrderMixdownRenderConfig(object_encoding=ObjectEncodingConfig(ambisonic_order=1))
    with pytest.raises(ValueError, match="multiple"):
        ThirdOrderMixdownRenderConfig(processing_block_samples=1000)
    with pytest.raises(ValueError, match="shape"):
        ArrayFirstOrderBedSource(np.zeros((16, 10), dtype=np.float32))
