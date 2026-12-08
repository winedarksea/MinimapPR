"""FusionNode threads each localization window's coverage into the solve.

A point network with a lost-packet gap on one node's buffer: a heavy gap
takes that sensor out of the solve (it still renders and classifies), a light
one reaches the localizer as ``sensor_pair_coverage``, and a fully covered
solve passes nothing new. Fusion status counts localization-window damage
separately from the classification-window ``frames_zero_padded_degraded``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from minimappr.core.fusion_node import FusionNode
from tests.point_network_fusion_harness import (
    TruthLocalizer,
    python_ingest_candidate,
    register_point_nodes,
    started_point_network_fusion,
)
from tests.point_network_scene import (
    CAPTURE_START_NS,
    NANOSECONDS_PER_SECOND,
    SAMPLE_RATE_HZ,
    Caller,
    append_captures,
    point_sensor_id,
    render_point_node_captures,
)

LOCALIZATION_WINDOW_SECONDS = 0.4
CALLER = Caller(position_m=(8.0, 6.0, 3.0), emission_offset_seconds=0.5, seed=11)
GAPPED_SENSOR = point_sensor_id("pt-b")
EVENT_TIME_NS = CALLER.arrival_time_ns("pt-a") + int(0.05 * NANOSECONDS_PER_SECOND)


class CoverageRecordingLocalizer(TruthLocalizer):
    def __init__(self, position_m) -> None:
        super().__init__(position_m)
        self.calls: list[dict] = []

    def localize(
        self, sensor_positions, sensor_windows, sample_rate_hz, temperature_c, humidity_fraction,
        sensor_pair_coverage=None, **kwargs,
    ):
        self.calls.append({"windows": dict(sensor_windows), "sensor_pair_coverage": sensor_pair_coverage})
        return super().localize(sensor_positions, sensor_windows, sample_rate_hz, temperature_c, humidity_fraction)


async def _localized_product(tmp_path: Path, gap_seconds: float):
    localizer = CoverageRecordingLocalizer(CALLER.position_m)
    fusion, storage, _ = await started_point_network_fusion(
        tmp_path,
        localizer=localizer,
        localization_window_seconds=LOCALIZATION_WINDOW_SECONDS,
        classification_window_seconds=LOCALIZATION_WINDOW_SECONDS,
        min_sensors_for_3d=3,
        min_sensors_for_2d=3,
        trigger_rms=1e-6,
    )
    await register_point_nodes(fusion, storage)
    captures = render_point_node_captures([CALLER])
    gapped_capture = captures.pop(GAPPED_SENSOR)
    await append_captures(fusion.buffer, captures)
    # The lost packets sit at the window centre; the buffer zero-fills them.
    gap_start = int(round((EVENT_TIME_NS - CAPTURE_START_NS) / NANOSECONDS_PER_SECOND * SAMPLE_RATE_HZ))
    gap_end = gap_start + int(round(gap_seconds * SAMPLE_RATE_HZ))
    pieces = ((0, gapped_capture.size),) if gap_seconds == 0.0 else ((0, gap_start), (gap_end, gapped_capture.size))
    for piece_start, piece_end in pieces:
        await fusion.buffer.append(
            sensor_id=GAPPED_SENSOR,
            sample_rate_hz=SAMPLE_RATE_HZ,
            start_time_ns=CAPTURE_START_NS + piece_start * NANOSECONDS_PER_SECOND // SAMPLE_RATE_HZ,
            samples=gapped_capture[piece_start:piece_end],
            # Explicit sample indices: a timestamp-only frame within half its own
            # length of the buffer end is snapped contiguous (jitter), not gapped.
            start_sample_index=piece_start,
        )
    candidate = python_ingest_candidate(
        candidate_id="evt-gap", triggering_node_id="pt-a", event_time_ns=EVENT_TIME_NS, sample_rate_hz=SAMPLE_RATE_HZ
    )
    product = await fusion._localize_candidate(candidate)
    metrics = (await fusion.status())["metrics"]
    # The cross-node solve window follows the network's baselines, not the setting.
    solve_window_samples = product.localization_audio_quality[GAPPED_SENSOR].sample_count
    plain_windows = await fusion.buffer.get_synchronized_window(
        sensor_ids=product.selected_sensor_ids,
        center_time_ns=EVENT_TIME_NS,
        window_seconds=solve_window_samples / SAMPLE_RATE_HZ,
        sample_rate_hz=SAMPLE_RATE_HZ,
    )
    await fusion.stop()
    await storage.close()
    return product, localizer, metrics, plain_windows


async def test_heavy_gap_leaves_the_solve_but_still_renders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    branch_centroids = []
    build_branch = FusionNode._build_localization_branch

    def recording_build_branch(self, **kwargs):
        branch_centroids.append(kwargs["contributing_centroid_m"])
        return build_branch(self, **kwargs)

    monkeypatch.setattr(FusionNode, "_build_localization_branch", recording_build_branch)
    product, localizer, metrics, plain_windows = await _localized_product(tmp_path, gap_seconds=0.1)

    assert product is not None and product.localization_branch is not None
    [call] = localizer.calls
    assert GAPPED_SENSOR not in call["windows"] and len(call["windows"]) == 3
    # The other sensors are fully covered, so no pair is weighted.
    assert call["sensor_pair_coverage"] is None
    # Rendering / classification still read the zero-filled window, unchanged.
    assert GAPPED_SENSOR in product.selected_sensor_ids
    for sensor_id, window in plain_windows.items():
        np.testing.assert_array_equal(product.selected_windows[sensor_id], window)
    quality = product.localization_audio_quality[GAPPED_SENSOR]
    assert quality.missing_samples == 1600 and quality.coverage_ratio < 0.85
    assert metrics["localization_sensors_coverage_excluded_count"] == 1
    assert metrics["localization_frames_zero_padded_degraded"] == 1
    # Range / covariance are measured from the sensors that solved, not the excluded one.
    solve_ids = sorted(call["windows"])
    [centroid] = branch_centroids
    np.testing.assert_allclose(centroid, np.mean([product.selected_positions[sid] for sid in solve_ids], axis=0))


async def test_light_gap_reaches_the_localizer_as_pair_coverage(tmp_path: Path) -> None:
    product, localizer, metrics, _ = await _localized_product(tmp_path, gap_seconds=0.02)

    [call] = localizer.calls
    assert GAPPED_SENSOR in call["windows"] and len(call["windows"]) == 4
    coverage = call["sensor_pair_coverage"]
    assert coverage is not None
    quality = product.localization_audio_quality[GAPPED_SENSOR]
    assert quality.missing_samples == 320
    assert coverage.pair_covered_fraction(GAPPED_SENSOR, point_sensor_id("pt-a")) == quality.coverage_ratio
    assert coverage.pair_covered_fraction(point_sensor_id("pt-a"), point_sensor_id("pt-c")) == 1.0
    assert metrics["localization_sensors_coverage_excluded_count"] == 0
    # Under 5 % missing is not "degraded", so the window counter stays put.
    assert metrics["localization_frames_zero_padded_degraded"] == 0


async def test_full_coverage_passes_the_solve_through_unchanged(tmp_path: Path) -> None:
    product, localizer, metrics, plain_windows = await _localized_product(tmp_path, gap_seconds=0.0)

    [call] = localizer.calls
    assert call["sensor_pair_coverage"] is None
    assert set(call["windows"]) == set(product.selected_sensor_ids)
    for sensor_id, window in plain_windows.items():
        np.testing.assert_array_equal(product.selected_windows[sensor_id], window)
    assert metrics["localization_sensors_coverage_excluded_count"] == 0
    assert metrics["localization_frames_zero_padded_degraded"] == 0
    assert metrics["localization_pairs_coverage_excluded_count"] == 0
