"""Lost-packet coverage on the onset-cluster SRP path (core/onset_frame_coverage.py)."""

from __future__ import annotations

import pickle

import numpy as np

from minimappr.config import Settings
from minimappr.core.onset_frame_coverage import OnsetWindowCoverage
from minimappr.core.onset_srp_clustering import localize_onset_clusters
from minimappr.sim.synthetic_entity_scenarios import (
    SYNTHETIC_ENTITY_SCENARIOS,
    _sensor_positions,
    render_node_audio,
)

SAMPLE_RATE_HZ = 16_000
SOUND_SPEED_MPS = 343.2
SPAN_S = (0.7, 2.2)


def _inputs():
    scenario = next(s for s in SYNTHETIC_ENTITY_SCENARIOS if s.name == "one_bird_two_bouts")
    audio = render_node_audio(scenario, SAMPLE_RATE_HZ, 0)
    positions = _sensor_positions(scenario)
    start, stop = (int(t * SAMPLE_RATE_HZ) for t in SPAN_S)
    signals, sensor_positions, node_ids = {}, {}, {}
    for node, channels in audio.items():
        for index in range(channels.shape[0]):
            sensor = f"{node}:ch{index}"
            signals[sensor] = np.asarray(channels[index, start:stop], dtype=np.float64)
            sensor_positions[sensor] = positions[node][index]
            node_ids[sensor] = node
    return signals, sensor_positions, node_ids


def _localize(signals, sensor_positions, node_ids, coverage_masks=None):
    return localize_onset_clusters(
        sensor_signals=signals,
        sensor_positions=sensor_positions,
        sensor_node_ids=node_ids,
        sample_rate_hz=SAMPLE_RATE_HZ,
        sound_speed_mps=SOUND_SPEED_MPS,
        config=Settings().onset_srp_clustering_config(),
        interpolation_factor=4,
        far_field_default_range_m=50.0,
        sensor_coverage_masks=coverage_masks,
        pair_coverage_config=Settings().localization_config(),
    )


def test_fully_covered_masks_give_byte_identical_results() -> None:
    signals, positions, node_ids = _inputs()
    without_masks = _localize(signals, positions, node_ids)
    full_masks = {sid: np.ones(signal.size, dtype=bool) for sid, signal in signals.items()}
    with_masks = _localize(signals, positions, node_ids, full_masks)
    assert without_masks.clusters, "scenario must localize something for the comparison to mean anything"
    assert pickle.dumps(with_masks.clusters) == pickle.dumps(without_masks.clusters)
    assert with_masks.frame_count == without_masks.frame_count
    assert with_masks.coverage_counts.pairs_coverage_excluded == 0
    assert with_masks.coverage_counts.pairs_coverage_downweighted == 0


def test_a_mostly_lost_channel_leaves_every_frame_it_would_have_joined() -> None:
    signals, positions, node_ids = _inputs()
    lost_sensor = sorted(signals)[1]
    masks = {sid: np.ones(signal.size, dtype=bool) for sid, signal in signals.items()}
    # Every other 10 ms packet lost: half of any frame's span is zero fill.
    packet = SAMPLE_RATE_HZ // 100
    gapped_signals = dict(signals)
    gapped = signals[lost_sensor].copy()
    for packet_start in range(0, gapped.size, 2 * packet):
        masks[lost_sensor][packet_start : packet_start + packet] = False
        gapped[packet_start : packet_start + packet] = 0.0
    gapped_signals[lost_sensor] = gapped

    result = _localize(gapped_signals, positions, node_ids, masks)
    assert result.coverage_counts.pairs_coverage_excluded > 0
    assert result.frame_count > 0
    # The lost channel neither leads a frame nor joins one as a partner.
    for cluster in result.clusters:
        assert cluster.reference_sensor != lost_sensor


def test_a_short_gap_down_weights_the_pairs_it_touches() -> None:
    signals, positions, node_ids = _inputs()
    masks = {sid: np.ones(signal.size, dtype=bool) for sid, signal in signals.items()}
    gapped_signals = dict(signals)
    # 2 ms holes every 50 ms on one channel: every frame keeps > 85 % joint coverage.
    sensor = sorted(signals)[0]
    gapped = signals[sensor].copy()
    hole = int(0.002 * SAMPLE_RATE_HZ)
    for hole_start in range(0, gapped.size, int(0.05 * SAMPLE_RATE_HZ)):
        masks[sensor][hole_start : hole_start + hole] = False
        gapped[hole_start : hole_start + hole] = 0.0
    gapped_signals[sensor] = gapped
    result = _localize(gapped_signals, positions, node_ids, masks)
    assert result.coverage_counts.pairs_coverage_downweighted > 0
    assert result.coverage_counts.pairs_coverage_excluded == 0


def test_a_sensor_with_less_than_a_frame_of_audio_is_dropped_up_front() -> None:
    signals, positions, node_ids = _inputs()
    masks = {sid: np.ones(signal.size, dtype=bool) for sid, signal in signals.items()}
    dead_sensor = sorted(signals)[2]
    masks[dead_sensor][:] = False
    gapped_signals = dict(signals)
    gapped_signals[dead_sensor] = np.zeros_like(signals[dead_sensor])
    result = _localize(gapped_signals, positions, node_ids, masks)
    assert result.coverage_counts.sensors_coverage_excluded == 1


def test_window_coverage_is_none_without_a_gap() -> None:
    masks = {"a": np.ones(10, dtype=bool), "b": np.ones(10, dtype=bool)}
    assert OnsetWindowCoverage.for_window(masks, None, SAMPLE_RATE_HZ, ["a", "b"]) is None
    assert OnsetWindowCoverage.for_window(None, None, SAMPLE_RATE_HZ, ["a"]) is None


def test_pair_coverage_reads_the_template_span_on_the_reference_and_the_search_span_on_the_partner() -> None:
    reference = np.ones(100, dtype=bool)
    partner = np.ones(100, dtype=bool)
    reference[0:20] = False  # outside the template: irrelevant
    partner[25:30] = False  # inside the partner's search span
    coverage = OnsetWindowCoverage.for_window({"ref": reference, "par": partner}, None, SAMPLE_RATE_HZ, ["ref", "par"])
    pair = coverage.pair_coverage("ref", "par", start=40, frame_samples=20, max_lag_samples=15)
    # Search span [25, 75): 5 of 50 partner samples lost; the reference template [40, 60) is whole.
    assert pair.pair_covered_fraction("ref", "par") == 0.9


async def test_stage_reads_coverage_with_the_window_and_counts_what_it_removed(monkeypatch) -> None:
    from types import SimpleNamespace

    import minimappr.core.onset_srp_localization_stage as stage_module
    from minimappr.core.fusion_stage_carriers import EventCandidate
    from minimappr.core.onset_frame_coverage import OnsetCoverageCounts
    from minimappr.core.onset_srp_types import OnsetClusteringResult
    from minimappr.models import TimeQuality
    from tests.onset_stage_fake_fusion_support import make_onset_stage_fake_fusion
    from tests.test_onset_srp_unplaced_nodes import _registry_with_unplaced_neighbour

    gap_mask_by_sensor: dict[str, np.ndarray] = {}

    async def gapped_window(*, sensor_ids, center_time_ns, window_seconds, sample_rate_hz):
        size = int(window_seconds * sample_rate_hz)
        masks = {sid: np.ones(size, dtype=bool) for sid in sensor_ids}
        masks[sensor_ids[0]][10:50] = False
        gap_mask_by_sensor.update(masks)
        return {sid: np.zeros(size) for sid in sensor_ids}, masks

    registry = await _registry_with_unplaced_neighbour()
    fusion = make_onset_stage_fake_fusion(
        settings=Settings(), registry=registry,
        buffer=SimpleNamespace(get_synchronized_window_with_coverage=gapped_window),
    )
    received: dict = {}

    def record_solve(**kwargs):
        received.update(kwargs)
        counts = OnsetCoverageCounts(
            pairs_coverage_excluded=3, sensors_coverage_excluded=1, frames_coverage_excluded=2,
            pairs_coverage_downweighted=4,
        )
        return OnsetClusteringResult((), 0, 0, {}, 0, counts)

    monkeypatch.setattr(stage_module, "localize_onset_clusters", record_solve)
    stage = stage_module.OnsetSrpLocalizationStage(Settings().onset_srp_clustering_config(), None, None)

    async def all_covered(_fusion, sensor_ids, _start_ns, _end_ns):
        return list(sensor_ids)

    stage._await_span = all_covered
    candidate = EventCandidate(
        id="cand", source_node_id="placed", event_time_ns=1_000 * 1_000_000_000, sample_rate_hz=SAMPLE_RATE_HZ,
        source_type="audio", time_quality=TimeQuality.GPS_LOCKED, source_observation_ids=[],
    )
    await stage.localize_candidate(fusion, candidate)

    masks = received["sensor_coverage_masks"]
    assert set(masks) == set(received["sensor_signals"])
    for sensor_id, mask in masks.items():
        np.testing.assert_array_equal(mask, gap_mask_by_sensor[sensor_id][: mask.size])
    assert received["pair_coverage_config"] is fusion.localization_config
    assert fusion._metrics.localization_pairs_coverage_excluded_count == 3
    assert fusion._metrics.localization_sensors_coverage_excluded_count == 1
    assert fusion._metrics.onset_clustering_frames_coverage_excluded_count == 2
    assert fusion._metrics.onset_clustering_pairs_coverage_downweighted_count == 4
