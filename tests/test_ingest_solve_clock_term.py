"""The shared-clock covariance term on the Python-ingest solves (GCC, SRP/MUSIC/ESPRIT, onset bearing).

``localized_render_localization.py`` always passed it; these paths left it out, so a network on
weak clocks stated the clock part of its error as if every pair's clock were independent.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core import advanced_localization, cartesian_tdoa, onset_cluster_refinement, onset_srp_localization_stage
from minimappr.core.advanced_localization import EspritLocalizer, MusicLocalizer, SRPPhatLocalizer
from minimappr.core.clock_correlation_covariance import SensorClockOffsetUncertainty
from minimappr.core.far_field_model_selection import CompactArrayGuardSettings
from minimappr.core.fusion_stage_carriers import EventCandidate
from minimappr.core.localization import LocalizationEngine
from minimappr.core.onset_srp_types import OnsetClusteringResult
from minimappr.core.pair_timing_uncertainty import NodeClockEvidence
from minimappr.core.tdoa_measurements import PairTdoaMeasurement, solve_reference_tdoas
from minimappr.models import TimeQuality
from tests.pair_weight_scenes import HUMIDITY_FRACTION, SAMPLE_RATE_HZ, TEMPERATURE_C, SceneSpec, draw_scene
from tests.test_onset_srp_unplaced_nodes import _fake_fusion, _registry_with_unplaced_neighbour

LOCALIZERS = {"gcc_phat": LocalizationEngine, "srp_phat": SRPPhatLocalizer, "music": MusicLocalizer, "esprit": EspritLocalizer}
NTP_OFFSET_STD_S = 2.0e-3
SOUND_SPEED_MPS = 343.0
INTERPOLATION_FACTOR = 4
FAR_FIELD_DEFAULT_RANGE_M = 50.0
FAR_FIELD_MAX_RANGE_M = 5_000.0
POINT_NETWORK = {f"n{index}": np.array(position) for index, position in enumerate(
    [[0.0, 0.0, 1.5], [28.0, 3.0, 4.0], [25.0, 27.0, 1.8], [-3.0, 30.0, 6.0], [12.0, 13.0, 3.0]]
)}
TETRA = {f"t:ch{index}": np.array(position) for index, position in enumerate(
    [[0.0, 0.0, 0.0], [0.06, 0.0, 0.0], [0.03, 0.052, 0.0], [0.03, 0.017, 0.049]]
)}


def _localize(name: str, scene, clocks: dict[str, float] | None):
    return LOCALIZERS[name](cross_node_tdoa_enabled=True).localize(
        sensor_positions=scene.sensor_positions, sensor_windows=scene.sensor_windows, sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION,
        sensor_timing_uncertainty_seconds=clocks, sensor_node_ids=scene.sensor_node_ids,
    )


@pytest.mark.parametrize("name", LOCALIZERS)
def test_a_network_on_weak_clocks_states_the_shared_clock_error(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    scene = draw_scene(SceneSpec("tetra x3, 12 m", "near", "strong", 3, "impulse", clock_class="ntp"))
    real_solve, captured = cartesian_tdoa.solve_cartesian_tdoa, []

    def spy(**kwargs):
        captured.append(kwargs)
        return real_solve(**kwargs)

    monkeypatch.setattr(cartesian_tdoa, "solve_cartesian_tdoa", spy)
    monkeypatch.setattr(advanced_localization, "solve_cartesian_tdoa", spy)
    result = _localize(name, scene, scene.sensor_clock_std_s)
    assert captured[0]["clock_offset_uncertainty"] == SensorClockOffsetUncertainty(
        sensor_clock_ids=scene.sensor_node_ids, clock_offset_std_s=dict.fromkeys(set(scene.sensor_node_ids.values()), NTP_OFFSET_STD_S)
    )
    without = real_solve(**{**captured[0], "clock_offset_uncertainty": None})
    # The term is added last: it changes the stated region and nothing else.
    np.testing.assert_array_equal(result.position_m, without.position_m)
    assert (result.confidence, result.range_projection_mode) == (without.confidence, without.range_projection_mode)
    assert np.trace(np.asarray(result.position_covariance_m2)) > np.trace(without.covariance_m2)


@pytest.mark.parametrize("layout", ["tetra", "planar"])
@pytest.mark.parametrize("name", LOCALIZERS)
def test_one_array_solves_bit_for_bit_as_without_a_clock(name: str, layout: str) -> None:
    for seed in range(3):
        scene = draw_scene(SceneSpec(layout, "mid", "strong", seed, "impulse"))
        clocks = dict.fromkeys(scene.sensor_positions, NTP_OFFSET_STD_S)
        assert _localize(name, scene, clocks).model_dump_json() == _localize(name, scene, None).model_dump_json()


def test_only_known_nodes_of_the_solve_state_a_clock() -> None:
    clocks = {"a": 1.0e-3, "b": 2.0e-3, "elsewhere": 5.0e-2}
    nodes = {"a": "node-a", "b": "node-b", "elsewhere": "node-c"}
    stated = SensorClockOffsetUncertainty.for_solve_sensors(["a", "b"], nodes, clocks)
    assert stated == SensorClockOffsetUncertainty({"a": "node-a", "b": "node-b"}, {"node-a": 1.0e-3, "node-b": 2.0e-3})
    assert SensorClockOffsetUncertainty.for_solve_sensors(["a", "b"], {"a": "one", "b": "one"}, clocks) is None
    assert SensorClockOffsetUncertainty.for_solve_sensors(["a", "b"], None, clocks) is None
    assert SensorClockOffsetUncertainty.for_solve_sensors(["a", "b"], nodes, None) is None


# ---- onset-cluster bearings: their vote weights state no clock --------------------------------


def _votes(positions: dict[str, np.ndarray], source_m: np.ndarray, offsets_s: dict[str, float]) -> list[PairTdoaMeasurement]:
    arrival_s = {
        sensor_id: float(np.linalg.norm(source_m - position)) / SOUND_SPEED_MPS + offsets_s[sensor_id]
        for sensor_id, position in positions.items()
    }
    return [
        PairTdoaMeasurement(sensor_a=a, sensor_b=b, tdoa_seconds=arrival_s[a] - arrival_s[b], correlation_peak=0.8, weight=0.8)
        for a, b in itertools.combinations(sorted(positions), 2)
    ]


def _onset_bearing(positions: dict[str, np.ndarray], votes: list[PairTdoaMeasurement], node_ids: dict[str, str], clocks: dict[str, float] | None):
    sensor_ids = sorted(positions)
    return onset_cluster_refinement._refine_bearing_with_cartesian_solver(
        measurements=votes, involved=sensor_ids, sensor_positions=positions,
        centroid_m=np.mean(list(positions.values()), axis=0), reference_sensor=sensor_ids[0],
        reference_tdoa_s=solve_reference_tdoas(measurements=votes, sensor_ids=sensor_ids, reference_sensor=sensor_ids[0]),
        sound_speed_mps=SOUND_SPEED_MPS, sample_rate_hz=SAMPLE_RATE_HZ, interpolation_factor=INTERPOLATION_FACTOR,
        far_field_default_range_m=FAR_FIELD_DEFAULT_RANGE_M, compact_array_guard=CompactArrayGuardSettings(),
        sensor_node_ids=node_ids, sensor_timing_uncertainty_seconds=clocks,
        far_field_max_range_m=FAR_FIELD_MAX_RANGE_M,
    )


def test_an_onset_bearing_counts_each_clock_once() -> None:
    """RMS of the horizontal direction error over its stated std, 1 = exact. With no clock stated it is 7.9
    here. The term on votes whose weights omit the clock gives 0.03: the misfit counts the clocks again."""
    rng = np.random.default_rng(20261229)
    centroid_m = np.mean(list(POINT_NETWORK.values()), axis=0)
    clocks, node_ids = dict.fromkeys(POINT_NETWORK, NTP_OFFSET_STD_S), {sensor_id: sensor_id for sensor_id in POINT_NETWORK}
    normalized_errors = []
    for _ in range(150):
        azimuth = rng.uniform(0.0, 2.0 * math.pi)
        source_m = centroid_m + 2_000.0 * np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
        votes = _votes(POINT_NETWORK, source_m, {sensor_id: rng.normal(0.0, NTP_OFFSET_STD_S) for sensor_id in POINT_NETWORK})
        refined = _onset_bearing(POINT_NETWORK, votes, node_ids, clocks)
        if refined is None:
            continue
        offset_m = refined.position_m - centroid_m
        across = np.array([-math.sin(azimuth), math.cos(azimuth), 0.0])
        normalized_errors.append(float(offset_m @ across) / math.sqrt(across @ np.asarray(refined.covariance_m2) @ across))
    assert len(normalized_errors) >= 50
    assert 0.2 <= float(np.sqrt(np.mean(np.square(normalized_errors)))) <= 1.3


def test_an_onset_bearing_on_weak_clocks_never_states_an_unmeasured_direction() -> None:
    """An unbounded range search ends near 1e9 m, where the small clock weights read as no measurement."""
    rng = np.random.default_rng(20261229)
    centroid_m = np.mean(list(POINT_NETWORK.values()), axis=0)
    clocks, node_ids = dict.fromkeys(POINT_NETWORK, NTP_OFFSET_STD_S), {sensor_id: sensor_id for sensor_id in POINT_NETWORK}
    direction_std_rad = []
    for _ in range(40):
        azimuth = rng.uniform(0.0, 2.0 * math.pi)
        source_m = centroid_m + 2_000.0 * np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
        votes = _votes(POINT_NETWORK, source_m, {sensor_id: rng.normal(0.0, NTP_OFFSET_STD_S) for sensor_id in POINT_NETWORK})
        refined = _onset_bearing(POINT_NETWORK, votes, node_ids, clocks)
        if refined is None:
            continue
        offset_m = refined.position_m - centroid_m
        range_m = float(np.hypot(offset_m[0], offset_m[1]))
        across = np.array([-offset_m[1], offset_m[0], 0.0]) / range_m
        direction_std_rad.append(math.sqrt(across @ np.asarray(refined.covariance_m2) @ across) / range_m)
    assert len(direction_std_rad) >= 20
    assert max(direction_std_rad) < 1.0


def test_an_onset_bearing_of_one_array_is_bit_for_bit_unchanged() -> None:
    votes = _votes(TETRA, np.array([30.0, 40.0, 10.0]), dict.fromkeys(TETRA, 0.0))
    node_ids = dict.fromkeys(TETRA, "t")
    stated, unstated = (_onset_bearing(TETRA, votes, node_ids, clocks) for clocks in (dict.fromkeys(TETRA, NTP_OFFSET_STD_S), None))
    np.testing.assert_array_equal(stated.position_m, unstated.position_m)
    assert (stated.covariance_m2, stated.confidence, stated.residual_rms_seconds) == (
        unstated.covariance_m2, unstated.confidence, unstated.residual_rms_seconds
    )


async def test_the_onset_stage_states_each_sensors_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """The live path: a node that reported no clock is an unknown one, not a perfect one."""
    registry = await _registry_with_unplaced_neighbour()
    await registry.set_node_unplaced("lost", False)
    await registry.record_node_clock_evidence("placed", NodeClockEvidence(time_quality="ntp_disciplined"))
    settings, received = Settings(), {}

    def record_solve(**kwargs):
        received.update(kwargs)
        return OnsetClusteringResult((), 0, 0, {})

    monkeypatch.setattr(onset_srp_localization_stage, "localize_onset_clusters", record_solve)
    stage = onset_srp_localization_stage.OnsetSrpLocalizationStage(settings.onset_srp_clustering_config(), None, None)

    async def all_covered(_fusion, sensor_ids, _start_ns, _end_ns):
        return list(sensor_ids)

    stage._await_span = all_covered
    await stage.localize_candidate(_fake_fusion(registry), EventCandidate(
        id="cand", source_node_id="placed", event_time_ns=1_000_000_000_000, sample_rate_hz=16_000, source_type="audio",
        time_quality=TimeQuality.NTP_DISCIPLINED, source_observation_ids=[],
    ))
    unknown_s = settings.localization_clock_unknown_uncertainty_seconds
    assert received["sensor_timing_uncertainty_seconds"] == {
        "placed:ch0": NTP_OFFSET_STD_S, "placed:ch1": NTP_OFFSET_STD_S, "lost:ch0": unknown_s, "lost:ch1": unknown_s,
    }
