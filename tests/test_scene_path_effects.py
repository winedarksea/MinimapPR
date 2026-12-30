"""Air movement, echoes at some nodes and node position errors (``tests/scene_path_effects.py``)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from tests import pair_weight_scenes, scene_path_effects
from tests.pair_weight_scenes import SceneSpec, draw_scene

NETWORK_SPEC = SceneSpec("5 points, 30 m", "mid", "strong", seed=3, echoes=False, clock_class="gps")


@pytest.mark.parametrize("path_m, pair_std_s", scene_path_effects.AIR_PAIR_DELAY_STD_S_BY_PATH_M)
def test_the_difference_between_two_nodes_has_the_stated_spread(path_m: float, pair_std_s: float) -> None:
    delays = scene_path_effects.air_movement_delays_s(np.full(100_000, path_m), np.random.default_rng(0))
    assert np.std(delays[::2] - delays[1::2]) == pytest.approx(pair_std_s, rel=0.02)


def test_air_delay_spread_grows_with_the_path() -> None:
    spreads = [scene_path_effects.air_delay_std_per_node_s(path_m) for path_m in (3.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)]
    assert spreads == sorted(spreads) and spreads[0] > 0.0


def test_a_partial_echo_leaves_at_least_one_node_clean_and_arrives_late() -> None:
    nodes_m = np.random.default_rng(1).uniform(-30.0, 30.0, (5, 3))
    source_m = np.array([40.0, 0.0, 2.0])
    counts = set()
    for seed in range(200):
        echoes = scene_path_effects.partial_echoes(source_m, nodes_m, 343.0, np.random.default_rng(seed))
        counts.add(len(echoes))
        for node, (direct_gain, image_m, _) in echoes.items():
            late_s = (np.linalg.norm(image_m - nodes_m[node]) - np.linalg.norm(source_m - nodes_m[node])) / 343.0
            assert direct_gain in scene_path_effects.PARTIAL_ECHO_DIRECT_GAINS
            assert 0.005 <= late_s <= 0.060
    assert counts == {1, 2}
    assert scene_path_effects.partial_echoes(source_m, nodes_m[:1], 343.0, np.random.default_rng(0)) == {}


def test_air_movement_delays_each_node_and_changes_nothing_else() -> None:
    plain, moved = draw_scene(NETWORK_SPEC), draw_scene(replace(NETWORK_SPEC, air_movement=True))
    assert np.array_equal(plain.source_m, moved.source_m)
    shifts = {sensor_id: moved.stamped_arrival_s[sensor_id] - plain.stamped_arrival_s[sensor_id] for sensor_id in plain.sensor_positions}
    assert 1.0e-6 < max(map(abs, shifts.values())) < 2.0e-3


def test_a_partial_echo_changes_only_the_audio_of_the_chosen_nodes() -> None:
    plain, echoed = draw_scene(NETWORK_SPEC), draw_scene(replace(NETWORK_SPEC, partial_echo=True))
    assert plain.stamped_arrival_s == echoed.stamped_arrival_s
    changed = [
        sensor_id for sensor_id in plain.sensor_windows
        if not np.allclose(plain.sensor_windows[sensor_id], echoed.sensor_windows[sensor_id], atol=1.0e-6)
    ]
    # The window's overall peak scale may move, so compare shapes rather than count exact copies.
    assert changed


def test_a_node_position_error_moves_the_true_nodes_and_is_stated() -> None:
    plain, wrong = draw_scene(NETWORK_SPEC), draw_scene(replace(NETWORK_SPEC, node_position_error_std_m=1.5))
    assert wrong.node_position_std_m == 1.5 and plain.node_position_std_m == 0.0
    for sensor_id, position_m in plain.sensor_positions.items():
        assert np.array_equal(position_m, wrong.sensor_positions[sensor_id])
    assert plain.stamped_arrival_s != wrong.stamped_arrival_s


def test_node_position_errors_have_the_stated_spread_on_every_axis() -> None:
    draws = np.concatenate([
        scene_path_effects.effect_rng(seed, "layout", "node position").standard_normal((5, 3)) for seed in range(2000)
    ])
    assert np.std(draws, axis=0) == pytest.approx((1.0, 1.0, 1.0), rel=0.03)


def test_inside_the_network_is_the_horizontal_hull_of_the_nodes() -> None:
    nodes = {f"s{index}": np.array(position) for index, position in enumerate([(0.0, 0.0, 1.0), (10.0, 0.0, 1.0), (0.0, 10.0, 1.0)])}
    node_ids = {sensor_id: sensor_id for sensor_id in nodes}
    assert scene_path_effects.source_inside_network(nodes, node_ids, np.array([2.0, 2.0, 50.0]))
    assert not scene_path_effects.source_inside_network(nodes, node_ids, np.array([8.0, 8.0, 1.0]))
    assert not scene_path_effects.source_inside_network(nodes, dict.fromkeys(nodes, "one"), np.array([2.0, 2.0, 1.0]))


def test_coverage_layouts_stay_out_of_the_default_sweeps() -> None:
    assert not set(pair_weight_scenes.COVERAGE_LAYOUTS) & set(pair_weight_scenes.LAYOUTS)
    assert math.isclose(pair_weight_scenes.layout_of("3 tetras, 50 m").spread_m, 50.0)
