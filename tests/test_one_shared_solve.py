"""Every registered 3D solver runs the one solve of ``core/cartesian_localization.py``.

The solvers are called directly: through the dispatcher a broken one would be
hidden by its ``gcc_phat`` fallback. Where the dispatcher itself is tested, the
tests check that no fallback happened, or that exactly one did.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from minimappr.config import Settings
from minimappr.core import cartesian_tdoa
from minimappr.core.localization import LocalizationEngine, LocalizationError
from minimappr.core.localization_dispatch import LocalizationDispatcher, build_localizer_from_settings
from minimappr.models import LocalizationResult, NodeOrientation
from tests.helpers import StubLocalizer
from tests.pair_weight_scenes import HUMIDITY_FRACTION, SAMPLE_RATE_HZ, TEMPERATURE_C, SceneSpec, draw_scene
from tests.planar_mount_scene import planar_channels, planar_sensor_positions_m
from tests.test_fusion_node import _bearing_fusion_node

SOLVERS = tuple(build_localizer_from_settings(Settings()).algorithms)
POSITION_STD_M = 3.0
CONDITIONS = {"sample_rate_hz": SAMPLE_RATE_HZ, "temperature_c": TEMPERATURE_C, "humidity_fraction": HUMIDITY_FRACTION}


def _scene_inputs(layout: str, range_band: str, seed: int, source_kind: str = "impulse") -> dict:
    scene = draw_scene(SceneSpec(layout, range_band, "strong", seed, source_kind, clock_class="gps"))
    return {
        **CONDITIONS,
        "sensor_positions": scene.sensor_positions,
        "sensor_windows": scene.sensor_windows,
        "sensor_node_ids": scene.sensor_node_ids,
        "sensor_timing_uncertainty_seconds": scene.sensor_clock_std_s,
    }


def _tilted_planar_inputs(half_space: str) -> dict:
    origin_m = np.array([12.0, -7.0, 3.0])
    positions = planar_sensor_positions_m(NodeOrientation(yaw_deg=20.0, pitch_deg=30.0, roll_deg=0.0), origin_m=origin_m)
    channels = planar_channels(positions, source_position_m=origin_m + np.array([15.0, 10.0, 12.0]))
    sensor_ids = [f"n:ch{index}" for index in range(len(positions))]
    return {
        **CONDITIONS,
        "sensor_positions": dict(zip(sensor_ids, positions)),
        "sensor_windows": dict(zip(sensor_ids, channels)),
        "sensor_node_ids": dict.fromkeys(sensor_ids, "n"),
        "half_space": half_space,
    }


def _low_passed(inputs: dict, corner_hz: float = 1_000.0) -> dict:
    """The same sounds without anything high enough for a 5 cm array to resolve well."""
    windows = {}
    for sensor_id, window in inputs["sensor_windows"].items():
        spectrum = np.fft.rfft(window)
        spectrum[np.fft.rfftfreq(window.size, 1.0 / SAMPLE_RATE_HZ) > corner_hz] = 0.0
        windows[sensor_id] = np.fft.irfft(spectrum, n=window.size)
    return {**inputs, "sensor_windows": windows}


def _with_position_error(inputs: dict, position_std_m: float = POSITION_STD_M) -> dict:
    return {**inputs, "node_position_std_m": dict.fromkeys(inputs["sensor_positions"], position_std_m)}


def _solver(name: str, **settings):
    return build_localizer_from_settings(Settings(**settings)).algorithms[name]


def _dispatcher(name: str) -> LocalizationDispatcher:
    return build_localizer_from_settings(Settings(localization_strategy="fixed", localization_algorithm=name))


def _region_m2(result: LocalizationResult) -> np.ndarray:
    return np.asarray(result.position_covariance_m2)


def _assert_same_fix(first: LocalizationResult, second: LocalizationResult) -> None:
    assert first.position_m == second.position_m
    assert (first.confidence, first.range_projection_mode) == (second.confidence, second.range_projection_mode)
    assert first.range_observability == second.range_observability


@pytest.mark.parametrize("name", SOLVERS)
def test_a_stated_position_error_shifts_one_array_across_its_bearing(name: str) -> None:
    """All microphones of one node move together, so across the line of sight its fix moves by the same metres."""
    inputs = _scene_inputs("tetra", "mid", 2)
    exact, uncertain = (_solver(name).localize(**case) for case in (inputs, _with_position_error(inputs)))
    _assert_same_fix(exact, uncertain)
    sight = np.asarray(exact.position_m) - np.mean(list(inputs["sensor_positions"].values()), axis=0)
    across = np.eye(3) - np.outer(sight, sight) / (sight @ sight)
    added_m2 = across @ (_region_m2(uncertain) - _region_m2(exact)) @ across
    np.testing.assert_allclose(added_m2, POSITION_STD_M**2 * across, atol=0.02 * POSITION_STD_M**2)
    assert exact.node_position_covariance_m2 is None
    assert "node_position_covariance_m2" not in uncertain.model_dump()


@pytest.mark.parametrize("layout", ["tetra x3, 12 m", "5 points, 30 m"])
@pytest.mark.parametrize("name", SOLVERS)
def test_a_stated_position_error_widens_a_network_region_only(name: str, layout: str) -> None:
    inputs = _scene_inputs(layout, "near", 3)
    exact, uncertain = (_solver(name).localize(**case) for case in (inputs, _with_position_error(inputs)))
    _assert_same_fix(exact, uncertain)
    assert np.linalg.eigvalsh(_region_m2(uncertain) - _region_m2(exact)).min() > 0.0


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("name", SOLVERS)
def test_the_curvature_guard_setting_reaches_the_solve(monkeypatch: pytest.MonkeyPatch, name: str, enabled: bool) -> None:
    real_solve, seen = cartesian_tdoa.solve_cartesian_tdoa, []

    def spy(**inputs):
        seen.append(inputs["network_curvature_guard_enabled"])
        return real_solve(**inputs)

    monkeypatch.setattr(cartesian_tdoa, "solve_cartesian_tdoa", spy)
    solver = _solver(name, localization_network_curvature_guard_enabled=True) if enabled else _solver(name)
    solver.localize(**_scene_inputs("tetra x3, 12 m", "near", 3))
    assert seen == [enabled]


@pytest.mark.parametrize("name", SOLVERS)
def test_unusable_input_is_refused(name: str) -> None:
    inputs = _scene_inputs("5 points, 30 m", "near", 1)
    sensor_ids = sorted(inputs["sensor_positions"])
    broken_window = np.full_like(inputs["sensor_windows"][sensor_ids[0]], np.nan)
    with pytest.raises(LocalizationError, match="NaN/Inf"):
        _solver(name).localize(**{**inputs, "sensor_windows": {**inputs["sensor_windows"], sensor_ids[0]: broken_window}})
    with pytest.raises(LocalizationError, match="non-finite"):
        lost = {**inputs["sensor_positions"], sensor_ids[0]: np.array([np.inf, 0.0, 0.0])}
        _solver(name).localize(**{**inputs, "sensor_positions": lost})
    # Five windows, but only three of them come from a known place.
    with pytest.raises(LocalizationError, match="at least 4 active sensors"):
        placed = {sensor_id: inputs["sensor_positions"][sensor_id] for sensor_id in sensor_ids[:3]}
        _solver(name).localize(**{**inputs, "sensor_positions": placed})


@pytest.mark.parametrize("name", SOLVERS)
def test_cross_node_pairs_are_counted(name: str) -> None:
    inputs = _scene_inputs("5 points, 30 m", "near", 1)
    assert _solver(name).localize(**inputs).cross_node_pairs_measured == 10
    array = _scene_inputs("tetra", "mid", 0)
    assert _solver(name).localize(**array).cross_node_pairs_measured == 0
    # Without node names no pair can be shown to be cross-node.
    assert _solver(name).localize(**{**array, "sensor_node_ids": None}).cross_node_pairs_measured is None


@pytest.mark.parametrize("half_space", ["upper", "lower"])
@pytest.mark.parametrize("name", SOLVERS)
def test_a_stated_side_does_not_overrule_an_array_that_hears_height(name: str, half_space: str) -> None:
    inputs = _scene_inputs("tetra", "mid", 0)
    free, sided = _solver(name).localize(**inputs), _solver(name).localize(**inputs, half_space=half_space)
    assert sided.half_space_applied is False
    assert sided.model_dump() == free.model_dump()


# --- Dispatcher: refusal and the low-frequency widening ------------------------


@pytest.mark.parametrize("name", SOLVERS)
def test_no_registered_solver_needs_the_fallback(name: str) -> None:
    dispatcher = _dispatcher(name)
    result = dispatcher.localize(**_with_position_error(_scene_inputs("5 points, 30 m", "near", 1)))
    assert (result.resolved_algorithm, dispatcher.fallback_count()) == (name, 0)


@pytest.mark.parametrize("stated", [True, False])
def test_a_solver_that_cannot_take_a_stated_position_error_is_refused(caplog: pytest.LogCaptureFixture, stated: bool) -> None:
    dispatcher = LocalizationDispatcher(
        strategy="fixed", default_algorithm="plugin", algorithms={"gcc_phat": LocalizationEngine(), "plugin": StubLocalizer("plugin", 0.9)}
    )
    # Zero says "exact": nothing is lost by a solver that cannot take it.
    inputs = _with_position_error(_scene_inputs("tetra", "mid", 0), POSITION_STD_M if stated else 0.0)
    del inputs["sensor_timing_uncertainty_seconds"]
    with caplog.at_level(logging.WARNING):
        result = dispatcher.localize(**inputs)
    assert result.resolved_algorithm == ("gcc_phat" if stated else "plugin")
    assert dispatcher.fallback_count() == int(stated)
    assert ("does not support node_position_std_m" in caplog.text) is stated


@pytest.mark.parametrize("name", SOLVERS)
@pytest.mark.parametrize("layout", ["tetra", "tilted planar"])
def test_a_low_sound_widens_the_bearing_but_not_the_position_error(name: str, layout: str) -> None:
    # Both sides of the tilted board: one of them makes the fold mirror the solve and its position term.
    scenes = [_scene_inputs("tetra", "mid", 2)] if layout == "tetra" else [_tilted_planar_inputs(side) for side in ("upper", "lower")]
    for inputs in map(_low_passed, scenes):
        dispatcher = _dispatcher(name)
        exact, uncertain = dispatcher.localize(**inputs), dispatcher.localize(**_with_position_error(inputs))
        assert dispatcher.fallback_count() == 0
        _assert_same_fix(exact, uncertain)
        assert exact.dominant_frequency_hz < 0.5 * exact.alias_cutoff_hz
        assert np.trace(_region_m2(exact)) > np.trace(_region_m2(_solver(name).localize(**inputs)))
        np.testing.assert_allclose(
            _region_m2(uncertain) - _region_m2(exact), uncertain.node_position_covariance_m2, rtol=1.0e-5, atol=1.0e-5
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("name", SOLVERS)
async def test_bearing_fusion_gets_the_same_cone_width_with_and_without_a_position_error(tmp_path: Path, name: str) -> None:
    """The fusion takes the stated error off unscaled; what is left must be the bearing's own spread."""
    inputs = _low_passed(_scene_inputs("tetra", "mid", 2))
    centroid_m = np.mean(list(inputs["sensor_positions"].values()), axis=0)
    lateral_std_m = []
    for position_std_m in (0.0, POSITION_STD_M):
        localization = _dispatcher(name).localize(**_with_position_error(inputs, position_std_m))
        assert localization.resolved_algorithm == name
        async with _bearing_fusion_node(tmp_path, f"cone_{position_std_m}") as fusion:
            branch = fusion._build_localization_branch(
                localization=localization,
                selected_windows=inputs["sensor_windows"],
                classification_windows=inputs["sensor_windows"],
                capability_tier="full_3d",
                contributing_centroid_m=centroid_m,
            )
            assert branch is not None
            await fusion._maybe_fuse_multi_node_bearing(
                branch,
                node_id="node-0",
                contributing_centroid_m=centroid_m,
                event_time_ns=1_000,
                sound_speed_mps=343.0,
                node_position_std_m=position_std_m,
            )
            (cone,) = fusion._bearing_fusion_store._observations
            assert cone.position_std_m == position_std_m
            lateral_std_m.append(cone.lateral_std_m)
    assert lateral_std_m[1] == pytest.approx(lateral_std_m[0], rel=0.02)
