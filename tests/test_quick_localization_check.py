"""The one-minute check: its build runner, verdict and history (``scripts/quick_localization_check.py``)."""

from __future__ import annotations

import copy
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from minimappr.core.localization import LocalizationError
from scripts import quick_check_verdict as verdicts
from scripts import quick_localization_check as check
from scripts.measure_node_position_coverage import row_verdict
from scripts.solver_route import patched_everywhere, plain_result, production_dispatcher, scene_call, solve_call
from tests.pair_weight_scenes import HUMIDITY_FRACTION, SAMPLE_RATE_HZ, TEMPERATURE_C, SceneSpec, draw_scene

ROOT = Path(__file__).resolve().parents[1]


def rows(seed: int = 0, count: int = 120) -> list[dict]:
    rng = np.random.default_rng(seed)
    return [
        {
            "layout": "tetra x3, 12 m", "condition": "plain", "place": ("inside", "outside")[index % 2], "cluster": (index,),
            "solver": "gcc_phat", "outcome": "position", "azimuth_deg": float(np.exp(rng.normal(2.0, 1.0))),
            "horizontal_m": float(np.exp(rng.normal(1.0, 1.0))), "chi2": float(rng.chisquare(2)), "area_m2": 10.0,
        }
        for index in range(count)
    ]


def scaled(source: list[dict], key: str, factor: float, place: str | None = None) -> list[dict]:
    changed = copy.deepcopy(source)
    for row in changed:
        if place in (None, row["place"]):
            row[key] *= factor
    return changed


@pytest.mark.parametrize("factor, expected", [(1.0, verdicts.UNPROVEN), (1.5, verdicts.WORSE), (0.6, verdicts.BETTER)])
def test_verdict_follows_the_position_errors(factor: float, expected: str) -> None:
    old = rows()
    assert verdicts.judge(old, scaled(old, "horizontal_m", factor))[0] == expected


def test_a_loss_inside_the_network_is_not_averaged_away_by_a_gain_outside() -> None:
    old = rows()
    new = scaled(scaled(old, "horizontal_m", 1.5, "inside"), "horizontal_m", 0.6, "outside")
    verdict, judged = verdicts.judge(old, new)
    assert verdict == verdicts.WORSE
    assert {item.test.place: item.verdict for item in judged if item.test.measure.name == "position error"} == {
        "inside": verdicts.WORSE, "outside": verdicts.BETTER,
    }


def test_regions_that_shrink_are_worse_without_any_position_moving() -> None:
    old = rows()
    assert verdicts.judge(old, scaled(old, "chi2", 4.0))[0] == verdicts.WORSE


def test_calls_that_stop_getting_a_position_are_worse() -> None:
    old = rows()
    new = copy.deepcopy(old)
    for row in new[::4]:
        row["outcome"] = "bearing"
    assert verdicts.judge(old, new)[0] == verdicts.WORSE


def test_unrelated_noise_of_the_same_size_is_no_proven_change() -> None:
    called = [verdicts.judge(rows(seed), rows(seed + 100))[0] != verdicts.UNPROVEN for seed in range(20)]
    assert sum(called) <= 3


def test_swapping_labels_keeps_each_cluster_together() -> None:
    old, new = rows(1), rows(2)
    first, second = verdicts.swapped_labels(old, new, np.random.default_rng(0))
    for before, after, mine, other in zip(old, new, first, second):
        assert (mine is before and other is after) or (mine is after and other is before)


def test_a_coverage_row_fails_only_with_its_whole_interval_outside_the_range() -> None:
    assert row_verdict(890, 1000) == "pass"
    assert row_verdict(850, 1000) == "FAIL"
    assert row_verdict(1000, 1000) == "FAIL"
    assert row_verdict(0, 0) == "NO FIXES"


def test_record_keeps_one_line_per_revision_solver_and_seeds(tmp_path: Path) -> None:
    history = tmp_path / "history.csv"
    check.record("abc", "production", 71_000, 5, {"reported_share": 0.9}, history)
    check.record("abc", "production", 71_000, 5, {"reported_share": 0.8}, history)
    check.record("def", "production", 71_000, 5, {"reported_share": 0.7, "coverage_inside": None}, history)
    lines = [line for line in history.read_text().splitlines() if not line.startswith("#")]
    assert len(lines) == 3 and ",abc," in lines[1] and "0.8" in lines[1] and ",def," in lines[2]


def test_a_revision_is_exported_and_removed_and_a_directory_is_used_as_it_is() -> None:
    with check.build_tree("HEAD") as (tree, label):
        assert (tree / "minimappr" / "config.py").is_file() and tree != ROOT
    assert not tree.exists() and label
    with check.build_tree(str(ROOT)) as (tree, _):
        assert tree == ROOT


def test_the_worker_solves_with_the_given_build_and_applies_a_broken_variant(tmp_path: Path) -> None:
    scene = draw_scene(SceneSpec("tetra", "near", "strong", seed=1, source_kind="impulse", echoes=False))
    call = scene_call(scene, sample_rate_hz=SAMPLE_RATE_HZ, temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION)
    (tmp_path / "00000.pkl").write_bytes(pickle.dumps(call))
    with check.build_tree(str(ROOT)) as (tree, _):
        sound = check.solve_scenes(tree, tmp_path, None, None, 1)["00000.pkl"]
        swapped = check.solve_scenes(tree, tmp_path, None, "swapped channels", 1)["00000.pkl"]
    assert sound["solver"] == "esprit"
    assert swapped.get("position_m") != sound["position_m"]


@pytest.mark.parametrize("owner, name", [("minimappr.core.localization", "gcc_phat"), ("minimappr.core.cartesian_tdoa", "solve_cartesian_tdoa")])
def test_patches_reach_the_solvers_that_imported_the_function(owner: str, name: str) -> None:
    calls = []

    def counting(original):
        def counted(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        return counted

    scene = draw_scene(SceneSpec("tetra x3, 12 m", "near", "strong", seed=1, source_kind="impulse", echoes=False, clock_class="gps"))
    call = scene_call(scene, sample_rate_hz=SAMPLE_RATE_HZ, temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION)
    dispatcher = production_dispatcher("gcc_phat")
    with patched_everywhere(owner, name, counting):
        assert solve_call(dispatcher, call).resolved_algorithm == "gcc_phat"
    reached = len(calls)
    solve_call(dispatcher, call)
    assert reached > 0 and len(calls) == reached


def test_a_non_finite_position_is_a_lost_call() -> None:
    result = SimpleNamespace(
        position_m=[float("nan"), 1.0, 2.0], position_covariance_m2=None, range_projection_mode=None, resolved_algorithm="esprit"
    )
    with pytest.raises(LocalizationError, match="non-finite"):
        plain_result(result)
