"""The E8 gate of the network curvature guard (``scripts/compare_e8_network_guard.py``) on made-up calls."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts import compare_e8_network_guard as gate

SEEDS = gate.PLANNED_SEED_COUNT
POSITION = {"outcome": "position", "range_mode": "range_refined", "horizontal_error_m": "2.0", "localized": "true", "covered": "true", "region_radius_m": "3.0"}
BEARING = {"outcome": "bearing", "range_mode": "range_bearing_projected", "horizontal_error_m": "", "localized": "", "covered": "", "region_radius_m": ""}
SCENE = {
    "call": "0", "event": "SingleBird", "clocks": "AllNtp", "nodes": "6", "aperture_m": "60.0", "hand_measured": "false",
    "truth_x_m": "1.0", "truth_y_m": "2.0", "truth_z_m": "3.0", "position_x_m": "1.0", "position_y_m": "4.0",
    "position_z_m": "3.0", "bearing_error_deg": "1.0", "solves": "1",
}


def _calls(guard_on: bool, seeds: int = SEEDS, changed: dict[int, dict] | None = None) -> list[dict]:
    """One right, covered position per seed, except the seeds in ``changed``."""
    changed = changed or {}
    return [
        {"seed": str(seed), **SCENE, **POSITION, "guard_changed_solves": str(int(seed in changed)) if guard_on else "", **changed.get(seed, {})}
        for seed in range(seeds)
    ]


def _write(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    return path


def _pairs(tmp_path: Path, off: list[dict], on: list[dict]) -> list[gate.CallPair]:
    return gate.paired_calls(_write(tmp_path / "off.tsv", off), _write(tmp_path / "on.tsv", on))


def test_a_small_recall_loss_passes_and_a_large_one_fails(tmp_path: Path) -> None:
    small = gate.judge(_pairs(tmp_path, _calls(False), _calls(True, changed={5: BEARING})))
    assert (small.verdict, small.calls_guard_acted, small.both_published) == (gate.PASS, 1, SEEDS - 1)
    # 1.5 points lost: under the limit itself, but the interval reaches past it.
    lost = {seed: BEARING for seed in range(6)}
    unproven = gate.judge(_pairs(tmp_path, _calls(False), _calls(True, changed=lost)))
    assert unproven.recall_on - unproven.recall_off > -gate.MAXIMUM_RECALL_LOSS > unproven.recall_interval[0]
    assert unproven.verdict == gate.FAIL


def test_lower_coverage_on_calls_both_publish_fails(tmp_path: Path) -> None:
    result = gate.judge(_pairs(tmp_path, _calls(False), _calls(True, changed={5: {"covered": "false"}})))
    assert (result.verdict, result.covered_off, result.covered_on) == (gate.FAIL, SEEDS, SEEDS - 1)


def test_an_idle_guard_and_a_short_run_never_pass(tmp_path: Path) -> None:
    assert gate.judge(_pairs(tmp_path, _calls(False), _calls(True))).verdict == gate.NO_EVIDENCE
    short = _pairs(tmp_path, _calls(False, seeds=5), _calls(True, seeds=5, changed={1: {"position_x_m": "1.1"}}))
    assert gate.judge(short).verdict == gate.INCOMPLETE


def test_the_calls_of_one_scene_are_resampled_together(tmp_path: Path) -> None:
    def two_calls(rows: list[dict]) -> list[dict]:
        return [{**row, "call": call} for row in rows for call in ("0", "1")]

    changed = {seed: BEARING for seed in range(6)}
    single = gate.judge(_pairs(tmp_path, _calls(False), _calls(True, changed=changed)))
    doubled = gate.judge(_pairs(tmp_path, two_calls(_calls(False)), two_calls(_calls(True, changed=changed))))
    assert doubled.recall_interval == single.recall_interval


@pytest.mark.parametrize(
    ("off", "on", "message"),
    [
        (_calls(True), _calls(True), "guard on"),
        (_calls(False), _calls(False), "guard off"),
        (_calls(False), _calls(True, seeds=SEEDS - 1), "same calls"),
        (_calls(False), _calls(True, changed={3: {"truth_x_m": "9.0"}}), "different scenes"),
        (_calls(False), _calls(True, changed={3: {"position_x_m": "9.0", "guard_changed_solves": "0"}}), "not because of the guard"),
    ],
)
def test_runs_that_differ_by_more_than_the_guard_are_refused(tmp_path: Path, off: list[dict], on: list[dict], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _pairs(tmp_path, off, on)


def test_the_command_prints_the_verdict_and_what_the_guard_did(tmp_path: Path, monkeypatch, capsys) -> None:
    paths = [_write(tmp_path / "off.tsv", _calls(False)), _write(tmp_path / "on.tsv", _calls(True, changed={5: BEARING}))]
    monkeypatch.setattr("sys.argv", ["compare_e8_network_guard.py", *map(str, paths)])
    assert gate.main() == 0
    printed = capsys.readouterr().out
    assert "| position -> bearing | yes | 1 |" in printed
    assert "**PASS**" in printed
