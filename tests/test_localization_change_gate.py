"""The gate must fail a bad change and pass a good one (``scripts/localization_change_gate.py``)."""

from __future__ import annotations

import copy
import json
from unittest import mock

import numpy as np
import pytest

from scripts import localization_change_gate
from scripts.compare_solve_times import alternating_ratios, within_limits
from scripts.localization_change_gate import PairedScenes, Target, Verdicts, coverage_problems, judge, judge_slice, judge_target, paired_scenes
from tests.recorded_outdoor_noise import CHANNEL_READINGS
from tests.paired_error_statistics import cluster_bootstrap_picks, percentile_ratio

RECORDINGS = [f"capture-{index}" for index in range(8)]
KINDS = ("coyote", "impulse", "song")
MEDIAN_TARGET = Target("median", 0.9)


def scene_rows(seeds: int = 6, spread: float = 0.5) -> list[dict]:
    rng = np.random.default_rng(0)
    return [
        {
            "path": "rust", "layout": "tetra", "range_band": "mid", "snr_band": level, "seed": 100 * index + seed, "source_kind": kind,
            "noise_kind": "recorded", "recording": recording, "scene_digest": f"{recording}{kind}{level}{seed}",
            "azimuth_deg": 20.0 * float(np.exp(spread * rng.standard_normal())),
        }
        for index, recording in enumerate(RECORDINGS) for kind in KINDS for level in ("faint", "strong") for seed in range(seeds)
    ]


def changed(rows: list[dict], factor, chosen=lambda row: True) -> list[dict]:
    result = copy.deepcopy(rows)
    for row in result:
        if chosen(row):
            row["azimuth_deg"] *= factor
    return result


def test_a_clear_gain_everywhere_passes() -> None:
    rows = scene_rows()
    assert judge(rows, changed(rows, 0.6), MEDIAN_TARGET)


def test_the_same_build_meets_no_target_but_does_no_harm() -> None:
    rows = scene_rows()
    assert not judge(rows, rows, MEDIAN_TARGET)
    assert judge(rows, rows, None)


def only_judged_without(recording: str):
    """Stands in for a target that is met only while ``recording`` is there."""
    return mock.patch.object(
        localization_change_gate, "meets_target", lambda scenes, *_: (any(row["recording"] == recording for row in scenes.old), "")
    )


def test_a_gain_that_needs_one_recording_fails(capsys) -> None:
    rows, verdicts = scene_rows(), Verdicts()
    with only_judged_without(RECORDINGS[0]):
        judge_target(verdicts, "x", PairedScenes(rows, rows), "azimuth_deg", MEDIAN_TARGET)
    assert not verdicts.all_pass
    assert f"fails without ['{RECORDINGS[0]}']" in capsys.readouterr().out


def test_one_recording_is_not_enough() -> None:
    rows = [row for row in scene_rows(20) if row["recording"] == RECORDINGS[0]]
    assert judge(rows, changed(rows, 0.5), None)
    assert not judge(rows, changed(rows, 0.5), MEDIAN_TARGET)


def test_a_gain_in_simulated_noise_does_not_hide_none_in_recorded_noise() -> None:
    recorded = scene_rows()
    simulated = [{**row, "recording": None, "noise_kind": kind, "scene_digest": kind + row["scene_digest"]}
                 for kind in ("road", "wind") for row in recorded]
    assert not judge(simulated + recorded, changed(simulated, 0.5) + changed(recorded, 1.04), MEDIAN_TARGET)
    assert judge(simulated + recorded, simulated + changed(recorded, 0.5), MEDIAN_TARGET)


def test_both_slice_rules_count() -> None:
    clusters = [f"capture-{index % 8}" for index in range(160)]
    old = np.full(160, 40.0)
    steady, proven = old * 1.05, old * 1.15
    assert not judge_slice(old, steady, clusters, "azimuth_deg")
    assert judge_slice(old, proven, clusters, "azimuth_deg")
    # Five of eight recordings worse, the others better: nothing is proven about the median.
    unproven = lambda error: np.where(np.arange(160) % 8 < 5, error, 20.0)  # noqa: E731
    assert percentile_ratio(old, unproven(60.0), 50, cluster_bootstrap_picks(clusters)).low < 1.0
    median_reasons = lambda new: [reason for reason in judge_slice(old, new, clusters, "azimuth_deg") if reason.startswith("p50")]  # noqa: E731
    assert not median_reasons(unproven(48.0))
    assert median_reasons(unproven(60.0))
    # Half as bad again, but by less than two degrees.
    assert not judge_slice(np.full(160, 3.0), np.full(160, 4.5), clusters, "azimuth_deg")


@pytest.mark.parametrize("name", ["source_kind", "layout", "snr_band", "range_band"])
def test_every_kind_of_slice_is_judged(name: str, capsys) -> None:
    rows = scene_rows()
    for index, row in enumerate(rows):
        if index % 2:
            row |= {name: "tetra, 3 mics" if name == "layout" else "damaged", "seed": 10_000 + index}
    damaged = rows[1][name]
    judge(rows, changed(rows, 1.4, lambda row: row[name] == damaged), None)
    assert f"\n        {name} {damaged}: p50" in capsys.readouterr().out


def test_the_tail_limit_is_five_percent() -> None:
    rows = scene_rows()
    assert judge(rows, changed(rows, 1.045), None)
    assert not judge(rows, changed(rows, 1.055), None)


def test_too_few_scenes_or_too_little_coverage_fail(capsys) -> None:
    rows = scene_rows()
    assert not judge(rows[:9], rows[:9], None)
    both = [{**row, "channel_reading": reading, "setting": [50.0, 0.85]} for reading in CHANNEL_READINGS for row in rows]
    assert not coverage_problems(both)
    assert coverage_problems([])
    assert coverage_problems([row for row in both if row["snr_band"] != "faint"])
    assert coverage_problems(both[: len(rows)])
    assert coverage_problems([*both, *({**row, "noise_kind": "other"} for row in both[: len(rows)])])
    assert coverage_problems([*both, {**both[0], "setting": [100.0, 0.85]}])


@pytest.mark.parametrize("still_placed", [0, 12])
def test_a_source_that_is_hardly_placed_any_more_fails(still_placed: int, capsys) -> None:
    """Its errors are gone, and calls gained elsewhere hide the loss in the total."""
    rows, traded, coyotes = scene_rows(), scene_rows(), 0
    for old, new in zip(rows, traded):
        coyotes += old["source_kind"] == "coyote"
        if old["source_kind"] == "song" or (old["source_kind"] == "coyote" and coyotes > still_placed):
            del (new if old["source_kind"] == "coyote" else old)["azimuth_deg"]
    assert not judge(rows, traded, None)
    assert f"source_kind coyote: only {still_placed} of 96 calls are still placed" in capsys.readouterr().out


def test_the_command_fails_on_missing_coverage_and_passes_a_complete_file(tmp_path, monkeypatch) -> None:
    rows = [{**row, "channel_reading": reading, "scene_digest": reading + row["scene_digest"]} for reading in CHANNEL_READINGS for row in scene_rows()]
    for name, chosen, code in (("complete", rows, 0), ("one_reading", rows[: len(rows) // 2], 1)):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(chosen), encoding="utf-8")
        monkeypatch.setattr("sys.argv", ["gate", str(path), str(path), "--no-target"])
        assert localization_change_gate.main() == code


def test_a_recording_that_loses_its_calls_is_named(capsys) -> None:
    rows, fewer = scene_rows(), scene_rows()
    for row in fewer:
        if row["recording"] == RECORDINGS[3]:
            del row["azimuth_deg"]
    judge(rows, fewer, None)
    looks = [line for line in capsys.readouterr().out.splitlines() if "LOOK" in line]
    assert len(looks) == 2  # all calls, faint calls
    assert all(f"recording {RECORDINGS[3]}" in line and RECORDINGS[0] not in line for line in looks)


def test_each_channel_reading_must_pass_alone() -> None:
    """Only one reading is true, so a gain in the other must not hide a loss."""
    first, second = ([{**row, "channel_reading": reading, "scene_digest": reading + row["scene_digest"]} for row in scene_rows()]
                     for reading in ("as stored", "2 and 3 swapped"))
    assert judge(first + second, changed(first, 0.5) + changed(second, 0.8), None)
    assert not judge(first + second, changed(first, 0.4) + changed(second, 1.2), None)


def test_range_counts_only_for_networks() -> None:
    rows = [{**row, "horizontal_m": 100.0 + row["azimuth_deg"]} for row in scene_rows()]
    range_ruined = [{**row, "horizontal_m": 9.0 * row["horizontal_m"]} for row in changed(rows, 0.6)]
    assert judge(rows, range_ruined, MEDIAN_TARGET)
    network = lambda chosen: [{**row, "layout": "5 points, 200 m"} for row in chosen]  # noqa: E731
    assert not judge(network(rows), network(range_ruined), MEDIAN_TARGET)
    assert not judge(rows, changed(rows, 0.6), MEDIAN_TARGET, "horizontal_m")


@pytest.mark.parametrize("damage", [
    lambda row: row["source_kind"] == "song",
    lambda row: row["snr_band"] == "faint",
])
def test_one_slice_made_worse_fails_despite_a_gain_overall(damage) -> None:
    rows = scene_rows()
    better = changed(rows, 0.5, lambda row: not damage(row))
    assert judge(rows, better, None)
    assert not judge(rows, changed(better, 1.35, damage), None)


def test_a_longer_tail_fails() -> None:
    rows = scene_rows()
    limit = np.percentile([row["azimuth_deg"] for row in rows], 85)
    assert not judge(rows, changed(rows, 1.09, lambda row: row["azimuth_deg"] > limit), None)


def failed_rules(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith("FAIL")]


def test_losing_faint_calls_fails_even_when_as_many_others_are_gained(capsys) -> None:
    rows, traded = scene_rows(), scene_rows()
    for old, new in zip(rows, traded):
        if old["seed"] % 100 == 0:
            del (new if old["snr_band"] == "faint" else old)["azimuth_deg"]
    assert not judge(rows, traded, None)
    (failed,) = failed_rules(capsys.readouterr().out)
    assert "faint calls localized" in failed


def test_losing_calls_that_are_not_faint_fails(capsys) -> None:
    rows, fewer = scene_rows(), scene_rows()
    for row in fewer:
        if row["seed"] % 100 == 0 and row["snr_band"] == "strong":
            del row["azimuth_deg"]
    assert not judge(rows, fewer, None)
    (failed,) = failed_rules(capsys.readouterr().out)
    assert "all calls localized" in failed


def test_different_audio_or_missing_scenes_stop_the_comparison() -> None:
    rows, other_audio, unnamed = scene_rows(), scene_rows(), scene_rows()
    other_audio[3]["scene_digest"] = "else"
    for broken in (other_audio, rows[1:], rows + rows[:1]):
        with pytest.raises(ValueError):
            paired_scenes(rows, broken)
    for row in unnamed:
        del row["scene_digest"]
    with pytest.raises(ValueError):
        paired_scenes(unnamed, unnamed)


def test_solve_times_alternate_and_ignore_one_disturbed_run() -> None:
    order = []

    def build(name: str, slow_run: int | None = None, factor: float = 1.0):
        def run() -> list[float]:
            order.append(name)
            return [factor * (10.0 if order.count(name) - 1 == slow_run else 1.0)] * 20

        return run

    assert within_limits(alternating_ratios(build("a", slow_run=2), build("b"), 5))
    assert "".join(order) == "abbaabbaab"
    assert not within_limits(alternating_ratios(build("c"), build("d", factor=1.15), 5))
