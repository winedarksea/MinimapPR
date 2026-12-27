"""The gate must fail a bad change and pass a good one (``scripts/localization_change_gate.py``)."""

from __future__ import annotations

import copy
from unittest import mock

import numpy as np
import pytest

from scripts import localization_change_gate
from scripts.compare_solve_times import alternating_ratios, within_limits
from scripts.localization_change_gate import PairedScenes, Target, Verdicts, judge, judge_slice, judge_target, paired_scenes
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
    # Half the recordings twice as bad, half as good: nothing is proven, but it is far too much.
    spread = np.where(np.arange(160) % 8 < 5, 60.0, 20.0)
    assert percentile_ratio(old, spread, 50, cluster_bootstrap_picks(clusters)).low < 1.0
    assert judge_slice(old, spread, clusters, "azimuth_deg")


def test_a_recording_that_loses_its_calls_is_named(capsys) -> None:
    rows, fewer = scene_rows(), scene_rows()
    for row in fewer:
        if row["recording"] == RECORDINGS[3]:
            del row["azimuth_deg"]
    judge(rows, fewer, None)
    assert f"LOOK: rust, recorded, azimuth_deg (288 scenes): over 10% of all calls lost in ['{RECORDINGS[3]}']" in capsys.readouterr().out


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


def test_losing_faint_calls_fails_even_when_others_are_gained() -> None:
    rows, traded = scene_rows(), scene_rows()
    for index, (old, new) in enumerate(zip(rows, traded)):
        if index % 4 == 0:
            del (new if old["snr_band"] == "faint" else old)["azimuth_deg"]
    assert not judge(rows, traded, None)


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
