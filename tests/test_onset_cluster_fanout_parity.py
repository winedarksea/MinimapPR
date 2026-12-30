"""Parity: sidecar onset-cluster fan-out vs the Python onset-SRP stage (use-case plan 1B).

``tests/fixtures/onset_cluster_fanout_cases.json`` holds, per cluster list, the
products the Python ``OnsetSrpLocalizationStage`` makes (which clusters, in
what order, each one's event time). The Rust test
``onset_cluster_manifest_fanout_tests::fan_out_matches_the_python_stage_fixture``
reads the same file. This test rebuilds it from the Python code, so a change on
the Python side shows up as a fixture refresh, not a silent Rust divergence.
"""

from __future__ import annotations

import pytest
import json

from tests.onset_cluster_fanout_cases import FIXTURE_PATH, build_cases

pytestmark = pytest.mark.parity


def test_fixture_equals_a_fresh_build_from_the_python_stage() -> None:
    stored = json.loads(FIXTURE_PATH.read_text())
    assert stored == json.loads(json.dumps(build_cases())), (
        "regenerate with `python -m tests.onset_cluster_fanout_cases`"
    )


def test_fixture_covers_multi_cluster_windows_and_promotion() -> None:
    cases = {case["name"]: case for case in build_cases()["cases"]}
    overlap = cases["golden_case2"]["expected_accepted_only"]
    assert [report["window_cluster_index"] for report in overlap] == [0, 2]
    assert {report["sibling_cluster_count"] for report in overlap} == {2}
    assert overlap[0]["onset_time_ns"] < overlap[1]["onset_time_ns"]
    mix = cases["promotion_mix"]
    assert [r["window_cluster_index"] for r in mix["expected_accepted_only"]] == [1, 5]
    # Only the band-distinct, persistence-only tentative is promoted, after the accepted ones.
    assert [r["window_cluster_index"] for r in mix["expected_with_promotion"]] == [1, 5, 0]
