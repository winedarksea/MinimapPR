"""Consumed-onset memory parity (use-case plan 1A).

Replays ``tests/fixtures/consumed_onset_memory_cases.json`` through the Python
reference (``OnsetSrpLocalizationStage._remember`` / ``_consumed_samples``).
The Rust mirror (``minimappr_core::onset_clustering::consumed_onset_memory``)
replays the same fixture in ``consumed_onset_memory_tests.rs``, so the two
languages agree step by step.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from minimappr.config import Settings
from minimappr.core.onset_srp_localization_stage import OnsetSrpLocalizationStage

pytestmark = pytest.mark.parity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "consumed_onset_memory_cases.json"
FIXTURE_CASES = json.loads(FIXTURE_PATH.read_text())["cases"]


@pytest.mark.parametrize("case", FIXTURE_CASES, ids=[case["name"] for case in FIXTURE_CASES])
def test_python_reference_replays_fixture(case: dict) -> None:
    config = dataclasses.replace(Settings().onset_srp_clustering_config(), dedupe_ttl_seconds=case["dedupe_ttl_seconds"])
    stage = OnsetSrpLocalizationStage(config)
    for step_index, step in enumerate(case["steps"]):
        if step["op"] == "remember":
            result = SimpleNamespace(
                consumed_onset_samples_by_node={
                    node: tuple(samples) for node, samples in step["consumed_onset_samples_by_node"].items()
                }
            )
            stage._remember(result, step["span_start_ns"], step["sample_rate_hz"], step["now_ns"])
            remembered = {node: list(times) for node, times in stage._consumed_onset_ns_by_node.items()}
            assert remembered == step["expected_consumed_onset_times_ns"], step_index
        else:
            consumed = stage._consumed_samples(step["span_start_ns"], step["sample_rate_hz"])
            assert {node: list(samples) for node, samples in consumed.items()} == (
                step["expected_consumed_onset_samples_by_node"]
            ), step_index


def test_fixture_covers_the_reference_quirks() -> None:
    names = {case["name"] for case in FIXTURE_CASES}
    assert {
        "negative_offsets_before_span",
        "ties_round_half_to_even",
        "ttl_expiry_boundary_and_node_drop",
        "arrival_order_quirk_keeps_older_behind_newer",
    } <= names
