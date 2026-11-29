"""Long-range ladder gate (use-case plan 0F), opt-in: ``MINIMAPPR_RUN_USE_CASE_GATES=1``.

Renders the ladder once, then replays it through each backend with real
classifiers (``MINIMAPPR_USE_CASE_GATE_CLASSIFIER=stub`` for the stub) and
re-runs the faint-call admission measurements. ``MINIMAPPR_LONG_RANGE_LADDER_QUICK=1``
runs the iteration subset. Report-only: the Wave 0 baseline is expected to
fail the Wave 2 flip criteria; the test asserts the run is complete and
scorable (every upload accepted, every criterion evaluated). The JSON lands in
the test's temporary directory; record baselines with the CLI
(``python -m minimappr.sim.long_range_ladder_gate``). For the ~15 min per
backend budget point ``MINIMAPPR_USE_CASE_GATE_SIDECAR_BINARY`` at a release
sidecar build (the debug build falls behind real time on three nodes).
"""

from __future__ import annotations

import os

import pytest

from minimappr.sim.long_range_ladder_config import LongRangeLadderGateConfig, quick_gate_config
from minimappr.sim.long_range_ladder_gate import _print_summary, render_ladder_scenes, run_gate_for_backend
from minimappr.sim.long_range_ladder_metrics import gate_criteria
from minimappr.sim.rust_build_artifacts import RustBinaryUnavailable
from minimappr.sim.use_case_classifier_mode import ClassifierMode, real_classifier_unavailable_reason
from minimappr.sim.use_case_gate_results import write_gate_result
from minimappr.sim.use_case_replay_bridge import IngestBackend

GATES_ENVIRONMENT_VARIABLE = "MINIMAPPR_RUN_USE_CASE_GATES"
QUICK_ENVIRONMENT_VARIABLE = "MINIMAPPR_LONG_RANGE_LADDER_QUICK"
CLASSIFIER_ENVIRONMENT_VARIABLE = "MINIMAPPR_USE_CASE_GATE_CLASSIFIER"

pytestmark = pytest.mark.skipif(
    os.environ.get(GATES_ENVIRONMENT_VARIABLE) != "1",
    reason=f"use-case gates are opt-in ({GATES_ENVIRONMENT_VARIABLE}=1)",
)


def _gate_config() -> LongRangeLadderGateConfig:
    return quick_gate_config() if os.environ.get(QUICK_ENVIRONMENT_VARIABLE) == "1" else LongRangeLadderGateConfig()


def _classifier_mode() -> ClassifierMode:
    return ClassifierMode(os.environ.get(CLASSIFIER_ENVIRONMENT_VARIABLE, ClassifierMode.REAL.value))


@pytest.fixture(scope="module")
def ladder_scenes(tmp_path_factory):
    try:
        return render_ladder_scenes(_gate_config(), tmp_path_factory.mktemp("long_range_ladder_scenes"))
    except RustBinaryUnavailable as error:
        pytest.skip(f"minimappr-sim unavailable: {error}")


@pytest.mark.parametrize("backend", list(IngestBackend), ids=lambda backend: backend.value)
def test_long_range_ladder_gate(backend: IngestBackend, ladder_scenes, tmp_path):
    classifier_mode = _classifier_mode()
    if classifier_mode is ClassifierMode.REAL and (reason := real_classifier_unavailable_reason()) is not None:
        pytest.skip(reason)
    config = _gate_config()
    try:
        result = run_gate_for_backend(backend, classifier_mode, ladder_scenes, config, tmp_path, run_label="pytest")
    except RustBinaryUnavailable as error:
        pytest.skip(f"Rust binary unavailable: {error}")
    json_path = write_gate_result(result, tmp_path / "results")
    _print_summary(result, json_path)
    assert all(replay["all_uploads_received"] for replay in result.extra["replays"]), result.extra["replays"]
    assert [outcome.criterion.name for outcome in result.outcomes] == [
        criterion.name for criterion in gate_criteria(backend, config.criteria)
    ]
    assert result.extra["emissions"], "no ladder emission was scored"
