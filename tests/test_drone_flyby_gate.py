"""Opt-in drone flyby use-case gate (plan 0E): both backends, real classifiers.

Runs only with ``MINIMAPPR_RUN_USE_CASE_GATES=1`` (about 5 min per backend:
the scenes replay in real time). Skips when the git-ignored drone dataset, the
models directory or the Rust toolchain is absent. Results go to ``tmp_path``;
record a baseline with the CLI instead (``python -m
minimappr.sim.drone_flyby_gate``). The run must complete and score every
scene; the Wave 3 criteria are asserted only with
``MINIMAPPR_USE_CASE_GATES_ENFORCE=1`` (they fail on today's pipeline).
"""

from __future__ import annotations

import os

import pytest

from minimappr.sim.drone_flyby_audio_assets import FlybyDatasetUnavailable
from minimappr.sim.drone_flyby_gate import record_outcomes, run_drone_flyby_gate
from minimappr.sim.drone_flyby_gate_config import ALL_FLYBY_GATE_SCENES, FlybySceneKind
from minimappr.sim.rust_build_artifacts import RustBinaryUnavailable
from minimappr.sim.use_case_classifier_mode import ClassifierMode, real_classifier_unavailable_reason
from minimappr.sim.use_case_replay_bridge import IngestBackend

RUN_GATES_ENVIRONMENT_VARIABLE = "MINIMAPPR_RUN_USE_CASE_GATES"
ENFORCE_GATES_ENVIRONMENT_VARIABLE = "MINIMAPPR_USE_CASE_GATES_ENFORCE"

pytestmark = pytest.mark.skipif(
    os.environ.get(RUN_GATES_ENVIRONMENT_VARIABLE) != "1",
    reason=f"use-case gates run only with {RUN_GATES_ENVIRONMENT_VARIABLE}=1",
)


@pytest.mark.parametrize("backend", list(IngestBackend), ids=lambda backend: backend.value)
def test_drone_flyby_gate(backend: IngestBackend, tmp_path) -> None:
    reason = real_classifier_unavailable_reason()
    if reason is not None:
        pytest.skip(reason)
    try:
        outcomes = run_drone_flyby_gate([backend], ClassifierMode.REAL, tmp_path / "work")
    except (FlybyDatasetUnavailable, RustBinaryUnavailable) as error:
        pytest.skip(str(error))
    written = record_outcomes(outcomes, "pytest", tmp_path / "results", document_path=None)

    assert [outcome.prepared.scene for outcome in outcomes] == list(ALL_FLYBY_GATE_SCENES)
    for outcome, (result, json_path) in zip(outcomes, written):
        assert json_path.is_file()
        assert outcome.recording.errors == []
        assert outcome.metrics["storage_poll_count"] > 0
        if outcome.prepared.scene.kind is FlybySceneKind.FLYBY:
            assert outcome.metrics["audible_seconds"] > 0.0, outcome.prepared.scene.name
            assert "live_feed.first_visible_track_latency_seconds" in outcome.metrics
            assert "storage_poll.first_visible_track_latency_seconds" in outcome.metrics
        if os.environ.get(ENFORCE_GATES_ENVIRONMENT_VARIABLE) == "1":
            failed = [outcome_.criterion.name for outcome_ in result.outcomes if not outcome_.passed]
            assert not failed, f"{result.scenario} on {result.backend}: {failed}"
