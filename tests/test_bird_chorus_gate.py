"""Opt-in bird chorus gate (use-case plan 0D): every chorus scene through the
full app on both ingest backends with real BirdNET.

Runs only with ``MINIMAPPR_RUN_USE_CASE_GATES=1`` (about 4-10 min per
backend). Skips when the real classifiers or the Rust binaries are missing.

By default it checks that every scene was replayed and scored (the Wave 0
baseline does not meet Wave 1's bar, so a red gate is expected until then)
and writes results under pytest's temp dir. Set
``MINIMAPPR_BIRD_CHORUS_GATE_ENFORCE=1`` to also fail on any failed criterion
(Wave 1's flip run). The survey-render baseline is read from
``bench_results/use_case_gates/bird_chorus/<scene>/`` (``final-shipped-defaults`` records).
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from minimappr.sim.bird_chorus_gate import gate_result_for_run, resolve_survey_render_baseline, run_bird_chorus_scene
from minimappr.sim.bird_chorus_gate_scenes import ALL_SCENES
from minimappr.sim.bird_chorus_gate_scoring import (
    DEFAULT_BASELINE_RUN_LABEL,
    DUPLICATE_ENTITY_METRIC,
    INDIVIDUAL_RECALL_METRIC,
    LABEL_SWAP_METRIC,
    SurveyRenderBaselineUnavailable,
)
from minimappr.sim.rust_build_artifacts import RustBinaryUnavailable
from minimappr.sim.use_case_classifier_mode import ClassifierMode, real_classifier_unavailable_reason
from minimappr.sim.use_case_gate_results import DEFAULT_RESULTS_ROOT, write_gate_result
from minimappr.sim.use_case_replay_bridge import IngestBackend

RUN_GATES_ENVIRONMENT_VARIABLE = "MINIMAPPR_RUN_USE_CASE_GATES"
ENFORCE_ENVIRONMENT_VARIABLE = "MINIMAPPR_BIRD_CHORUS_GATE_ENFORCE"

pytestmark = pytest.mark.skipif(
    os.environ.get(RUN_GATES_ENVIRONMENT_VARIABLE) != "1",
    reason=f"use-case gates are opt-in: set {RUN_GATES_ENVIRONMENT_VARIABLE}=1",
)


@pytest.mark.parametrize("backend", list(IngestBackend), ids=lambda backend: backend.value)
def test_bird_chorus_gate(backend: IngestBackend, tmp_path: Path) -> None:
    reason = real_classifier_unavailable_reason()
    if reason is not None:
        pytest.skip(reason)
    failures: list[str] = []
    for scene in ALL_SCENES:
        try:
            run = run_bird_chorus_scene(scene, backend, ClassifierMode.REAL, tmp_path)
        except RustBinaryUnavailable as unavailable:
            pytest.skip(str(unavailable))
        for metric in (INDIVIDUAL_RECALL_METRIC, LABEL_SWAP_METRIC, DUPLICATE_ENTITY_METRIC, "species_recall"):
            assert run.metrics.get(metric) is not None, f"{scene}/{backend.value}: {metric} missing"
        assert run.metrics["clip_kind_unresolved_detection_count"] == 0, f"{scene}: sidecar manifests went missing"
        try:
            baseline, note = resolve_survey_render_baseline(
                run,
                explicit_baseline=None,
                results_root=DEFAULT_RESULTS_ROOT,
                baseline_run_label=DEFAULT_BASELINE_RUN_LABEL,
                run_label="pytest",
            )
        except SurveyRenderBaselineUnavailable as missing:
            failures.append(f"{scene}: {missing}")
            baseline, note = 0.0, str(missing)
        result = gate_result_for_run(run, run_label="pytest", survey_render_baseline=baseline, baseline_note=note)
        json_path = write_gate_result(result, tmp_path / "results")
        failures += [
            f"{scene}: {outcome.criterion.name} observed {outcome.observed} vs {outcome.criterion.comparison} "
            f"{outcome.criterion.threshold} ({json_path})"
            for outcome in result.outcomes
            if not outcome.passed
        ]
    if os.environ.get(ENFORCE_ENVIRONMENT_VARIABLE) == "1":
        assert not failures, "\n".join(failures)
