"""Bird chorus gate (use-case plan 0D): overlapping real-audio callers through
the full app, on the Rust sidecar and on Python direct ingest, real BirdNET.

Each scene (``bird_chorus_gate_scenes``) is rendered by ``minimappr-sim``,
replayed by ``use_case_replay_bridge.replay_bundle_through_full_app`` with
the shipped settings (``bird_chorus_gate_environment``), and scored by
``bird_chorus_gate_scoring``. One ``GateResult`` per (scene, backend) goes to
``bench_results/use_case_gates/bird_chorus/`` and a row to
``docs/use_case_gate_results.md``.

Criteria (Wave 1 flips its bird flags only if they pass):
* four-bird scene: individual recall >= 0.75, 0 label swaps, 0 duplicates;
* every scene: survey-render species recall >= its baseline. The baseline is
  ``--survey-baseline`` when given, else the latest recorded
  ``--baseline-run-label`` (default ``final-shipped-defaults``) result for the same
  scene/backend/classifier; with neither, the run is the baseline (threshold
  0, said so in the notes).

Usage::

    python -m minimappr.sim.bird_chorus_gate --backend both --classifier real --run-label latest
    python -m minimappr.sim.bird_chorus_gate --backend rust_sidecar --scene four_bird_real_audio \\
        --app-env MINIMAPPR_LOCALIZATION_ONSET_CLUSTERING_ENABLED=true --document-path /tmp/scratch.md
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from minimappr.sim.bird_chorus_gate_environment import bird_chorus_app_environment
from minimappr.sim.bird_chorus_gate_scenes import ALL_SCENES, DEFAULT_SCENE_SEED, FOUR_BIRD_SCENE, render_scene_bundle
from minimappr.sim.bird_chorus_gate_scoring import (
    BIRD_CHORUS_GATE_NAME,
    DEFAULT_BASELINE_RUN_LABEL,
    ChorusReplayCapture,
    bird_chorus_criteria,
    clip_kind_by_manifest_id,
    detections_on_bundle_clock,
    entity_maps_from_listing,
    load_chorus_bundle,
    SurveyRenderBaselineUnavailable,
    load_recorded_survey_render_baseline,
    score_bird_chorus_capture,
    survey_labels_by_manifest_id,
)
from minimappr.sim.replay_app_session import HTTP_OK, fetch_stored_tracks
from minimappr.sim.replay_sidecar import ReplayPacing
from minimappr.sim.use_case_classifier_mode import ClassifierMode
from minimappr.sim.use_case_gate_results import (
    DEFAULT_RESULTS_DOCUMENT,
    DEFAULT_RESULTS_ROOT,
    GateResult,
    build_gate_result,
    record_gate_result_row,
    write_gate_result,
)
from minimappr.sim.use_case_replay_bridge import (
    BundleReplayRequest,
    BundleReplayResult,
    IngestBackend,
    ManifestCollection,
    ReplayObserver,
    replay_bundle_through_full_app,
)

BACKEND_CHOICE_BOTH = "both"
ENTITIES_PATH = "/api/v1/entities"
FUSION_STATUS_PATH = "/api/v1/fusion/status"
SURVEY_LABEL_COUNTS_METRIC = "survey_classification_label_counts"


@dataclass(frozen=True, slots=True)
class BirdChorusGateRunConfig:
    # Twice real time, as the bridge default: near-live arrival without doubling the run.
    replay_speedup: float = 2.0
    # After the last upload, stop waiting once the stored detections stop changing for this long...
    detection_stable_seconds: float = 12.0
    # ...or after this long at most (a loaded machine classifies the last render late).
    detection_wait_seconds: float = 120.0
    detection_settle_seconds: float = 3.0
    scene_seed: int = DEFAULT_SCENE_SEED


class DetectionCountStable:
    """``detections_complete`` predicate: True once the stored detection count has
    not changed for ``stable_seconds`` (the run cannot know how many to expect)."""

    def __init__(self, stable_seconds: float, *, clock=time.monotonic) -> None:
        self._stable_seconds = stable_seconds
        self._clock = clock
        self._last_count: int | None = None
        self._last_change_time: float = clock()

    def __call__(self, detections: list[dict], packet_time_shift_ns: int) -> bool:
        del packet_time_shift_ns
        now = self._clock()
        if len(detections) != self._last_count:
            self._last_count = len(detections)
            self._last_change_time = now
            return False
        return now - self._last_change_time >= self._stable_seconds


@dataclass
class OperatorViewRecorder(ReplayObserver):
    """Reads what the map would show when the replay ends: live tracks and bird entities
    (both live in the app process only, so they must be read before it stops)."""

    visible_track_ids: list[str] = field(default_factory=list)
    entities: list[dict] = field(default_factory=list)
    # Python direct's survey classifications (FusionMetrics), label -> count.
    survey_classification_label_counts: dict[str, int] = field(default_factory=dict)

    def on_replay_finished(self, client: Any) -> None:
        self.visible_track_ids = sorted(str(track["id"]) for track in fetch_stored_tracks(client, include_dropped=False))
        response = client.get(ENTITIES_PATH)
        if response.status_code != HTTP_OK:
            raise RuntimeError(f"GET {ENTITIES_PATH} answered {response.status_code}: {response.text}")
        self.entities = list(response.json().get("entities") or [])
        status = client.get(FUSION_STATUS_PATH)
        if status.status_code != HTTP_OK:
            raise RuntimeError(f"GET {FUSION_STATUS_PATH} answered {status.status_code}: {status.text}")
        metrics = status.json().get("metrics") or {}
        self.survey_classification_label_counts = dict(metrics.get(SURVEY_LABEL_COUNTS_METRIC) or {})


@dataclass
class BirdChorusSceneRun:
    scene: str
    backend: IngestBackend
    classifier_mode: ClassifierMode
    bundle_path: Path
    capture: ChorusReplayCapture
    metrics: dict[str, Any]
    effective_settings: dict[str, Any]
    replay_wall_seconds: float
    total_wall_seconds: float
    manifest_replay_gap_count: int
    sidecar_caught_up: bool | None


def capture_from_replay(result: BundleReplayResult, recorder: OperatorViewRecorder) -> ChorusReplayCapture:
    entity_ids, entity_ids_by_track, entity_positions = entity_maps_from_listing(recorder.entities)
    return ChorusReplayCapture(
        rows=detections_on_bundle_clock(result.detections, result.packet_time_shift_ns),
        visible_track_ids=list(recorder.visible_track_ids),
        entity_ids=entity_ids,
        entity_ids_by_track=entity_ids_by_track,
        entity_positions_m=entity_positions,
        clip_kind_by_manifest_id=clip_kind_by_manifest_id(result.manifests),
        survey_labels_by_manifest_id=survey_labels_by_manifest_id(result.manifests),
        python_survey_classification_labels=sorted(recorder.survey_classification_label_counts),
    )


def run_bird_chorus_scene(
    scene: str,
    backend: IngestBackend,
    classifier_mode: ClassifierMode,
    work_directory: Path,
    *,
    run_config: BirdChorusGateRunConfig = BirdChorusGateRunConfig(),
    app_environment_overrides: Mapping[str, str] | None = None,
) -> BirdChorusSceneRun:
    """Render (cached), replay through the full app on ``backend`` and score one scene."""
    bundle_path = render_scene_bundle(scene, work_directory / "bundles", seed=run_config.scene_seed)
    recorder = OperatorViewRecorder()
    replay = replay_bundle_through_full_app(
        BundleReplayRequest(
            bundle_path=bundle_path,
            work_directory=Path(tempfile.mkdtemp(prefix=f"{scene}-{backend.value}-", dir=work_directory)),
            backend=backend,
            classifier_mode=classifier_mode,
            app_environment=bird_chorus_app_environment(app_environment_overrides),
            pacing=ReplayPacing(speedup=run_config.replay_speedup),
            detection_wait_seconds=run_config.detection_wait_seconds,
            detection_settle_seconds=run_config.detection_settle_seconds,
            detections_complete=DetectionCountStable(run_config.detection_stable_seconds),
            manifest_collection=ManifestCollection.LIVE_STREAM,
            wait_for_sidecar_to_reach_capture_end=backend is IngestBackend.RUST_SIDECAR,
            observers=(recorder,),
        )
    )
    capture = capture_from_replay(replay, recorder)
    return BirdChorusSceneRun(
        scene=scene,
        backend=backend,
        classifier_mode=classifier_mode,
        bundle_path=bundle_path,
        capture=capture,
        metrics=score_bird_chorus_capture(load_chorus_bundle(bundle_path), capture),
        effective_settings=replay.effective_settings,
        replay_wall_seconds=replay.replay_wall_seconds,
        total_wall_seconds=replay.total_wall_seconds,
        manifest_replay_gap_count=replay.manifest_replay_gap_count,
        sidecar_caught_up=replay.sidecar_caught_up,
    )


def resolve_survey_render_baseline(
    run: BirdChorusSceneRun,
    *,
    explicit_baseline: float | None,
    results_root: Path,
    baseline_run_label: str,
    run_label: str,
) -> tuple[float, str]:
    """(threshold, where it came from) for the survey-render criterion.

    Only the baseline run itself may go without a recorded baseline (threshold
    0); any other run raises ``SurveyRenderBaselineUnavailable`` rather than
    passing "not below baseline" against 0 (results are git-ignored, so a
    fresh checkout or worktree has none)."""
    if explicit_baseline is not None:
        return float(explicit_baseline), "survey baseline given on the command line"
    recorded = load_recorded_survey_render_baseline(
        results_root,
        scenario=run.scene,
        backend=run.backend.value,
        classifier_mode=run.classifier_mode.value,
        run_label=baseline_run_label,
    )
    if recorded is None:
        if run_label != baseline_run_label:
            raise SurveyRenderBaselineUnavailable(
                f"no recorded {baseline_run_label!r} survey baseline for {run.scene}/{run.backend.value}/"
                f"{run.classifier_mode.value} under {results_root}: record one with --run-label "
                f"{baseline_run_label} or pass --survey-baseline"
            )
        return 0.0, f"no recorded {baseline_run_label!r} survey baseline: this run is the baseline (threshold 0)"
    return recorded, f"survey baseline from the latest recorded {baseline_run_label!r} result"


def gate_result_for_run(
    run: BirdChorusSceneRun,
    *,
    run_label: str,
    survey_render_baseline: float,
    baseline_note: str,
    app_environment_overrides: Mapping[str, str] | None = None,
) -> GateResult:
    return build_gate_result(
        gate=BIRD_CHORUS_GATE_NAME,
        scenario=run.scene,
        backend=run.backend.value,
        classifier_mode=run.classifier_mode.value,
        metrics={key: value for key, value in run.metrics.items() if key != "detections_brief"},
        criteria=bird_chorus_criteria(
            is_flip_bar_scene=run.scene == FOUR_BIRD_SCENE, survey_render_baseline=survey_render_baseline
        ),
        effective_settings=run.effective_settings,
        run_label=run_label,
        notes=baseline_note,
        extra={
            "bundle_path": run.bundle_path,
            "replay_wall_seconds": run.replay_wall_seconds,
            "total_wall_seconds": run.total_wall_seconds,
            "manifest_replay_gap_count": run.manifest_replay_gap_count,
            "sidecar_caught_up": run.sidecar_caught_up,
            "app_environment_overrides": dict(app_environment_overrides or {}),
            "detections_brief": run.metrics.get("detections_brief"),
            "capture": run.capture.as_json(),
        },
    )


def _parse_environment_assignments(assignments: Sequence[str]) -> dict[str, str]:
    parsed = {}
    for assignment in assignments:
        name, separator, value = assignment.partition("=")
        if not separator or not name:
            raise argparse.ArgumentTypeError(f"--app-env expects NAME=VALUE, got {assignment!r}")
        parsed[name] = value
    return parsed


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m minimappr.sim.bird_chorus_gate", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--backend", choices=[*(backend.value for backend in IngestBackend), BACKEND_CHOICE_BOTH], default=BACKEND_CHOICE_BOTH
    )
    parser.add_argument("--classifier", choices=[mode.value for mode in ClassifierMode], default=ClassifierMode.REAL.value)
    parser.add_argument("--run-label", default="latest")
    parser.add_argument("--scene", action="append", choices=ALL_SCENES, help="repeatable; default: every scene")
    parser.add_argument("--work-dir", type=Path, default=None, help="render cache + app work dirs (default: a temp dir)")
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--document-path", type=Path, default=DEFAULT_RESULTS_DOCUMENT)
    parser.add_argument("--no-document", action="store_true", help="write the JSON results only")
    parser.add_argument("--survey-baseline", type=float, default=None)
    parser.add_argument("--baseline-run-label", default=DEFAULT_BASELINE_RUN_LABEL)
    parser.add_argument("--app-env", action="append", default=[], metavar="NAME=VALUE")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_argument_parser().parse_args(argv)
    backends = (
        list(IngestBackend) if arguments.backend == BACKEND_CHOICE_BOTH else [IngestBackend(arguments.backend)]
    )
    classifier_mode = ClassifierMode(arguments.classifier)
    scenes = arguments.scene or list(ALL_SCENES)
    overrides = _parse_environment_assignments(arguments.app_env)
    work_directory = arguments.work_dir or Path(tempfile.mkdtemp(prefix="bird_chorus_gate_"))
    work_directory.mkdir(parents=True, exist_ok=True)
    all_passed = True
    for backend in backends:
        for scene in scenes:
            run = run_bird_chorus_scene(
                scene, backend, classifier_mode, work_directory, app_environment_overrides=overrides
            )
            baseline, note = resolve_survey_render_baseline(
                run,
                explicit_baseline=arguments.survey_baseline,
                results_root=arguments.results_root,
                baseline_run_label=arguments.baseline_run_label,
                run_label=arguments.run_label,
            )
            result = gate_result_for_run(
                run,
                run_label=arguments.run_label,
                survey_render_baseline=baseline,
                baseline_note=note,
                app_environment_overrides=overrides,
            )
            json_path = write_gate_result(result, arguments.results_root)
            if not arguments.no_document:
                record_gate_result_row(result, json_path, arguments.document_path)
            all_passed &= result.passed
            print(json.dumps(_console_summary(result, json_path)), flush=True)
    return 0 if all_passed else 1


def _console_summary(result: GateResult, json_path: Path) -> dict[str, Any]:
    return {
        "scene": result.scenario,
        "backend": result.backend,
        "passed": result.passed,
        "criteria": {outcome.criterion.name: outcome.observed for outcome in result.outcomes},
        "total_wall_seconds": round(float(result.extra.get("total_wall_seconds") or 0.0), 1),
        "json": str(json_path),
    }


if __name__ == "__main__":
    sys.exit(main())
