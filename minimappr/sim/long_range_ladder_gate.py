"""Long-range ladder gate (use-case plan 0F): faint distant impulses, coyote
calls and howls, scored on either ingest backend.

Per backend:
1. render the ladder bundles (``long_range_ladder_scenes``): synthetic 30 ms
   impulse, synthetic FM howl and coyote recordings (skipped when the
   git-ignored dataset is absent), distances x in-band SNR steps at the
   nearest of three tetra nodes, each bundle ending in a noise-only tail; plus
   a noise-only rain scene;
2. replay each through the full app (``use_case_replay_bridge``) at the
   shipped settings (``long_range_ladder_app_environment``) plus any overrides;
3. score each emission (``long_range_ladder_scoring``): detected, localized,
   bearing / position error, cross-node solve, event clip, label; and false
   triggers per hour in the noise tails and the rain scene;
4. re-run the faint-call admission measurements (``long_range_admission_criteria``);
5. evaluate the Wave 2 flip criteria (``long_range_ladder_metrics.gate_criteria``)
   and write the standard gate result.

CLI::

    python -m minimappr.sim.long_range_ladder_gate --backend both --classifier real \
        --run-label wave0-baseline [--quick] [--set-env KEY=VALUE ...] [--no-document]
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from minimappr.sim.long_range_admission_criteria import (
    effective_settings_for,
    offline_trigger_noise_metrics,
    run_admission_cells,
)
from minimappr.sim.long_range_ladder_app_environment import ladder_app_environment
from minimappr.sim.long_range_ladder_config import (
    SOURCE_KIND_COYOTE,
    SOURCE_KINDS_BY_NAME,
    LongRangeLadderGateConfig,
    quick_gate_config,
    node_spacing_variant_config,
)
from minimappr.sim.long_range_ladder_metrics import cell_table, gate_criteria, ladder_summary_metrics
from minimappr.sim.long_range_ladder_scenes import (
    NANOSECONDS_PER_SECOND,
    LadderBundle,
    render_calibrated_ladder_bundle,
    render_rain_noise_bundle,
)
from minimappr.sim.long_range_ladder_scoring import (
    EmissionScore,
    NoiseTailScore,
    ReplayObservations,
    direct_observations,
    labelled_event_ids,
    score_emissions,
    score_noise_tail,
    sidecar_observations,
)
from minimappr.sim.long_range_ladder_sources import available_coyote_recordings, prepare_source_clips
from minimappr.sim.replay_sidecar import ReplayPacing
from minimappr.sim.synthetic_noise_backgrounds import RAIN_BACKGROUND
from minimappr.sim.use_case_classifier_mode import ClassifierMode, real_classifier_unavailable_reason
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
    replay_bundle_through_full_app,
)

GATE_NAME = "long_range_ladder"
BACKEND_CHOICE_BOTH = "both"


@dataclasses.dataclass(frozen=True)
class LadderScenes:
    ladder_bundles: tuple[LadderBundle, ...]
    rain_bundle: LadderBundle
    skipped_kinds: tuple[str, ...]


def render_ladder_scenes(config: LongRangeLadderGateConfig, work_directory: Path) -> LadderScenes:
    """Every bundle of one gate run (identical for both backends: render once)."""
    coyote_recordings = available_coyote_recordings()
    bundles = []
    skipped = []
    for kind_name in config.source_kind_names:
        if kind_name == SOURCE_KIND_COYOTE and not coyote_recordings:
            skipped.append(kind_name)
            continue
        clips = prepare_source_clips(
            kind_name, config.scene.snr_steps_db, work_directory / "clips", config.sources, coyote_recordings
        )
        bundles.append(
            render_calibrated_ladder_bundle(
                kind_name, clips, config.scene, work_directory, config.scoring.noise_tail_exclusion_seconds
            )
        )
    rain = render_rain_noise_bundle(config.scene, RAIN_BACKGROUND, work_directory)
    return LadderScenes(ladder_bundles=tuple(bundles), rain_bundle=rain, skipped_kinds=tuple(skipped))


def replay_ladder_bundle(
    bundle: LadderBundle,
    backend: IngestBackend,
    classifier_mode: ClassifierMode,
    app_environment: Mapping[str, str],
    config: LongRangeLadderGateConfig,
    work_directory: Path,
) -> BundleReplayResult:
    return replay_bundle_through_full_app(
        BundleReplayRequest(
            bundle_path=bundle.bundle_path,
            work_directory=work_directory / f"replay_{backend.value}_{bundle.kind_name}",
            backend=backend,
            classifier_mode=classifier_mode,
            app_environment=app_environment,
            pacing=ReplayPacing(speedup=config.replay_speedup),
            detection_wait_seconds=config.detection_wait_seconds,
            detection_settle_seconds=config.detection_settle_seconds,
            manifest_collection=ManifestCollection.LIVE_STREAM,
            wait_for_sidecar_to_reach_capture_end=backend is IngestBackend.RUST_SIDECAR,
        )
    )


def replay_observations(bundle: LadderBundle, result: BundleReplayResult) -> ReplayObservations:
    def to_bundle_seconds(replay_time_ns: int) -> float:
        return (result.bundle_time_ns(replay_time_ns) - bundle.bundle_start_ns) / NANOSECONDS_PER_SECOND

    if result.backend is IngestBackend.RUST_SIDECAR:
        return sidecar_observations(
            result.manifests,
            result.detections,
            to_bundle_seconds,
            minimum_localization_confidence=float(result.effective_settings["min_localization_confidence"]),
        )
    return direct_observations(result.upload_receipts, result.detections, list(bundle.node_positions_m), to_bundle_seconds)


def target_labels(config: LongRangeLadderGateConfig) -> frozenset[str]:
    return frozenset().union(*(SOURCE_KINDS_BY_NAME[name].accepted_labels for name in config.source_kind_names))


def score_ladder_replay(
    bundle: LadderBundle, result: BundleReplayResult, config: LongRangeLadderGateConfig
) -> tuple[list[EmissionScore], NoiseTailScore]:
    observations = replay_observations(bundle, result)
    labelled = labelled_event_ids(bundle, result.detections, result.packet_time_shift_ns, config.scoring)
    return (
        score_emissions(bundle, observations, labelled, config.scoring),
        score_noise_tail(bundle, observations, target_labels(config), config.scoring),
    )


def _replay_summary(bundle: LadderBundle, result: BundleReplayResult) -> dict[str, Any]:
    return {
        "kind": bundle.kind_name,
        "capture_seconds": bundle.capture_seconds,
        "uploads": len(result.upload_receipts),
        "all_uploads_received": all(receipt.fully_received for receipt in result.upload_receipts),
        "detections": len(result.detections),
        "manifests": len(result.manifests),
        "tracks": len(result.tracks),
        "sidecar_caught_up": result.sidecar_caught_up,
        "manifest_replay_gap_count": result.manifest_replay_gap_count,
        "replay_wall_seconds": result.replay_wall_seconds,
        "total_wall_seconds": result.total_wall_seconds,
    }


def run_gate_for_backend(
    backend: IngestBackend,
    classifier_mode: ClassifierMode,
    scenes: LadderScenes,
    config: LongRangeLadderGateConfig,
    work_directory: Path,
    *,
    run_label: str,
    environment_overrides: Mapping[str, str] | None = None,
) -> GateResult:
    """Replay, score and judge one backend (the scenes are rendered once per run)."""
    started = time.monotonic()
    overrides = dict(environment_overrides or {})
    app_environment = ladder_app_environment(overrides)
    scores: list[EmissionScore] = []
    tails: list[NoiseTailScore] = []
    replays: list[dict[str, Any]] = []
    effective_settings: dict[str, Any] = {}
    for bundle in scenes.ladder_bundles:
        result = replay_ladder_bundle(bundle, backend, classifier_mode, app_environment, config, work_directory)
        effective_settings = effective_settings or result.effective_settings
        bundle_scores, tail = score_ladder_replay(bundle, result, config)
        scores += bundle_scores
        tails.append(tail)
        replays.append(_replay_summary(bundle, result))
    rain_result = replay_ladder_bundle(scenes.rain_bundle, backend, classifier_mode, app_environment, config, work_directory)
    effective_settings = effective_settings or rain_result.effective_settings
    _, rain_tail = score_ladder_replay(scenes.rain_bundle, rain_result, config)
    replays.append(_replay_summary(scenes.rain_bundle, rain_result))
    ladder_seconds = time.monotonic() - started

    admission_started = time.monotonic()
    metrics = ladder_summary_metrics(scores, tails, rain_tail, config.scoring)
    metrics.update(
        offline_trigger_noise_metrics(backend, effective_settings_for(overrides), config.admission.noise_replay_seconds)
    )
    metrics.update(run_admission_cells(backend, overrides, config.admission, work_directory))
    admission_seconds = time.monotonic() - admission_started
    metrics["ladder_wall_seconds"] = ladder_seconds
    metrics["admission_wall_seconds"] = admission_seconds
    metrics["total_wall_seconds"] = time.monotonic() - started
    notes = None
    if scenes.skipped_kinds:
        notes = f"skipped kinds (assets absent): {', '.join(scenes.skipped_kinds)}"
    return build_gate_result(
        gate=GATE_NAME,
        scenario=config.scenario_name,
        backend=backend.value,
        classifier_mode=classifier_mode.value,
        metrics=metrics,
        criteria=gate_criteria(backend, config.criteria),
        effective_settings=effective_settings,
        run_label=run_label,
        notes=notes,
        extra={
            "cells": cell_table(scores),
            "emissions": [dataclasses.asdict(score) for score in scores],
            "noise_tails": [dataclasses.asdict(tail) for tail in [*tails, rain_tail]],
            "replays": replays,
            "environment_overrides": overrides,
            "gate_config": dataclasses.asdict(config),
            "skipped_kinds": list(scenes.skipped_kinds),
        },
    )


def _parse_environment_assignments(assignments: Sequence[str]) -> dict[str, str]:
    parsed = {}
    for assignment in assignments:
        name, separator, value = assignment.partition("=")
        if not separator or not name:
            raise argparse.ArgumentTypeError(f"--set-env expects KEY=VALUE, got {assignment!r}")
        parsed[name] = value
    return parsed


def _selected_backends(choice: str) -> list[IngestBackend]:
    if choice == BACKEND_CHOICE_BOTH:
        return [IngestBackend.RUST_SIDECAR, IngestBackend.PYTHON_DIRECT]
    return [IngestBackend(choice)]


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--backend", choices=[*(backend.value for backend in IngestBackend), BACKEND_CHOICE_BOTH], default=BACKEND_CHOICE_BOTH)
    parser.add_argument("--classifier", choices=[mode.value for mode in ClassifierMode], default=ClassifierMode.REAL.value)
    parser.add_argument("--run-label", default="latest")
    parser.add_argument("--quick", action="store_true", help="2 distances x 2 SNR steps, short rain scene, one admission step")
    parser.add_argument("--set-env", action="append", default=[], metavar="KEY=VALUE", help="app environment override (repeatable)")
    parser.add_argument("--work-directory", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--document-path", type=Path, default=DEFAULT_RESULTS_DOCUMENT)
    parser.add_argument("--no-document", action="store_true", help="write the JSON result but no markdown row")
    parser.add_argument(
        "--node-triangle-side-m",
        type=float,
        default=None,
        help="node triangle side (default 80 m); a km-spaced variant scores bearing-only fusion",
    )
    return parser


def _print_summary(result: GateResult, json_path: Path) -> None:
    print(f"[{GATE_NAME}] {result.backend} / {result.classifier_mode}: {'PASS' if result.passed else 'FAIL'} -> {json_path}")
    for outcome in result.outcomes:
        criterion = outcome.criterion
        print(f"  {criterion.name}: {outcome.observed} {criterion.comparison} {criterion.threshold} {'ok' if outcome.passed else 'FAIL'}")
    for row in result.extra["cells"]:
        print(
            f"  {row['kind']:8s} {row['distance_m']:6.0f} m {row['target_snr_db']:5.1f} dB: detected {row['detected_rate']:.2f} "
            f"localized {row['localized_rate']:.2f} bearing-ok {row['bearing_correct_rate']:.2f} cross-node {row['cross_node_solve_rate']:.2f} "
            f"clipped {row['clipped_rate']:.2f} labelled {row['labelled_rate']:.2f} bearing err {row['median_bearing_error_deg']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _argument_parser().parse_args(argv)
    classifier_mode = ClassifierMode(arguments.classifier)
    if classifier_mode is ClassifierMode.REAL and (reason := real_classifier_unavailable_reason()) is not None:
        print(f"[{GATE_NAME}] real classifiers unavailable: {reason}", file=sys.stderr)
        return 2
    config = quick_gate_config() if arguments.quick else LongRangeLadderGateConfig()
    if arguments.node_triangle_side_m is not None:
        config = node_spacing_variant_config(config, arguments.node_triangle_side_m)
    overrides = _parse_environment_assignments(arguments.set_env)
    with tempfile.TemporaryDirectory(prefix="long_range_ladder_") as temporary:
        work_directory = arguments.work_directory or Path(temporary)
        render_started = time.monotonic()
        scenes = render_ladder_scenes(config, work_directory)
        print(f"[{GATE_NAME}] rendered {len(scenes.ladder_bundles) + 1} bundles in {time.monotonic() - render_started:.0f} s")
        all_passed = True
        for backend in _selected_backends(arguments.backend):
            result = run_gate_for_backend(
                backend, classifier_mode, scenes, config, work_directory, run_label=arguments.run_label, environment_overrides=overrides
            )
            json_path = write_gate_result(result, arguments.results_root)
            if not arguments.no_document:
                record_gate_result_row(result, json_path, arguments.document_path)
            _print_summary(result, json_path)
            all_passed = all_passed and result.passed
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
