"""Source-level ladder: calls at published source levels on two node layouts,
replayed through either ingest path. Reported, never enforced: the process
exits non-zero only when a run is incomplete.

Run from the repository root::

    python -m minimappr.sim.long_range_ladder_levels_run --backend both --classifier real \
        [--kinds impulse vehicle] [--layouts triangle_80m] [--render-only]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from minimappr.sim.long_range_ladder_app_environment import ladder_app_environment
from minimappr.sim.long_range_ladder_config import SOURCE_KINDS_BY_NAME, LongRangeLadderGateConfig
from minimappr.sim.long_range_ladder_gate import (
    BACKEND_CHOICE_BOTH,
    replay_ladder_bundle,
    replay_observations,
)
from minimappr.sim.long_range_ladder_levels_config import LevelLadderConfig, LevelLadderLayout, LevelLadderSource
from minimappr.sim.long_range_ladder_levels_scenes import render_level_ladder_bundle
from minimappr.sim.long_range_ladder_levels_scoring import EmissionConditions, emission_conditions, judge_emission
from minimappr.sim.long_range_ladder_scenes import LadderBundle
from minimappr.sim.long_range_ladder_scoring import labelled_event_ids, score_emissions, score_noise_tail
from minimappr.sim.use_case_classifier_mode import ClassifierMode, real_classifier_unavailable_reason
from minimappr.sim.use_case_gate_results import DEFAULT_RESULTS_ROOT
from minimappr.sim.use_case_replay_bridge import IngestBackend

GATE_NAME = "long_range_ladder_levels"


@dataclasses.dataclass(frozen=True)
class LevelLadderScene:
    layout: LevelLadderLayout
    source: LevelLadderSource
    bundle: LadderBundle
    conditions: dict[str, EmissionConditions]


def render_level_ladder_scenes(
    config: LevelLadderConfig, gate_config: LongRangeLadderGateConfig, work_directory: Path
) -> list[LevelLadderScene]:
    scenes = []
    for layout in config.layouts:
        for source in config.sources:
            if not (source.loud or layout.quiet_kinds):
                continue
            bundle = render_level_ladder_bundle(
                source,
                layout,
                config,
                gate_config.sources,
                work_directory,
                gate_config.scoring.noise_tail_exclusion_seconds,
            )
            conditions = emission_conditions(bundle, config, gate_config.scoring)
            scenes.append(LevelLadderScene(layout, source, bundle, conditions))
    return scenes


def _scene_rows(scene: LevelLadderScene, result, gate_config: LongRangeLadderGateConfig) -> tuple[list[dict], dict]:
    scoring = gate_config.scoring
    observations = replay_observations(scene.bundle, result)
    labelled = labelled_event_ids(scene.bundle, result.detections, result.packet_time_shift_ns, scoring)
    scores = score_emissions(scene.bundle, observations, labelled, scoring)
    rows = []
    for emission, score in zip(scene.bundle.emissions, scores):
        conditions = scene.conditions[emission.event_id]
        verdict = judge_emission(scene.bundle, emission, conditions, observations, scoring)
        rows.append(
            {
                "layout": scene.layout.name,
                "kind": emission.kind_name,
                "individual_id": emission.individual_id,
                "distance_m": emission.distance_m,
                "source_level_db_spl_at_1m": emission.source_level_db_spl_at_1m,
                "loud": scene.source.loud,
                "detected": score.detected,
                "localized": score.localized,
                "labelled": score.labelled,
                **dataclasses.asdict(conditions),
                **dataclasses.asdict(verdict),
                "rule_passed": verdict.rule_passed if scene.source.loud else None,
            }
        )
    labels = SOURCE_KINDS_BY_NAME[scene.source.kind_name].accepted_labels
    tail = dataclasses.asdict(score_noise_tail(scene.bundle, observations, labels, scoring))
    return rows, {"layout": scene.layout.name, **tail}


def run_level_ladder_for_backend(
    backend: IngestBackend,
    classifier_mode: ClassifierMode,
    scenes: Sequence[LevelLadderScene],
    config: LevelLadderConfig,
    gate_config: LongRangeLadderGateConfig,
    work_directory: Path,
    *,
    run_label: str,
) -> dict[str, Any]:
    """A plain report: these scores have no criteria, so they are not a gate result."""
    app_environment = ladder_app_environment()
    rows: list[dict] = []
    tails: list[dict] = []
    replays: list[dict[str, Any]] = []
    effective_settings: dict[str, Any] = {}
    started = time.monotonic()
    for scene in scenes:
        result = replay_ladder_bundle(
            scene.bundle, backend, classifier_mode, app_environment, gate_config, work_directory / scene.layout.name
        )
        effective_settings = effective_settings or result.effective_settings
        scene_rows, tail = _scene_rows(scene, result, gate_config)
        rows += scene_rows
        tails.append(tail)
        replays.append(
            {
                "layout": scene.layout.name,
                "kind": scene.source.kind_name,
                "capture_seconds": scene.bundle.capture_seconds,
                "total_wall_seconds": result.total_wall_seconds,
                "replay_wall_seconds": result.replay_wall_seconds,
                "all_uploads_received": all(receipt.fully_received for receipt in result.upload_receipts),
                "sidecar_caught_up": result.sidecar_caught_up,
            }
        )
    loud_rows = [row for row in rows if row["loud"]]
    return {
        "gate": GATE_NAME,
        "scenario": config.scenario_name,
        "backend": backend.value,
        "classifier_mode": classifier_mode.value,
        "run_label": run_label,
        "enforced": False,
        "metrics": {
            "emissions": len(rows),
            "loud_rule_passed": sum(row["rule_passed"] for row in loud_rows),
            "loud_emissions": len(loud_rows),
            "total_wall_seconds": time.monotonic() - started,
        },
        "effective_settings": effective_settings,
        "emissions": rows,
        "noise_tails": tails,
        "replays": replays,
        "sources": [dataclasses.asdict(source) for source in config.sources],
    }


def write_report(report: dict[str, Any], results_root: Path) -> Path:
    path = results_root / GATE_NAME / f"{report['run_label']}_{report['backend']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def format_rows(rows: Sequence[dict]) -> list[str]:
    lines = []
    for row in rows:
        snr = "/".join(f"{node['in_band_snr_db']:.0f}" for node in row["reception_by_node"].values())
        clipped = "/".join(f"{node['clipped_sample_fraction']:.2%}" for node in row["reception_by_node"].values())
        line = (
            f"  {row['layout']:13s} {row['individual_id']:22s} SNR {snr:>11s} dB  clipped {clipped}  "
            f"oracle {row['guaranteed_class']}"
        )
        if "detected" in row:
            rule = {True: "pass", False: "FAIL", None: "-"}[row["rule_passed"]]
            line += (
                f"  detected {int(row['detected'])} localized {int(row['localized'])} "
                f"bearing {_rounded(row['best_bearing_error_deg'])} range {_rounded(row['best_range_claim_error_m'])} "
                f"labelled {int(row['labelled'])} rule {rule}"
            )
        lines.append(line)
    return lines


def _rounded(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _print_conditions(scenes: Sequence[LevelLadderScene]) -> None:
    for scene in scenes:
        rows = [
            {
                "layout": scene.layout.name,
                "individual_id": emission.individual_id,
                **dataclasses.asdict(scene.conditions[emission.event_id]),
            }
            for emission in scene.bundle.emissions
        ]
        level_db = scene.bundle.emissions[0].source_level_db_spl_at_1m
        print(
            f"[{GATE_NAME}] {scene.source.kind_name} {scene.layout.name}: {level_db:.1f} dB SPL at 1 m, "
            f"{scene.bundle.capture_seconds:.0f} s of audio"
        )
        print("\n".join(format_rows(rows)))


def _argument_parser() -> argparse.ArgumentParser:
    config = LevelLadderConfig()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--backend", choices=[*(backend.value for backend in IngestBackend), BACKEND_CHOICE_BOTH], default=BACKEND_CHOICE_BOTH
    )
    parser.add_argument("--classifier", choices=[mode.value for mode in ClassifierMode], default=ClassifierMode.REAL.value)
    parser.add_argument("--run-label", default="latest")
    kinds = [source.kind_name for source in config.sources]
    layouts = [layout.name for layout in config.layouts]
    parser.add_argument("--kinds", nargs="+", choices=kinds, default=kinds)
    parser.add_argument("--layouts", nargs="+", choices=layouts, default=layouts)
    parser.add_argument("--render-only", action="store_true", help="scenes, SNR, clipping and oracle; no replay")
    parser.add_argument("--work-directory", type=Path, default=None)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _argument_parser().parse_args(argv)
    classifier_mode = ClassifierMode(arguments.classifier)
    if not arguments.render_only and classifier_mode is ClassifierMode.REAL:
        if (reason := real_classifier_unavailable_reason()) is not None:
            print(f"[{GATE_NAME}] real classifiers unavailable: {reason}", file=sys.stderr)
            return 2
    defaults = LevelLadderConfig()
    config = dataclasses.replace(
        defaults,
        sources=tuple(source for source in defaults.sources if source.kind_name in arguments.kinds),
        layouts=tuple(layout for layout in defaults.layouts if layout.name in arguments.layouts),
    )
    gate_config = LongRangeLadderGateConfig()
    with tempfile.TemporaryDirectory(prefix="long_range_ladder_levels_") as temporary:
        work_directory = arguments.work_directory or Path(temporary)
        started = time.monotonic()
        scenes = render_level_ladder_scenes(config, gate_config, work_directory)
        print(f"[{GATE_NAME}] rendered {len(scenes)} bundles in {time.monotonic() - started:.0f} s")
        if arguments.render_only:
            _print_conditions(scenes)
            return 0
        backends = (
            [IngestBackend.RUST_SIDECAR, IngestBackend.PYTHON_DIRECT]
            if arguments.backend == BACKEND_CHOICE_BOTH
            else [IngestBackend(arguments.backend)]
        )
        complete = True
        for backend in backends:
            report = run_level_ladder_for_backend(
                backend, classifier_mode, scenes, config, gate_config, work_directory, run_label=arguments.run_label
            )
            json_path = write_report(report, arguments.results_root)
            print(f"[{GATE_NAME}] {backend.value}: {report['metrics']} -> {json_path}")
            print("\n".join(format_rows(report["emissions"])))
            for replay in report["replays"]:
                print(f"  replay {replay}")
                complete = complete and replay["all_uploads_received"]
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())
