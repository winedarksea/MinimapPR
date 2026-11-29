#!/usr/bin/env python3
"""M10: one measured go/no-go spike for neural source separation. Nothing here ships.

Compares, per scene and scored source, in-band (2-8 kHz) and full-band SI-SDR / SIR from
``minimappr.sim.separation`` for:

- ``lcmv_multi_source_extractor`` (R4, true trajectories; the beamformer to beat),
- ``delay_and_sum_true_direction`` and ``passthrough_reference_mic`` (context rows),
- each neural model on the reference-mic mixture (``<model>@mixture_hungarian``, and for the
  8-output MixIT ``@mixture_group_sum``), and on each LCMV stem (``<model>@after_lcmv``).

Neural output-to-source assignment is an oracle (see ``neural_separation_assignment``): optimistic.

Scenes: the renderable M5 bird scenes plus two generated open-air two-talker speech scenes. The go
verdict is evaluated per model on its own domain (MixIT on birds, Conv-TasNet on speech) and also
reported across both. The neural frameworks run in subprocess workers
(``neural_separation_models.py``): TensorFlow from the ``minimappr`` env, PyTorch from a scratch
venv (``--torch-python``), so nothing is installed into the shared env.

    MINIMAPPR_SIM_BINARY=... python scripts/spikes/neural_separation_spike.py \
        --models-dir <scratch>/models --torch-python <scratch>/venv/bin/python \
        --work-dir <scratch>/work --json bench_results/neural_separation_spike.json
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SPIKE_DIRECTORY = Path(__file__).resolve().parent
REPOSITORY_ROOT = SPIKE_DIRECTORY.parents[1]
for path in (str(REPOSITORY_ROOT), str(SPIKE_DIRECTORY)):
    if path not in sys.path:
        sys.path.insert(0, path)

from minimappr.sim.separation.oracle_reference_separators import BUILT_IN_SEPARATORS  # noqa: E402
from minimappr.sim.separation.separation_gate_config import DEFAULT_SEPARATION_GATE_CONFIG  # noqa: E402
from minimappr.sim.separation.separation_metrics import BandLimitConfig  # noqa: E402
from minimappr.sim.separation.separation_report import evaluate_source_estimates  # noqa: E402
from minimappr.sim.separation.separation_scene_rendering import (  # noqa: E402
    load_rendered_scene,
    render_scene_bundle,
    resolve_sim_binary,
)
from neural_separation_assignment import (  # noqa: E402
    best_single_output,
    go_verdict,
    hungarian_assignment,
    oracle_group_sum_assignment,
)
from neural_separation_models import MODEL_SPECS  # noqa: E402
from neural_separation_scenes import bird_scenes, lcmv_reference_aligned_separator, speech_scenes  # noqa: E402

BEAMFORMER_NAME = "lcmv_multi_source_extractor"
CONTEXT_SEPARATORS = ("passthrough_reference_mic", "delay_and_sum_true_direction")
SCORED_BAND = BandLimitConfig(2000.0, 8000.0)
MODEL_DOMAINS = {"bird_mixit_4": "bird", "bird_mixit_8": "bird", "convtasnet_libri2mix_16k": "speech"}
GROUP_SUM_MIN_OUTPUTS = 4  # group-sum credit only makes sense when a model over-separates
MIXTURE_KEY_SUFFIX = "|mixture"
DEFAULT_MINIMAPPR_PYTHON = Path(sys.executable)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--torch-python", type=Path, required=True, help="scratch venv python with torch + asteroid")
    parser.add_argument("--tensorflow-python", type=Path, default=DEFAULT_MINIMAPPR_PYTHON)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="*", default=list(MODEL_SPECS))
    parser.add_argument("--scenes", nargs="*", default=None, help="scene ids (default: all bird + speech scenes)")
    parser.add_argument("--skip-onnx", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    return parser.parse_args()


def worker_python(model_name: str, arguments: argparse.Namespace) -> Path:
    return arguments.tensorflow_python if MODEL_SPECS[model_name].framework == "tensorflow" else arguments.torch_python


def run_worker(model_name: str, command: list[str], arguments: argparse.Namespace) -> dict:
    """Run the framework worker isolated (-I: no cwd/PYTHONPATH imports); its last stdout line is JSON."""
    completed = subprocess.run(
        [str(worker_python(model_name, arguments)), "-I", str(SPIKE_DIRECTORY / "neural_separation_models.py"), *command,
         "--model", model_name, "--models-dir", str(arguments.models_dir)],
        capture_output=True, text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"{model_name} worker failed ({completed.returncode}): {completed.stderr[-2000:]}")
    return json.loads(completed.stdout.strip().splitlines()[-1])


def load_scenes(arguments: argparse.Namespace) -> list:
    reference_channel = DEFAULT_SEPARATION_GATE_CONFIG.evaluation.reference_channel
    scenes = bird_scenes() + speech_scenes(arguments.work_dir / "speech_scenarios")
    if arguments.scenes:
        scenes = [scene for scene in scenes if scene.scene_id in set(arguments.scenes)]
    sim_binary = resolve_sim_binary()
    timeout = DEFAULT_SEPARATION_GATE_CONFIG.evaluation.render_timeout_seconds
    return [
        load_rendered_scene(render_scene_bundle(scene, arguments.work_dir / "scene_cache", sim_binary, timeout), scene, reference_channel)
        for scene in scenes
    ]


def reference_stems(rendered) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """(scored source stems, every stem incl. unscored sources and background) at the reference mic."""
    truth = rendered.ground_truth
    bundle, channel = truth.stem_bundle, truth.reference_channel
    every = {source_id: bundle.source_stem(truth.node_id, source_id)[channel] for source_id in bundle.node_source_ids(truth.node_id)}
    residual = bundle.residual_stem(truth.node_id)
    if residual is not None:
        every[bundle.layout.background_noise_stem_id] = residual[channel]
    return {source_id: every[source_id] for source_id in truth.scored_source_ids}, every


def neural_estimates(
    rendered_scenes, beamformer_estimates: dict, models: list[str], arguments: argparse.Namespace, timings: dict
) -> dict[tuple[str, str], tuple[dict[str, np.ndarray], list[str]]]:
    """{(scene_id, separator_name): (estimates, assignment notes)} for every model x mode."""
    inputs = {}
    for rendered in rendered_scenes:
        scene_id = rendered.scene.scene_id
        inputs[scene_id + MIXTURE_KEY_SUFFIX] = rendered.mixture[rendered.ground_truth.reference_channel].astype(np.float32)
        for source_id, stem in beamformer_estimates[scene_id].items():
            inputs[f"{scene_id}|lcmv|{source_id}"] = stem.astype(np.float32)
    input_path = arguments.work_dir / "neural_inputs.npz"
    np.savez(input_path, **inputs)
    metric = DEFAULT_SEPARATION_GATE_CONFIG.evaluation.metric_config.with_band(SCORED_BAND)
    results = {}
    for model_name in models:
        output_path = arguments.work_dir / f"neural_outputs_{model_name}.npz"
        timings[model_name] = run_worker(
            model_name, ["separate", "--input", str(input_path), "--output", str(output_path),
                         "--capture-rate-hz", str(rendered_scenes[0].ground_truth.sample_rate_hz)], arguments,
        )
        outputs = dict(np.load(output_path))
        for rendered in rendered_scenes:
            truth, scene_id = rendered.ground_truth, rendered.scene.scene_id
            scored, every = reference_stems(rendered)
            mixture_outputs = outputs[scene_id + MIXTURE_KEY_SUFFIX]
            hungarian = hungarian_assignment(mixture_outputs, truth.scored_source_ids, scored, metric, truth.sample_rate_hz)
            results[(scene_id, f"{model_name}@mixture_hungarian")] = (hungarian.estimates, hungarian.notes)
            if mixture_outputs.shape[0] >= GROUP_SUM_MIN_OUTPUTS:
                grouped = oracle_group_sum_assignment(mixture_outputs, truth.scored_source_ids, every, metric, truth.sample_rate_hz)
                results[(scene_id, f"{model_name}@mixture_group_sum")] = (grouped.estimates, grouped.notes)
            after = {}
            for source_id in truth.scored_source_ids:
                after[source_id], _ = best_single_output(outputs[f"{scene_id}|lcmv|{source_id}"], scored[source_id], metric, truth.sample_rate_hz)
            results[(scene_id, f"{model_name}@after_lcmv")] = (after, [])
    return results


def score_rows(rendered, separator_name: str, estimates: dict[str, np.ndarray]) -> list[dict]:
    evaluation = DEFAULT_SEPARATION_GATE_CONFIG.evaluation
    rows = []
    for band in evaluation.metric_bands:
        report = evaluate_source_estimates(
            rendered.stem_bundle, rendered.scene.node_id, estimates, rendered.scene.scene_id, separator_name,
            reference_channel=evaluation.reference_channel, metric_config=evaluation.metric_config.with_band(band),
            count_residual_as_interference=evaluation.count_background_noise_as_interference,
        )
        rows += [
            {"scene_id": r.scene_id, "separator": separator_name, "source_id": r.source_id, "band": r.band_label,
             "si_sdr_db": r.si_sdr_db, "sir_db": r.sir_db, "sar_db": r.sar_db, "undefined": r.undefined_reason}
            for r in report.results
        ]
    return rows


def format_table(rows: list[dict], separators: list[str]) -> str:
    """One line per (scene, source): SI-SDR / SIR in the scored band for every separator."""
    band = SCORED_BAND.label
    by_key = {(row["scene_id"], row["source_id"], row["separator"]): row for row in rows if row["band"] == band}
    pairs = sorted({(row["scene_id"], row["source_id"]) for row in rows}, key=lambda pair: (pair[0].startswith("spike"), pair))
    header = ["scene", "source", *separators]
    lines = [f"SI-SDR / SIR (dB), {band}", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for scene_id, source_id in pairs:
        cells = []
        for name in separators:
            row = by_key.get((scene_id, source_id, name))
            cells.append("-" if row is None else f"{row['si_sdr_db']:.1f} / {row['sir_db']:.1f}")
        lines.append("| " + " | ".join([scene_id, source_id, *cells]) + " |")
    return "\n".join(lines)


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(item) for item in value]
    return value


def main() -> int:
    arguments = parse_arguments()
    arguments.work_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rendered_scenes = load_scenes(arguments)
    rows, notes, beamformer_estimates, timings = [], {}, {}, {}
    lcmv_seconds = audio_seconds = 0.0
    for rendered in rendered_scenes:
        scene_id = rendered.scene.scene_id
        lcmv_started = time.perf_counter()
        beamformer_estimates[scene_id], notes[f"{scene_id}|{BEAMFORMER_NAME}"] = lcmv_reference_aligned_separator(
            rendered.mixture, rendered.ground_truth
        )
        lcmv_seconds += time.perf_counter() - lcmv_started
        audio_seconds += rendered.mixture.shape[-1] / rendered.ground_truth.sample_rate_hz
        rows += score_rows(rendered, BEAMFORMER_NAME, beamformer_estimates[scene_id])
        for name in CONTEXT_SEPARATORS:
            rows += score_rows(rendered, name, BUILT_IN_SEPARATORS[name](rendered.mixture, rendered.ground_truth))
    timings[BEAMFORMER_NAME] = {"inference_seconds": lcmv_seconds, "audio_seconds": audio_seconds,
                                "real_time_factor": lcmv_seconds / audio_seconds}
    rendered_by_id = {rendered.scene.scene_id: rendered for rendered in rendered_scenes}
    for (scene_id, name), (estimates, assignment_notes) in neural_estimates(
        rendered_scenes, beamformer_estimates, arguments.models, arguments, timings
    ).items():
        rows += score_rows(rendered_by_id[scene_id], name, estimates)
        if assignment_notes:
            notes[f"{scene_id}|{name}"] = assignment_notes
    onnx = {} if arguments.skip_onnx else {
        model: run_worker(model, ["export-onnx", "--output", str(arguments.work_dir / f"{model}.onnx")], arguments)
        for model in arguments.models
    }
    neural_names = sorted({row["separator"] for row in rows if "@" in row["separator"]})
    band_rows = [row for row in rows if row["band"] == SCORED_BAND.label]
    si_sdr = {(row["scene_id"], row["source_id"], row["separator"]): row["si_sdr_db"] for row in band_rows}
    lcmv = {(scene, source): value for (scene, source, name), value in si_sdr.items() if name == BEAMFORMER_NAME}
    verdicts = []
    for name in neural_names:
        model = name.split("@")[0]
        onnx_ok = bool(onnx.get(model, {}).get("onnxruntime_ok", False))
        neural = {(scene, source): value for (scene, source, separator), value in si_sdr.items() if separator == name}
        domain_scenes = [s for s in rendered_by_id if s.startswith("spike") == (MODEL_DOMAINS[model] == "speech")]
        for scope, scene_ids in (("own_domain", domain_scenes), ("all_scenes", list(rendered_by_id))):
            scoped = {key: value for key, value in neural.items() if key[0] in scene_ids}
            if scoped:
                verdicts.append((scope, go_verdict(name, scoped, lcmv, scene_ids, onnx_ok)))
    separators = [BEAMFORMER_NAME, *CONTEXT_SEPARATORS, *neural_names]
    print(format_table(rows, separators))
    print("\nper-scene median SI-SDR gain over LCMV (2-8 kHz):")
    for scope, verdict in verdicts:
        gains = ", ".join(f"{gain.scene_id}={gain.median_gain_db:+.1f}" for gain in verdict.scene_gains)
        print(f"[{scope}] {verdict.summary()}\n    {gains}")
    print("\ntimings:", json.dumps(timings, indent=1))
    print("onnx:", json.dumps(onnx, indent=1))
    print(f"spike took {time.perf_counter() - started:.0f} s")
    if arguments.json:
        payload = {
            "rows": rows, "notes": notes, "timings": timings, "onnx": onnx,
            "verdicts": [
                {"scope": scope, "separator": v.separator_name, "go": v.go, "scenes_meeting_gain": v.scenes_meeting_gain,
                 "scene_count": len(v.scene_gains), "worst_scene_gain_db": v.worst_scene_gain_db, "onnx_ok": v.onnx_export_ok,
                 "scene_median_gain_db": {g.scene_id: g.median_gain_db for g in v.scene_gains}}
                for scope, v in verdicts
            ],
        }
        arguments.json.parent.mkdir(parents=True, exist_ok=True)
        arguments.json.write_text(json.dumps(json_safe(payload), indent=1, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
