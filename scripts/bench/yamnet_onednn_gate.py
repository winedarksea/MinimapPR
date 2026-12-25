#!/usr/bin/env python3
"""Compare YAMNet with TensorFlow's oneDNN option on, off, and on with fixed clip lengths.

Measures generated code, scores, wall time and CPU time. The best setting
depends on the processor, so rerun this on the target machine while it is quiet.
Variants alternate in fresh processes, because TensorFlow reads the option only
while loading. The gate judges ``off``; ``fixed`` is a comparison only.

    python scripts/bench/yamnet_clip_length_weights.py live.db > weights.json
    python scripts/bench/yamnet_onednn_gate.py --clip-weights weights.json --output gate.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Semaphore

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

ONEDNN_OPTION = "TF_ENABLE_ONEDNN_OPTS"
ONEDNN_VALUE_BY_VARIANT = {"on": "1", "off": "0", "fixed": "1"}
BASELINE_VARIANT = "on"
SAMPLE_RATE_HZ = 16_000
# YAMNet pads a clip to 0.975 s plus whole 0.48 s hops, and scores one patch per hop.
FIRST_PATCH_SAMPLES = 15_600
PATCH_HOP_SAMPLES = 7_680
SHORT_PATCH_COUNTS = tuple(range(1, 33))
THIRTY_SECONDS_PATCHES = 62
SIXTY_SECONDS_PATCHES = 124
PATCH_COUNTS = (*SHORT_PATCH_COUNTS, THIRTY_SECONDS_PATCHES, SIXTY_SECONDS_PATCHES)
# "fixed" pads to the next of these: about 3, 15, 30 and 60 s.
FIXED_PATCH_COUNTS = (6, 30, THIRTY_SECONDS_PATCHES, SIXTY_SECONDS_PATCHES)
# The server's clips are almost all 30 s, so that length needs the best estimate.
EXTRA_THIRTY_SECOND_REPEATS = 3
# The server's to_thread pool; oneDNN keeps generated code per thread.
CALLER_THREADS = 20
CONCURRENT_CLASSIFICATIONS = 2
MAX_EXECUTABLE_GROWTH_BYTES = 16 * 1024 * 1024
# Rounding differs between the two kernel sets by about 1e-6. Thresholds and
# displayed scores use two or three decimals, so 1e-4 cannot move a decision
# that was not already a coin toss, yet still catches a real change in the maths.
MAX_POOLED_SCORE_DIFFERENCE = 1e-4
MAX_TIME_RATIO = 1.10
BOOTSTRAP_RESAMPLES = 4000


def patches_for_samples(sample_count: int) -> int:
    return 1 + max(0, -(-(sample_count - FIRST_PATCH_SAMPLES) // PATCH_HOP_SAMPLES))


def samples_for_patches(patch_count: int) -> int:
    return FIRST_PATCH_SAMPLES + (patch_count - 1) * PATCH_HOP_SAMPLES


def pad_to_fixed_lengths(model):
    """Zero-pad after conditioning and drop the patches the clip alone would not have.

    YAMNet scores each patch from its own samples and pads with zeros itself,
    so the kept patches see exactly what they see without the padding.
    """

    def padded_model(waveform: np.ndarray):
        patch_count = patches_for_samples(waveform.size)
        fixed_count = next((count for count in FIXED_PATCH_COUNTS if count >= patch_count), None)
        if fixed_count is None:
            return model(waveform)
        padded = np.zeros(samples_for_patches(fixed_count), dtype=np.float32)
        padded[: waveform.size] = waveform
        scores, embeddings, spectrogram = model(padded)
        return scores[:patch_count], embeddings[:patch_count], spectrogram

    return padded_model


def build_clips() -> list[np.ndarray]:
    """Loud, faint, tonal and near-silent clips, one per patch count, most ending inside a patch."""
    random = np.random.default_rng(1)
    clips = []
    for index, patch_count in enumerate(PATCH_COUNTS):
        sample_count = samples_for_patches(patch_count) - int(random.integers(0, PATCH_HOP_SAMPLES - 1))
        times = np.arange(sample_count) / SAMPLE_RATE_HZ
        noise = random.normal(0.0, 1.0, times.size)
        chirps = np.sin(2 * np.pi * (3000 * times + 200 * np.sin(2 * np.pi * 7 * times))) * (np.sin(2 * np.pi * times) > 0.3)
        clip = (
            0.1 * chirps + 0.002 * noise,
            0.0005 * chirps + 0.0003 * noise,
            0.05 * np.sin(2 * np.pi * 110 * times) + 0.002 * noise,
            0.02 * noise,
            1e-5 * noise,
        )[index % 5]
        clips.append(clip.astype(np.float32))
    return clips


def load_classifier(variant: str):
    from minimappr.classifiers.yamnet import YAMNetClassifier

    classifier = YAMNetClassifier(min_confidence=0.0)
    if variant == "fixed":
        classifier._model = pad_to_fixed_lengths(classifier._model)
    return classifier


def run_timing_child(variant: str, output_path: Path, rounds: int) -> None:
    classifier = load_classifier(variant)
    clips = build_clips()
    model, frame_scores = classifier._model, []

    def recording_model(waveform: np.ndarray):
        outputs = model(waveform)
        frame_scores.append(outputs[0].numpy())
        return outputs

    def classify_timed(clip: np.ndarray) -> tuple[float, float]:
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        classifier.classify(clip, SAMPLE_RATE_HZ)
        return time.perf_counter() - wall_start, time.process_time() - cpu_start

    classifier._model = recording_model
    for clip in clips:  # also warms every length up
        classifier.classify(clip, SAMPLE_RATE_HZ)
    classifier._model = model
    thirty_seconds_clip = clips[PATCH_COUNTS.index(THIRTY_SECONDS_PATCHES)]
    repeats, thirty_seconds_repeats = [], []
    for _ in range(rounds):
        repeats.append([classify_timed(clip) for clip in clips])
        thirty_seconds_repeats += [classify_timed(thirty_seconds_clip) for _ in range(EXTRA_THIRTY_SECOND_REPEATS)]
    timings = np.median(np.array(repeats), axis=0)
    timings[PATCH_COUNTS.index(THIRTY_SECONDS_PATCHES)] = np.median(np.array(thirty_seconds_repeats), axis=0)
    assert [scores.shape[0] for scores in frame_scores] == list(PATCH_COUNTS)
    np.savez(
        output_path,
        timings=timings,
        pooled_scores=np.stack([scores.mean(axis=0) for scores in frame_scores]),
        frame_scores=np.concatenate(frame_scores),
    )


def run_memory_child(variant: str, output_path: Path) -> None:
    """Every caller thread sees every length, as the server's threads eventually do."""
    from minimappr.core.process_memory import read_process_memory

    classifier = load_classifier(variant)
    clips = build_clips()
    before = read_process_memory()["anonymous_executable_mapped_bytes"]
    all_threads_running, running = Barrier(CALLER_THREADS), Semaphore(CONCURRENT_CLASSIFICATIONS)

    def classify_all(_: int) -> None:
        all_threads_running.wait()  # otherwise a free thread would take another's turn
        for clip in clips:
            with running:
                classifier.classify(clip, SAMPLE_RATE_HZ)

    with ThreadPoolExecutor(CALLER_THREADS) as pool:
        list(pool.map(classify_all, range(CALLER_THREADS)))
    memory = read_process_memory()
    np.savez(
        output_path,
        executable_growth=memory["anonymous_executable_mapped_bytes"] - before,
        resident=memory["resident_bytes"],
    )


def ratio_with_interval(variant: np.ndarray, baseline: np.ndarray) -> dict[str, float]:
    """Median ratio over run pairs with a 95 % bootstrap interval."""
    ratios = variant / baseline
    random = np.random.default_rng(0)
    medians = np.median(random.choice(ratios, (BOOTSTRAP_RESAMPLES, ratios.size)), axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return {"ratio": round(float(np.median(ratios)), 3), "low": round(float(low), 3), "high": round(float(high), 3)}


def weights_per_measured_length(clip_weights: dict[str, float]) -> np.ndarray:
    """Give each real clip length to the nearest measured one, as shares of all clips."""
    weights = np.zeros(len(PATCH_COUNTS))
    for patch_count, clip_count in clip_weights.items():
        weights[int(np.argmin(np.abs(np.array(PATCH_COUNTS) - int(patch_count))))] += clip_count
    return weights / weights.sum()


def compare_times(timings: dict[str, np.ndarray], variant: str, weights: np.ndarray | None) -> dict[str, object]:
    """Ratios to oneDNN on. ``timings`` is runs x lengths x (wall, cpu) seconds."""
    short = np.array([count in SHORT_PATCH_COUNTS for count in PATCH_COUNTS], dtype=float)
    mixes = {
        "1_to_16s": short,
        "30s": np.array([count == THIRTY_SECONDS_PATCHES for count in PATCH_COUNTS], dtype=float),
        "60s": np.array([count == SIXTY_SECONDS_PATCHES for count in PATCH_COUNTS], dtype=float),
    }
    if weights is not None:
        mixes["real_clip_mix"] = weights
    comparison: dict[str, object] = {}
    for column, kind in enumerate(("wall", "cpu")):
        for name, mix in mixes.items():
            seconds = {key: timings[key][:, :, column] @ mix for key in (variant, BASELINE_VARIANT)}
            comparison[f"{kind}_{name}"] = {
                **ratio_with_interval(seconds[variant], seconds[BASELINE_VARIANT]),
                "seconds_per_mix": round(float(np.median(seconds[variant])), 4),
                "baseline_seconds_per_mix": round(float(np.median(seconds[BASELINE_VARIANT])), 4),
            }
    return comparison


def judge(summary: dict[str, dict]) -> dict[str, bool]:
    """The gate for oneDNN off. Real clip lengths decide the time limits when they are known."""
    off = summary["off"]
    names = [name for name in off["time_ratio_to_on"] if name.endswith("real_clip_mix")] or list(off["time_ratio_to_on"])

    def within_limit(kind: str) -> bool:
        return all(off["time_ratio_to_on"][name]["high"] <= MAX_TIME_RATIO for name in names if name.startswith(kind))

    return {
        "memory_flat": off["executable_growth_bytes"] < MAX_EXECUTABLE_GROWTH_BYTES,
        "scores_match": off["max_pooled_score_difference"] < MAX_POOLED_SCORE_DIFFERENCE,
        "wall_time": within_limit("wall"),
        "cpu_time": within_limit("cpu"),
    }


def run_variants(pairs: int, rounds: int, weights: np.ndarray | None) -> dict[str, dict]:
    variants = list(ONEDNN_VALUE_BY_VARIANT)
    timing_runs: dict[str, list[dict[str, np.ndarray]]] = {variant: [] for variant in variants}
    memory_runs: dict[str, dict[str, np.ndarray]] = {}
    with tempfile.TemporaryDirectory(prefix="yamnet-onednn-") as work_directory:

        def run_child(mode: str, variant: str) -> dict[str, np.ndarray]:
            output_path = Path(work_directory) / "child.npz"
            command = [sys.executable, __file__, "--child", mode, variant, str(output_path), "--rounds", str(rounds)]
            environment = {**os.environ, ONEDNN_OPTION: ONEDNN_VALUE_BY_VARIANT[variant]}
            completed = subprocess.run(command, env=environment, capture_output=True, text=True)
            if completed.returncode != 0:
                raise RuntimeError(f"{mode} run of {variant} failed:\n{completed.stderr[-3000:]}")
            with np.load(output_path) as arrays:
                return {name: arrays[name] for name in arrays.files}

        for pair_index in range(pairs):
            # Rotate and reverse, so no variant keeps one place in the order.
            order = variants[pair_index % 3 :] + variants[: pair_index % 3]
            for variant in order if pair_index % 2 == 0 else reversed(order):
                timing_runs[variant].append(run_child("timing", variant))
        for variant in variants:
            memory_runs[variant] = run_child("memory", variant)

    timings = {variant: np.stack([run["timings"] for run in runs]) for variant, runs in timing_runs.items()}
    baseline = timing_runs[BASELINE_VARIANT][0]
    summary: dict[str, dict] = {}
    for variant in variants:
        scores = timing_runs[variant][0]
        summary[variant] = {
            "executable_growth_bytes": int(memory_runs[variant]["executable_growth"]),
            "resident_bytes": int(memory_runs[variant]["resident"]),
            "max_pooled_score_difference": float(np.abs(scores["pooled_scores"] - baseline["pooled_scores"]).max()),
            "max_frame_score_difference": float(np.abs(scores["frame_scores"] - baseline["frame_scores"]).max()),
            "same_top_class": bool(
                (scores["pooled_scores"].argmax(axis=1) == baseline["pooled_scores"].argmax(axis=1)).all()
            ),
        }
        if variant != BASELINE_VARIANT:
            summary[variant]["time_ratio_to_on"] = compare_times(timings, variant, weights)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=int, default=9)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--clip-weights", type=Path, help="JSON object: patch count -> number of clips")
    parser.add_argument("--output", type=Path, help="write the result here as JSON")
    parser.add_argument("--child", nargs=3, metavar=("MODE", "VARIANT", "OUTPUT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child is not None:
        mode, variant, output_path = args.child
        if mode == "timing":
            run_timing_child(variant, Path(output_path), args.rounds)
        else:
            run_memory_child(variant, Path(output_path))
        return

    clip_weights = json.loads(args.clip_weights.read_text(encoding="utf-8")) if args.clip_weights else None
    weights = weights_per_measured_length(clip_weights) if clip_weights else None
    load_before = os.getloadavg()
    summary = run_variants(args.pairs, args.rounds, weights)
    result = {
        "pairs": args.pairs,
        "cpu_count": os.cpu_count(),
        "load_average_before": load_before,
        "load_average_after": os.getloadavg(),
        "variants": summary,
        "passed": judge(summary),
    }
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    sys.exit(0 if all(result["passed"].values()) else 1)


if __name__ == "__main__":
    main()
