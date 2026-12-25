#!/usr/bin/env python3
"""Compare YAMNet with TensorFlow's oneDNN option on and off: memory, scores and time per clip.

The best setting depends on the processor, so rerun this on the target machine
while it is quiet. Runs alternate (on, off, off, on, ...) in fresh processes,
because TensorFlow reads the option only while loading.

    python scripts/bench/yamnet_onednn_gate.py --pairs 8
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

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY_ROOT))

ONEDNN_OPTION = "TF_ENABLE_ONEDNN_OPTS"
SAMPLE_RATE_HZ = 16_000
CLIP_LENGTH_COUNT = 32
SHORTEST_CLIP_SECONDS = 0.96
SECONDS_PER_EXTRA_PATCH = 0.48
SERVER_CLIP_SECONDS = (30.0, 60.0)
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


def build_clips() -> list[np.ndarray]:
    """Loud, faint, tonal and near-silent clips, one per length, then the server's long ones."""
    random = np.random.default_rng(1)
    seconds = [SHORTEST_CLIP_SECONDS + SECONDS_PER_EXTRA_PATCH * extra for extra in range(CLIP_LENGTH_COUNT)]
    clips = []
    for index, duration in enumerate([*seconds, *SERVER_CLIP_SECONDS]):
        times = np.arange(int(duration * SAMPLE_RATE_HZ)) / SAMPLE_RATE_HZ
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


def run_child(output_path: Path, rounds: int) -> None:
    from minimappr.classifiers.yamnet import YAMNetClassifier
    from minimappr.core.process_memory import read_process_memory

    classifier = YAMNetClassifier(min_confidence=0.0)
    clips = build_clips()
    classifier.classify(clips[0], SAMPLE_RATE_HZ)
    executable_before = read_process_memory()["anonymous_executable_mapped_bytes"]

    model = classifier._model
    pooled_scores: list[np.ndarray] = []

    def recording_model(waveform: np.ndarray):
        outputs = model(waveform)
        pooled_scores.append(outputs[0].numpy().mean(axis=0))
        return outputs

    def classify_timed(clip: np.ndarray) -> tuple[float, float]:
        wall_start, cpu_start = time.perf_counter(), time.process_time()
        classifier.classify(clip, SAMPLE_RATE_HZ)
        return time.perf_counter() - wall_start, time.process_time() - cpu_start

    classifier._model = recording_model
    first_visit = [classify_timed(clip) for clip in clips]
    classifier._model = model
    repeats = [[classify_timed(clip) for clip in clips] for _ in range(rounds)]

    # Memory last: the thread pool would disturb the timings above.
    def classify_all(_: int) -> None:
        for clip in clips[:CLIP_LENGTH_COUNT]:
            classifier.classify(clip, SAMPLE_RATE_HZ)

    concurrent_start = time.perf_counter()
    for _ in range(CALLER_THREADS // CONCURRENT_CLASSIFICATIONS):
        with ThreadPoolExecutor(CONCURRENT_CLASSIFICATIONS) as pool:
            list(pool.map(classify_all, range(CONCURRENT_CLASSIFICATIONS)))
    concurrent_seconds = time.perf_counter() - concurrent_start
    memory = read_process_memory()
    np.savez(
        output_path,
        pooled_scores=np.stack(pooled_scores),
        first_visit=np.array(first_visit),
        repeats=np.median(np.array(repeats), axis=0),
        concurrent_seconds=concurrent_seconds,
        executable_growth=memory["anonymous_executable_mapped_bytes"] - executable_before,
        resident=memory["resident_bytes"],
    )


def ratio_with_interval(off: np.ndarray, on: np.ndarray) -> dict[str, float]:
    """Median off/on ratio over run pairs with a 95 % bootstrap interval."""
    ratios = off / on
    random = np.random.default_rng(0)
    medians = np.median(random.choice(ratios, (BOOTSTRAP_RESAMPLES, ratios.size)), axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return {"ratio": round(float(np.median(ratios)), 3), "low": round(float(low), 3), "high": round(float(high), 3)}


def summarise(runs: dict[str, list[dict[str, np.ndarray]]]) -> dict[str, object]:
    def per_run(option: str, value) -> np.ndarray:
        return np.array([float(value(run)) for run in runs[option]])

    def compare(value) -> dict[str, float]:
        return ratio_with_interval(per_run("0", value), per_run("1", value))

    short_clips = slice(0, CLIP_LENGTH_COUNT)
    timings = {
        "wall_repeat_1_to_16s": compare(lambda run: run["repeats"][short_clips, 0].sum()),
        "wall_first_visit_1_to_16s": compare(lambda run: run["first_visit"][short_clips, 0].sum()),
        "cpu_repeat_1_to_16s": compare(lambda run: run["repeats"][short_clips, 1].sum()),
        "wall_two_at_once_1_to_16s": compare(lambda run: run["concurrent_seconds"]),
    }
    for index, seconds in enumerate(SERVER_CLIP_SECONDS, start=CLIP_LENGTH_COUNT):
        timings[f"wall_repeat_{seconds:g}s"] = compare(lambda run, i=index: run["repeats"][i, 0])
        timings[f"cpu_repeat_{seconds:g}s"] = compare(lambda run, i=index: run["repeats"][i, 1])
    per_length = np.median([off["repeats"][:, 0] / on["repeats"][:, 0] for off, on in zip(runs["0"], runs["1"])], axis=0)
    on_scores, off_scores = runs["1"][0]["pooled_scores"], runs["0"][0]["pooled_scores"]
    score_difference = float(np.abs(on_scores - off_scores).max())
    executable_growth = {option: int(per_run(option, lambda run: run["executable_growth"]).max()) for option in runs}
    return {
        "off_over_on_time": timings,
        "slowest_single_length_ratio": round(float(per_length.max()), 3),
        "max_pooled_score_difference": score_difference,
        "same_top_class": bool((on_scores.argmax(axis=1) == off_scores.argmax(axis=1)).all()),
        "executable_growth_mib": {option: value / 2**20 for option, value in executable_growth.items()},
        "resident_mib": {option: round(float(np.median(per_run(option, lambda run: run["resident"]))) / 2**20) for option in runs},
        "passed": {
            "memory_flat": executable_growth["0"] < MAX_EXECUTABLE_GROWTH_BYTES,
            "scores_match": score_difference < MAX_POOLED_SCORE_DIFFERENCE,
            "wall_time": all(value["high"] <= MAX_TIME_RATIO for name, value in timings.items() if name.startswith("wall")),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--child-output", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child_output is not None:
        run_child(args.child_output, args.rounds)
        return

    runs: dict[str, list[dict[str, np.ndarray]]] = {"0": [], "1": []}
    with tempfile.TemporaryDirectory(prefix="yamnet-onednn-") as work_directory:
        for pair_index in range(args.pairs):
            for option in ("1", "0") if pair_index % 2 == 0 else ("0", "1"):
                output_path = Path(work_directory) / f"{pair_index}-{option}.npz"
                command = [sys.executable, __file__, "--rounds", str(args.rounds), "--child-output", str(output_path)]
                subprocess.run(command, check=True, env={**os.environ, ONEDNN_OPTION: option}, stderr=subprocess.DEVNULL)
                with np.load(output_path) as arrays:
                    runs[option].append({name: arrays[name] for name in arrays.files})
    summary = summarise(runs)
    summary["load_average"] = os.getloadavg()
    print(json.dumps(summary, indent=2))
    sys.exit(0 if all(summary["passed"].values()) else 1)


if __name__ == "__main__":
    main()
