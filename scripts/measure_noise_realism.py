#!/usr/bin/env python3
"""Do the noise tests rank bearing methods as real outdoor noise does? Tests T1 and T2.

T1 puts simulated calls into real recorded noise. It is only worth using if it exposes a method
known to be good in simulated traffic alone (``NoiseCovarianceBearings.whitened_with_switch``), and
if swapped channels, a turned node and noise without a call all fail. T2 asks the same of the
noise model ``matched_outdoor_noise``, whose coherence must also match recordings that did not
tune it. The limits below were written before the scores.

    python scripts/measure_noise_realism.py --scenes-per-cell 24 --first-seed 50000 --json out.json
    python scripts/measure_noise_realism.py --report out.json

Needs the private bundles outdoor_noise_4ch_first8 and _other17 (tests/fixtures/field_bundles.toml).
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimappr.core import localization  # noqa: E402
from scripts.measure_pair_timing_weights import engine  # noqa: E402
from tests import matched_outdoor_noise, pair_weight_scenes, recorded_outdoor_noise  # noqa: E402
from tests.microphone_coherence import COHERENCE_BANDS_HZ, HEALTHY_CHANNELS, quiet_coherence  # noqa: E402
from tests.noise_covariance_bearings import NoiseCovarianceBearings  # noqa: E402
from tests.paired_error_statistics import cluster_bootstrap_picks, percentile_ratio  # noqa: E402

# ---- limits, from the plan's step 2 ---------------------------------------------------------
# "Looks far better in the old noise": the whole interval of its error ratio is below this.
OLD_NOISE_RATIO_CEILING = 0.5
CONTROL_ERROR_FACTOR = 2.0
# Unrelated bearings differ by 90 degrees on average; a steady false source gives a small jump.
NOISE_ONLY_JUMP_FLOOR_DEG = 45.0
COHERENCE_TOLERANCE = 0.1

OLD_NOISE, REAL_NOISE, CHECK_NOISE, MODEL_NOISE = "road", "recorded", "recorded check", matched_outdoor_noise.NOISE_KIND
METHODS = ("noise_subtracted", "whitened", "whitened_with_switch")
BAD_EXAMPLE = "whitened_with_switch"
SOURCE_KINDS = ("coyote", "distant howl", "low owl", "drone", "impulse", "chip", "whistle", "song", "caw")
HISTORY_SECONDS, HISTORY_GAP_SECONDS = 1.0, 0.05
MODEL_COHERENCE_SECONDS, MODEL_COHERENCE_DRAWS = 15, 24
NOISE_ONLY_WINDOWS = 40


def azimuth_error_deg(direction: np.ndarray, true_direction: np.ndarray) -> float:
    difference = math.atan2(direction[1], direction[0]) - math.atan2(true_direction[1], true_direction[0])
    return abs(math.degrees(math.remainder(difference, 2.0 * math.pi)))


def engine_direction(windows: np.ndarray, positions_m: np.ndarray) -> np.ndarray | None:
    """Bearing of the production Python engine for one tetra."""
    sensor_ids = [f"node-0:{index}" for index in range(len(positions_m))]
    try:
        result = engine().localize(
            sensor_positions=dict(zip(sensor_ids, positions_m)), sensor_windows=dict(zip(sensor_ids, windows)),
            sample_rate_hz=pair_weight_scenes.SAMPLE_RATE_HZ, temperature_c=pair_weight_scenes.TEMPERATURE_C,
            humidity_fraction=pair_weight_scenes.HUMIDITY_FRACTION, sensor_node_ids=dict.fromkeys(sensor_ids, "node-0"),
        )
    except localization.LocalizationError:
        return None
    return np.asarray(result.position_m) - positions_m.mean(axis=0)


def _turned(positions_m: np.ndarray) -> np.ndarray:
    """What the solver believes about a node that really stands 90 degrees further round."""
    centre_m = positions_m.mean(axis=0)
    return (positions_m - centre_m) @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) + centre_m


def score_scene(spec: pair_weight_scenes.SceneSpec) -> dict:
    scene = pair_weight_scenes.draw_scene(spec)
    sensor_ids = sorted(scene.sensor_positions)
    positions_m = np.array([scene.sensor_positions[sensor_id] for sensor_id in sensor_ids])
    windows = np.array([scene.sensor_windows[sensor_id] for sensor_id in sensor_ids])
    history = np.array([scene.sensor_noise_history[sensor_id] for sensor_id in sensor_ids])
    history = history[:, : int(HISTORY_SECONDS * pair_weight_scenes.SAMPLE_RATE_HZ)].astype(np.float64)
    true_direction = scene.source_m - positions_m.mean(axis=0)
    methods = NoiseCovarianceBearings(
        windows.astype(np.float64), history, positions_m, pair_weight_scenes.SAMPLE_RATE_HZ, pair_weight_scenes.SOUND_SPEED_MPS
    )
    errors = {name: azimuth_error_deg(getattr(methods, name)(), true_direction) for name in ("today", *METHODS)}
    for name, believed_m, heard in (
        ("engine", positions_m, windows),
        ("engine, node turned 90 deg", _turned(positions_m), windows),
        ("engine, two channels swapped", positions_m, windows[[1, 0, 2, 3]]),
    ):
        direction = engine_direction(heard, believed_m)
        if direction is not None:
            errors[name] = azimuth_error_deg(direction, true_direction)
    return {
        "noise": spec.noise_kind, "reading": spec.channel_reading, "kind": spec.source_kind, "snr": spec.snr_band,
        "seed": spec.seed, "recording": scene.noise_recording, "errors_deg": errors,
    }


def noise_only_jumps(task: tuple[str, str, int]) -> dict:
    """Bearing changes between neighbouring windows of background without any call."""
    noise_kind, reading, seed = task
    window = int(pair_weight_scenes.NODE_LOCAL_WINDOW_SECONDS * pair_weight_scenes.SAMPLE_RATE_HZ)
    noise, _, recording = recorded_outdoor_noise.draw_stretch(
        noise_kind, NOISE_ONLY_WINDOWS * window, reading, np.random.default_rng([seed, *map(ord, "noise only")])
    )
    positions_m = np.asarray(pair_weight_scenes.LAYOUTS["tetra"].node_offsets_m[0])
    windows = noise.reshape(4, NOISE_ONLY_WINDOWS, window).transpose(1, 0, 2) / np.max(np.abs(noise)) / 2.0
    bearings = [engine_direction(heard.astype(np.float32), positions_m) for heard in windows]
    found = [bearing for bearing in bearings if bearing is not None]
    return {"noise": noise_kind, "reading": reading, "recording": recording,
            "jumps_deg": [azimuth_error_deg(b, a) for a, b in zip(found, found[1:])]}


def recorded_coherence(noise_set: str) -> dict[str, list[float]]:
    """Per capture, over everything that was really received."""
    rate_hz = recorded_outdoor_noise.SCENE_RATE_HZ
    return {
        capture.name: quiet_coherence(capture.samples[list(HEALTHY_CHANNELS)], rate_hz, capture.present).tolist()
        for capture in recorded_outdoor_noise.load_captures(noise_set)
    }


def model_coherence() -> list[list[float]]:
    rate_hz = pair_weight_scenes.SAMPLE_RATE_HZ
    return [
        quiet_coherence(
            matched_outdoor_noise.background(
                MODEL_COHERENCE_SECONDS * rate_hz, rate_hz, pair_weight_scenes.SOUND_SPEED_MPS, "as stored", np.random.default_rng([seed, 3])
            )[0][list(HEALTHY_CHANNELS)], rate_hz
        ).tolist()
        for seed in range(MODEL_COHERENCE_DRAWS)
    ]


# ---- report ---------------------------------------------------------------------------------


def _verdict(passes: bool, text: str) -> bool:
    print(f"{'PASS' if passes else 'FAIL'}  {text}")
    return passes


def report(result: dict) -> bool:
    rows = result["scenes"]
    readings = list(dict.fromkeys(row["reading"] for row in rows))
    ratios, medians = {}, {}
    print("| noise | channel reading | scenes | method | median deg | p90 deg | median ratio [95 %] |\n|---|---|---|---|---|---|---|")
    for noise, reading in dict.fromkeys((row["noise"], row["reading"]) for row in rows):
        chosen = [row for row in rows if (row["noise"], row["reading"]) == (noise, reading)]
        for name in chosen[0]["errors_deg"]:
            reference = "engine" if name.startswith("engine") else "today"
            pairs = [row for row in chosen if name in row["errors_deg"] and reference in row["errors_deg"]]
            picks = cluster_bootstrap_picks([row["recording"] for row in pairs])
            old, new = (np.array([row["errors_deg"][key] for row in pairs]) for key in (reference, name))
            ratios[noise, reading, name] = percentile_ratio(old, new, 50, picks)
            medians[noise, reading, name] = float(np.median(new))
            print(f"| {noise} | {reading} | {len(pairs)} | {name} | {np.median(new):.1f} | {np.percentile(new, 90):.0f} | {ratios[noise, reading, name]} |")
    print("\nT1, simulated calls in real noise")
    checks = []
    for reading in readings:
        old, real = ratios[OLD_NOISE, reading, BAD_EXAMPLE], ratios[REAL_NOISE, reading, BAD_EXAMPLE]
        checks.append(_verdict(old.high < OLD_NOISE_RATIO_CEILING, f"{reading}: {BAD_EXAMPLE} looks far better in {OLD_NOISE} noise: {old}"))
        checks.append(_verdict(real.high >= 1.0, f"{reading}: and shows no proven gain in real noise: {real}"))
        for control in ("engine, node turned 90 deg", "engine, two channels swapped"):
            factor = medians[REAL_NOISE, reading, control] / medians[REAL_NOISE, reading, "engine"]
            checks.append(_verdict(factor >= CONTROL_ERROR_FACTOR, f"{reading}: {control}: {factor:.2f} times the median error"))
        jumps = np.concatenate([row["jumps_deg"] for row in result["noise_only"] if row["reading"] == reading])
        checks.append(_verdict(
            float(np.median(jumps)) >= NOISE_ONLY_JUMP_FLOOR_DEG, f"{reading}: noise alone: median jump {np.median(jumps):.0f} deg between windows"
        ))
    print("\nT2, the noise model")
    recorded, model = (np.median(list(values), axis=0) for values in (result["check_coherence"].values(), result["model_coherence"]))
    for band, real, modelled in zip(COHERENCE_BANDS_HZ, recorded, model):
        checks.append(_verdict(
            abs(real - modelled) <= COHERENCE_TOLERANCE, f"{band[0]:.0f}-{band[1]:.0f} Hz: coherence {modelled:.2f}, check captures {real:.2f}"
        ))
    for reading in readings:
        for name in METHODS:
            modelled, real = ratios[MODEL_NOISE, reading, name], ratios[REAL_NOISE, reading, name]
            checks.append(_verdict(real.low <= modelled.value <= real.high, f"{reading}: {name}: {modelled.value:.2f}, real noise {real}"))
    return all(checks)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes-per-cell", type=int, default=4, help="seeds per source type and level")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--report", type=Path, help="print the verdict of a saved result")
    arguments = parser.parse_args()
    if arguments.report:
        return 0 if report(json.loads(arguments.report.read_text(encoding="utf-8"))) else 1
    for noise_set in recorded_outdoor_noise.NOISE_SETS:
        recorded_outdoor_noise.load_captures(noise_set)
    seeds = range(arguments.first_seed, arguments.first_seed + arguments.scenes_per_cell)
    specs = [
        pair_weight_scenes.SceneSpec(
            "tetra", "mid", snr_band, seed, kind, noise, noise_history_seconds=HISTORY_SECONDS + HISTORY_GAP_SECONDS,
            channel_reading=reading, capsule_errors=True,
        )
        for seed in seeds for kind in SOURCE_KINDS for snr_band in pair_weight_scenes.SNR_BANDS_DB
        for noise in (OLD_NOISE, REAL_NOISE, MODEL_NOISE) for reading in recorded_outdoor_noise.CHANNEL_READINGS
    ]
    noise_only = [(REAL_NOISE, reading, seed) for seed in seeds for reading in recorded_outdoor_noise.CHANNEL_READINGS]
    # "fork" hands the loaded captures to the workers, which must not read them again.
    with ProcessPoolExecutor(arguments.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        result = {
            "scenes": list(pool.map(score_scene, specs, chunksize=4)),
            "noise_only": list(pool.map(noise_only_jumps, noise_only)),
            "check_coherence": recorded_coherence(CHECK_NOISE),
            "tuning_coherence": recorded_coherence(REAL_NOISE),
            "model_coherence": model_coherence(),
        }
    if arguments.json:
        arguments.json.write_text(json.dumps(result), encoding="utf-8")
    return 0 if report(result) else 1


if __name__ == "__main__":
    sys.exit(main())
