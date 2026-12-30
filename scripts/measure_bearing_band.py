"""Do a higher band floor or another PHAT weighting give better bearings outdoors?

``solve``: the same simulated scenes (``tests/pair_weight_scenes.py`` with the
sources and traffic/wind noise of ``tests/outdoor_scene_sounds.py``) are solved with
each ``localization_band_min_hz`` and PHAT exponent, by three paths:

* ``python``: the production dispatcher, or one solver of it with ``--algorithm``
  (``localize_2d`` for three microphones);
* ``rust``: the sidecar's SRP-PHAT solve (``srp-oracle``), four microphones or more;
* ``sidecar``: the server's Cartesian solve on the Rust pair delays and direction.

``report``: bearing error per setting against today's, with paired 95 % bootstrap
intervals over scenes, and the change rule: the median and the 90th percentile must
both improve and no source type may get more than 10 % worse in either.

    python scripts/measure_bearing_band.py solve --seeds 40 --json dev.json
    python scripts/measure_bearing_band.py report dev.json

``--today-only --noise recorded`` scores one build on real outdoor noise, in both channel readings, for
``scripts/localization_change_gate.py``; that noise fits one tetra only.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import multiprocessing
import os
import subprocess
import sys
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

# Every solve runs in a pool of processes; BLAS threads inside them cost many times the CPU they
# save. Set before NumPy is imported, which is when the libraries read it.
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from minimappr.config import Settings  # noqa: E402
from minimappr.core import localization, rust_tdoa_solve  # noqa: E402
from minimappr.core.clock_correlation_covariance import SensorClockOffsetUncertainty  # noqa: E402
from minimappr.core.pair_timing_uncertainty import pair_timing_uncertainty_seconds  # noqa: E402
from scripts.measure_pair_timing_weights import all_pair_measurements, engine, score  # noqa: E402
from scripts.solver_route import ALGORITHM_CHOICES, ALGORITHM_HELP, production_dispatcher, set_band_policy  # noqa: E402
from tests import recorded_outdoor_noise  # noqa: E402
from tests.outdoor_scene_sounds import NOISE_KINDS  # noqa: E402
from tests.pair_weight_scenes import (  # noqa: E402
    FIELD_NOISE_KINDS,
    HUMIDITY_FRACTION,
    LAYOUTS,
    SAMPLE_RATE_HZ,
    SNR_BANDS_DB,
    SOUND_SPEED_MPS,
    TEMPERATURE_C,
    PairWeightScene,
    SceneSpec,
    draw_scene,
)

SIDECAR_BINARY = ROOT / "target" / "release" / "minimappr-ingest-sidecar"
SOURCE_KINDS = ("coyote", "distant howl", "low owl", "drone", "impulse", "chip", "whistle", "song", "caw")
BIRDS = ("chip", "whistle", "song", "caw")
FLOORS_HZ = (50.0, 100.0, 150.0, 200.0, 300.0, 400.0)
BETAS = (0.5, 0.6, 0.7, 0.85, 1.0)
TODAY = (Settings().localization_band_min_hz, Settings().localization_intra_array_phat_beta)
LARGEST_ACCEPTED_LOSS = 1.10
# Noise heard before the window, for methods that learn from it. In every ``--today-only`` scene, because a
# scene with a history is another scene, and two builds are only compared on the same ones.
HISTORY_SECONDS = 1.05
BOOTSTRAP_DRAWS = 1000

Setting = tuple[float, float]


def scene_digest(scene: PairWeightScene) -> str:
    """Names everything the solvers are given, so that two builds are only compared on the same scenes."""
    digest = hashlib.blake2b(np.asarray(scene.source_m).tobytes(), digest_size=16)
    digest.update(repr((SAMPLE_RATE_HZ, SOUND_SPEED_MPS, TEMPERATURE_C, HUMIDITY_FRACTION, sorted(scene.sensor_node_ids.items()))).encode())
    for by_sensor in (scene.sensor_positions, scene.sensor_windows, scene.sensor_clock_std_s, scene.sensor_noise_history or {}):
        for sensor_id in sorted(by_sensor):
            digest.update(sensor_id.encode() + np.asarray(by_sensor[sensor_id]).tobytes())
    return digest.hexdigest()


def rust_solve(scene: PairWeightScene, setting: Setting) -> dict:
    sensor_ids = sorted(scene.sensor_positions)
    nodes = [scene.sensor_node_ids[sensor_id] for sensor_id in sensor_ids]
    request = {
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "sound_speed_mps": SOUND_SPEED_MPS,
        "mic_positions_m": [scene.sensor_positions[sensor_id].tolist() for sensor_id in sensor_ids],
        "channels": [scene.sensor_windows[sensor_id].tolist() for sensor_id in sensor_ids],
        "array_index_by_channel": [sorted(set(nodes)).index(node) for node in nodes],
        "band_policy": {"band_min_hz": setting[0], "intra_array_phat_beta": setting[1], "cross_node_phat_beta": setting[1]},
    }
    output = subprocess.run([SIDECAR_BINARY, "srp-oracle"], input=json.dumps(request), capture_output=True, text=True, check=True)
    return json.loads(output.stdout)


def sidecar_solve(scene: PairWeightScene, solver: localization.LocalizationEngine, rust: dict):
    """Rust delays; the pair quality comes from the Python GCC-PHAT, its tested port."""
    sensor_ids = sorted(scene.sensor_positions)
    quality = {(m.sensor_a, m.sensor_b): m.correlation_peak for m in all_pair_measurements(scene, solver)}
    pairs = [
        {
            **pair,
            "confidence": quality[sensor_ids[pair["ch_a"]], sensor_ids[pair["ch_b"]]],
            "timing_uncertainty_seconds": pair_timing_uncertainty_seconds(
                sensor_ids[pair["ch_a"]], sensor_ids[pair["ch_b"]],
                sensor_node_ids=scene.sensor_node_ids, sensor_timing_uncertainty_seconds=scene.sensor_clock_std_s,
            ),
        }
        for pair in rust["pair_tdoas"]
    ]
    return rust_tdoa_solve.solve_localization_from_rust_tdoas(
        sensor_positions=scene.sensor_positions, ordered_sensor_ids=sensor_ids, pair_tdoas=pairs,
        steering_direction=rust["steering_direction"], sound_speed_mps=SOUND_SPEED_MPS, sample_rate_hz=SAMPLE_RATE_HZ,
        interpolation_factor=solver.interp_factor, far_field_default_range_m=solver.far_field_default_range_m,
        far_field_max_range_m=solver.far_field_max_range_m, bearing_strength=solver.node_bearing_strength,
        clock_offset_uncertainty=SensorClockOffsetUncertainty.from_sensor_clock_offset_std(
            sensor_node_ids=scene.sensor_node_ids, sensor_clock_offset_std_s=scene.sensor_clock_std_s
        ),
        sensor_node_ids=scene.sensor_node_ids,
    )


def solve_scene(task: tuple[SceneSpec, list[Setting]], algorithm: str | None = None) -> list[dict]:
    spec, settings = task
    scene = draw_scene(spec)
    audio = dict(
        sensor_positions=scene.sensor_positions, sensor_windows=scene.sensor_windows, sample_rate_hz=SAMPLE_RATE_HZ,
        temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION,
        sensor_timing_uncertainty_seconds=scene.sensor_clock_std_s, sensor_node_ids=scene.sensor_node_ids,
    )
    three_sensors = len(scene.sensor_positions) == 3
    rows = []
    for setting in settings:
        solver = engine()
        band = dict(band_min_hz=setting[0], intra_array_phat_beta=setting[1], cross_node_phat_beta=setting[1])
        solver.band_policy = replace(solver.band_policy, **band)
        dispatcher = production_dispatcher(algorithm)
        set_band_policy(dispatcher, **band)
        results = {}
        try:
            if three_sensors:
                results["python"] = dispatcher.localize_2d(**audio, fixed_z_m=float(scene.source_m[2]))
            else:
                results["python"] = dispatcher.localize(**audio)
        except localization.LocalizationError:
            results["python"] = None
        rust = None
        if not three_sensors:
            rust = rust_solve(scene, setting)
            results["sidecar"] = sidecar_solve(scene, solver, rust)
        base = {**asdict(spec), "echoes": scene.echoes, "clock": scene.clock_class, "aperture_m": scene.aperture_m(),
                "setting": list(setting), "recording": scene.noise_recording, "scene_digest": scene_digest(scene)}
        for path, result in results.items():
            row = {**base, "path": path}
            if result is not None:
                row |= score(scene, result.position_m, result.position_covariance_m2, result.range_projection_mode)
            rows.append(row)
        if rust is not None:
            row = {**base, "path": "rust"}
            if rust["position_m"] is not None:
                row |= score(scene, rust["position_m"], rust["position_covariance_m2"], rust["range_projection_mode"])
            rows.append(row)
    return rows


# ---- report ---------------------------------------------------------------------------------


def _group(kind: str) -> str:
    return "birds" if kind in BIRDS else kind


def _paired_ratio(today: np.ndarray, other: np.ndarray, percentile: float) -> tuple[float, float, float]:
    picks = np.random.default_rng(0).integers(0, today.size, (BOOTSTRAP_DRAWS, today.size))
    draws = np.percentile(other[picks], percentile, axis=1) / np.percentile(today[picks], percentile, axis=1)
    low, high = np.percentile(draws, (2.5, 97.5))
    return float(np.percentile(other, percentile) / np.percentile(today, percentile)), float(low), float(high)


def _errors(rows: list[dict], key: str) -> dict[tuple, float]:
    identity = ("layout", "range_band", "snr_band", "seed", "source_kind", "noise_kind", "channel_reading")
    return {tuple(row.get(name) for name in identity): row[key] for row in rows if key in row}


def compare(rows: list[dict], key: str) -> None:
    """One line per setting; a source type counts as worse past ``LARGEST_ACCEPTED_LOSS``."""
    if any(row.get("recording") for row in rows):
        raise ValueError("scenes on one recording are not independent: use scripts/localization_change_gate.py")
    settings = sorted({tuple(row["setting"]) for row in rows})
    by_setting = {setting: _errors([row for row in rows if tuple(row["setting"]) == setting], key) for setting in settings}
    today = by_setting[TODAY]
    print("| floor Hz, PHAT | scenes | median | p90 | median ratio [95 %] | p90 ratio [95 %] | worst source type (median / p90 ratio) | rule |")
    print("|---|---|---|---|---|---|---|---|")
    for setting in settings:
        other = by_setting[setting]
        scenes = [scene for scene in today if scene in other]
        old, new = (np.maximum([errors[scene] for scene in scenes], 0.01) for errors in (today, other))
        kinds = np.array([_group(scene[4]) for scene in scenes])
        medians, tails = _paired_ratio(old, new, 50), _paired_ratio(old, new, 90)
        per_kind = {
            kind: tuple(float(np.percentile(new[kinds == kind], p) / np.percentile(old[kinds == kind], p)) for p in (50, 90))
            for kind in dict.fromkeys(kinds)
        }
        worst = max(per_kind, key=lambda kind: max(per_kind[kind]))
        passes = medians[0] < 1 and tails[0] < 1 and max(per_kind[worst]) <= LARGEST_ACCEPTED_LOSS
        name = f"{setting[0]:.0f}, {setting[1]}" + (" (today)" if setting == TODAY else "")
        print(
            f"| {name} | {len(scenes)} | {np.median(new):.3g} | {np.percentile(new, 90):.3g} "
            f"| {medians[0]:.2f} [{medians[1]:.2f}, {medians[2]:.2f}] | {tails[0]:.2f} [{tails[1]:.2f}, {tails[2]:.2f}] "
            f"| {worst}: {per_kind[worst][0]:.2f} / {per_kind[worst][1]:.2f} | {'pass' if passes else ''} |"
        )


def per_source(rows: list[dict], setting: Setting, key: str) -> None:
    today = _errors([row for row in rows if tuple(row["setting"]) == TODAY], key)
    other = _errors([row for row in rows if tuple(row["setting"]) == setting], key)
    print("| source | scenes | median | p90 | median ratio [95 %] | p90 ratio [95 %] |")
    print("|---|---|---|---|---|---|")
    for kind in sorted({_group(scene[4]) for scene in today}):
        scenes = [scene for scene in today if scene in other and _group(scene[4]) == kind]
        old, new = (np.maximum([errors[scene] for scene in scenes], 0.01) for errors in (today, other))
        cells = [_paired_ratio(old, new, p) for p in (50, 90)]
        print(
            f"| {kind} | {len(scenes)} | {np.median(old):.3g} -> {np.median(new):.3g} "
            f"| {np.percentile(old, 90):.3g} -> {np.percentile(new, 90):.3g} | "
            + " | ".join(f"{ratio:.2f} [{low:.2f}, {high:.2f}]" for ratio, low, high in cells) + " |"
        )


def report(rows: list[dict], detail: list[Setting]) -> None:
    for layout, path in dict.fromkeys((row["layout"], row["path"]) for row in rows):
        chosen = [row for row in rows if row["layout"] == layout and row["path"] == path]
        keys = ("azimuth_deg",) if LAYOUTS[layout].spread_m == 0.0 else ("azimuth_deg", "horizontal_m")
        for key in keys:
            print(f"\n### {layout}, {path}: {key}\n")
            compare(chosen, key)
            for setting in detail:
                print(f"\nBy source, {setting[0]:.0f} Hz and {setting[1]} against today:\n")
                per_source(chosen, setting, key)


def scene_specs(seeds: Iterable[int], layouts: Sequence[str], range_bands: Sequence[str], noises: Sequence[str], *, with_history: bool) -> list[SceneSpec]:
    return [
        SceneSpec(
            layout, range_band, snr_band, seed, kind, noise, channel_reading=reading, capsule_errors=noise in FIELD_NOISE_KINDS,
            noise_history_seconds=HISTORY_SECONDS if with_history else 0.0,
        )
        for seed in seeds
        for layout in layouts
        for range_band in range_bands
        for snr_band in SNR_BANDS_DB
        for kind in SOURCE_KINDS
        for noise in noises
        for reading in (recorded_outdoor_noise.CHANNEL_READINGS if noise in FIELD_NOISE_KINDS else ("as stored",))
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("solve", "report"))
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--layouts", nargs="*", default=("tetra", "tetra, 3 mics"))
    parser.add_argument("--settings", nargs="*", help="floor:beta pairs; default the full grid")
    parser.add_argument("--detail", nargs="*", default=(), help="report: floor:beta pairs to split by source")
    parser.add_argument("--range-bands", nargs="*", default=("mid",))
    parser.add_argument("--noise", nargs="*", default=NOISE_KINDS, choices=(*NOISE_KINDS, *FIELD_NOISE_KINDS))
    parser.add_argument("--today-only", action="store_true", help="only today's setting")
    parser.add_argument("--algorithm", choices=ALGORITHM_CHOICES, help="python path: " + ALGORITHM_HELP)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", type=Path)
    arguments = parser.parse_args()
    as_setting = lambda text: tuple(float(part) for part in text.split(":"))  # noqa: E731
    if arguments.step == "report":
        report([row for path in arguments.inputs for row in json.loads(path.read_text())], [as_setting(t) for t in arguments.detail])
        return
    settings = [as_setting(text) for text in arguments.settings or ()] or ([] if arguments.today_only else list(itertools.product(FLOORS_HZ, BETAS)))
    if TODAY not in settings:
        settings.insert(0, TODAY)
    seeds = range(arguments.first_seed, arguments.first_seed + arguments.seeds)
    specs = scene_specs(seeds, arguments.layouts, arguments.range_bands, arguments.noise, with_history=arguments.today_only)
    tasks = [(spec, settings) for spec in specs]
    noise_sets = set(arguments.noise) & set(recorded_outdoor_noise.NOISE_SETS)
    for noise in noise_sets:
        recorded_outdoor_noise.load_captures(noise)
    # "fork" hands the loaded captures to the workers, which must not read them again.
    workers_context = multiprocessing.get_context("fork") if noise_sets else None
    with ProcessPoolExecutor(arguments.workers, mp_context=workers_context) as pool:
        solve = functools.partial(solve_scene, algorithm=arguments.algorithm)
        rows = [row for batch in pool.map(solve, tasks, chunksize=2) for row in batch]
    arguments.json.write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
