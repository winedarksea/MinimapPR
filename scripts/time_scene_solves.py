#!/usr/bin/env python3
"""Milliseconds per solve on fixed scenes, one per line, for ``scripts/compare_solve_times.py``.

``python`` times the whole engine call (correlation and position), ``rust`` the sidecar's position
solve on the same pair delays. The code under test is the tree on PYTHONPATH, not this file's.
"""

from __future__ import annotations

import argparse
import time

import minimappr_py
from scripts.measure_pair_timing_weights import engine
from scripts.solver_route import ALGORITHM_CHOICES, production_dispatcher
from tests.outlier_error_scenes import OutlierSceneSpec
from tests.pair_weight_scenes import HUMIDITY_FRACTION, SAMPLE_RATE_HZ, TEMPERATURE_C, SceneSpec, draw_scene
from tests.tdoa_solver_parity_cases import _outlier_scene_case

LAYOUTS = ("tetra", "tetra x3, 12 m", "5 points, 200 m")
SCENES_PER_LAYOUT, REPEATS = 8, 5
RUST_SCENES, RUST_REPEATS = 40, 20


def python_calls(algorithm: str | None = None) -> list:
    """The GCC-PHAT engine, or with ``algorithm`` that solver through the production dispatcher."""
    calls = []
    for layout in LAYOUTS:
        for seed in range(SCENES_PER_LAYOUT):
            scene = draw_scene(SceneSpec(layout, "mid", "medium", seed))
            calls.append(lambda scene=scene, solver=engine() if algorithm is None else production_dispatcher(algorithm): solver.localize(
                sensor_positions=scene.sensor_positions, sensor_windows=scene.sensor_windows, sample_rate_hz=SAMPLE_RATE_HZ,
                temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION,
                sensor_timing_uncertainty_seconds=scene.sensor_clock_std_s, sensor_node_ids=scene.sensor_node_ids,
            ))
    return calls


def rust_calls() -> list:
    cases = [
        _outlier_scene_case(OutlierSceneSpec(geometry, 100, "gps+ntp", "all", 0.1, seed), far_field_max_range_m=5_000.0,
                            clock_offset_std_s={f"node-{node}": 1.0e-3 for node in range(5)})
        for geometry in ("5 points", "3 tetras") for seed in range(RUST_SCENES // 2)
    ]
    return [lambda case=case: minimappr_py.solve_cartesian_tdoa(case) for case in cases]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("engine", choices=("python", "rust"))
    parser.add_argument("--algorithm", choices=ALGORITHM_CHOICES, help="python: time this solver instead of the GCC-PHAT engine")
    arguments = parser.parse_args()
    is_python = arguments.engine == "python"
    calls = python_calls(arguments.algorithm) if is_python else rust_calls()
    for call in calls:  # the first call of each pays for caches
        call()
    for _ in range(REPEATS if is_python else RUST_REPEATS):
        for call in calls:
            started = time.perf_counter()
            call()
            print(f"{(time.perf_counter() - started) * 1e3:.4f}")


if __name__ == "__main__":
    main()
