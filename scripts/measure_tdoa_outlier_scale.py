"""Does the outlier refit help with wrong pair delays, and does it stay quiet without them?

Pair delays are drawn with the errors of a real site (``tests/outlier_error_scenes.py``):
sound speed, wind, node position and clock errors, alone and together, with and without
wrong correlation peaks. Every scene is solved with each way of handling outliers:

- ``off``: plain least squares.
- ``refit``: the live code (``core/tdoa_outlier_refit.py``) at 100 us; the setting is off by default.
- ``soft ...``: the fit limited by a soft-L1 loss instead of leaving pairs out, at one
  scale for every pair, or at each pair's own limit.

Usage: python scripts/measure_tdoa_outlier_scale.py --first-seed 5000 --seeds 100 [--time]
``--time`` solves one scene at a time and reports solve times only; run nothing else beside it.
Results and the acceptance rule: docs/point_network_bakeoff.md, "Outlier scale".
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimappr.config import Settings
from minimappr.core import cartesian_tdoa
from minimappr.core.clock_correlation_covariance import SensorClockOffsetUncertainty
from minimappr.core.node_position_covariance import NodePositionUncertainty
from minimappr.core.tdoa_measurements import solve_reference_tdoas
from minimappr.core.tdoa_outlier_refit import OutlierRefit, OUTLIER_LIMIT_SIGMAS, refit_without_outlier_pairs, weighted_pair_stds_seconds
from tests.outlier_error_scenes import (
    ASSUMED_SOUND_SPEED_MPS,
    CLOCK_CLASSES,
    ENVIRONMENTS,
    GEOMETRIES,
    INTERPOLATION_FACTOR,
    NODE_POSITION_STD_M,
    SAMPLE_RATE_HZ,
    SITE_DIAMETERS_M,
    OutlierSceneSpec,
    draw_outlier_scene,
)
from tests.pair_weight_report import call_outcome

WRONG_PEAK_RATES = (0.0, 0.1)
SETTINGS = Settings()
OUTLIER_SCALE_SECONDS = 1.0e-4
# A fix this far out is useless however far it is; without a cap a few of them set p90. The
# cap also makes a lost call look like a poor fix, so the outcomes are counted beside it.
ERROR_CAP_M = 2_000.0
ERROR_FLOOR_M = 0.1
INSIDE_95_PERCENT_CHI_SQUARED = 5.991
BOOTSTRAP_DRAWS = 1_000
WORSE_LIMIT = 1.10
# Without wrong peaks there is nothing to gain, so a slice fails when the whole interval lies above this.
HONEST_WORSE_LIMIT = 1.01


def soft_loss_refit(scale_seconds: float | None) -> Callable[..., OutlierRefit | None]:
    """The rejected alternative: ``None`` takes each pair's own limit as its loss scale."""

    def refit(**inputs) -> OutlierRefit | None:
        stds_s = weighted_pair_stds_seconds(
            **{key: inputs[key] for key in (
                "measurements", "sensor_positions", "sound_speed_mps", "sample_time_std_s",
                "sound_speed_uncertainty_fraction", "node_position_uncertainty",
            )}
        )
        root_weight = np.sqrt([row.weight for row in inputs["measurements"]])
        limits_s = (
            np.hypot(root_weight * inputs["outlier_scale_seconds"], OUTLIER_LIMIT_SIGMAS * stds_s)
            if scale_seconds is None
            else np.full(len(inputs["measurements"]), scale_seconds)
        )

        def pair_residual_seconds(position_m: np.ndarray) -> np.ndarray:
            return cartesian_tdoa._weighted_residual_seconds(
                position_m, **{key: inputs[key] for key in ("sensor_positions", "measurements", "sound_speed_mps")}
            )

        if not np.any(np.abs(pair_residual_seconds(inputs["best_position_m"])) > limits_s):
            return None

        def limited(position_m: np.ndarray) -> np.ndarray:
            residual_s = pair_residual_seconds(position_m)
            return residual_s * np.sqrt(2.0 / (np.sqrt(1.0 + np.square(residual_s / limits_s)) + 1.0))

        fits = [
            least_squares(lambda position_m: limited(position_m) / inputs["sample_time_std_s"], x0=start_m, max_nfev=60)
            for start_m in inputs["least_squares_positions_m"]
        ]
        return OutlierRefit(min(fits, key=lambda fit: fit.cost).x, limited, np.ones(len(limits_s), dtype=bool))

    return refit


MODES: dict[str, Callable[..., OutlierRefit | None]] = {
    "off": lambda **inputs: None,
    "refit": refit_without_outlier_pairs,
    "soft 100 us": soft_loss_refit(100.0e-6),
    "soft 300 us": soft_loss_refit(300.0e-6),
    "soft 1 ms": soft_loss_refit(1.0e-3),
    "soft per pair": soft_loss_refit(None),
}


def solve_scene(spec: OutlierSceneSpec, modes: tuple[str, ...]) -> list[dict] | None:
    scene = draw_outlier_scene(spec)
    sensor_ids = sorted(scene.sensor_positions)
    centroid_m = np.mean([scene.sensor_positions[sensor_id] for sensor_id in sensor_ids], axis=0)
    solves = []
    for mode in modes:
        cartesian_tdoa.refit_without_outlier_pairs = MODES[mode]
        started = time.perf_counter()
        try:
            solved = cartesian_tdoa.solve_cartesian_tdoa(
                sensor_positions=scene.sensor_positions,
                measurements=scene.measurements,
                sound_speed_mps=ASSUMED_SOUND_SPEED_MPS,
                sample_rate_hz=SAMPLE_RATE_HZ,
                interpolation_factor=INTERPOLATION_FACTOR,
                reference_sensor=sensor_ids[0],
                reference_tdoa_s=solve_reference_tdoas(
                    measurements=scene.measurements, sensor_ids=sensor_ids, reference_sensor=sensor_ids[0]
                ),
                sensor_node_ids=scene.sensor_node_ids,
                far_field_max_range_m=SETTINGS.localization_far_field_max_range_m,
                tdoa_outlier_scale_seconds=OUTLIER_SCALE_SECONDS,
                node_position_uncertainty=NodePositionUncertainty(
                    scene.sensor_node_ids, dict.fromkeys(scene.sensor_node_ids.values(), NODE_POSITION_STD_M)
                ),
                clock_offset_uncertainty=SensorClockOffsetUncertainty.from_sensor_clock_offset_std(
                    sensor_node_ids=scene.sensor_node_ids, sensor_clock_offset_std_s=scene.sensor_clock_std_s
                ),
            )
        except (ValueError, np.linalg.LinAlgError):
            return None
        elapsed_s = time.perf_counter() - started
        error_m = (solved.position_m - scene.source_m)[:2]
        estimated, true = (complex(*(position_m - centroid_m)[:2]) for position_m in (solved.position_m, scene.source_m))
        solves.append({
            "error_m": min(float(np.linalg.norm(error_m)), ERROR_CAP_M),
            "outcome": call_outcome(
                solved.range_projection_mode, float(np.linalg.norm(solved.position_m - centroid_m)), SETTINGS
            ),
            "bearing_error_deg": abs(float(np.degrees(np.angle(estimated * true.conjugate())))),
            "inside_95": float(error_m @ np.linalg.pinv(solved.covariance_m2[:2, :2]) @ error_m) < INSIDE_95_PERCENT_CHI_SQUARED,
            "elapsed_s": elapsed_s,
        })
    return solves


def scene_specs(first_seed: int, seed_count: int) -> list[OutlierSceneSpec]:
    """Every error alone on GPS clocks; the other clocks with no and with all errors."""
    return [
        OutlierSceneSpec(geometry, diameter_m, clock, environment, wrong_peak_rate, seed)
        for seed in range(first_seed, first_seed + seed_count)
        for geometry in GEOMETRIES
        for diameter_m in SITE_DIAMETERS_M
        for clock in CLOCK_CLASSES
        for environment in ENVIRONMENTS
        for wrong_peak_rate in WRONG_PEAK_RATES
        if clock == "gps" or environment in ("exact", "all")
    ]


def slices(rows: list[tuple[OutlierSceneSpec, list[dict]]]):
    for rate in WRONG_PEAK_RATES:
        with_rate = [row for row in rows if row[0].wrong_peak_rate == rate]
        name = f"{rate:.0%} wrong"
        yield f"{name}, all", with_rate
        for field in ("geometry", "diameter_m", "clock", "environment"):
            for value in dict.fromkeys(getattr(spec, field) for spec, _ in with_rate):
                yield f"{name}, {field}={value}", [row for row in with_rate if getattr(row[0], field) == value]
        for geometry in GEOMETRIES:
            for diameter_m in SITE_DIAMETERS_M:
                yield f"{name}, {geometry} {diameter_m} m, all errors", [
                    row for row in with_rate if (row[0].geometry, row[0].diameter_m, row[0].environment) == (geometry, diameter_m, "all")
                ]


def ratio_with_interval(statistic: Callable[[np.ndarray], np.ndarray], mode_m: np.ndarray, off_m: np.ndarray, picks: np.ndarray):
    """``statistic`` works on the last axis; the scenes are paired, so both sides share the draw."""
    draws = statistic(mode_m[picks]) / statistic(off_m[picks])
    return float(statistic(mode_m) / statistic(off_m)), *map(float, np.percentile(draws, (2.5, 97.5)))


STATISTICS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "mean": lambda errors_m: np.exp(np.mean(np.log(errors_m), axis=-1)),
    "median": lambda errors_m: np.median(errors_m, axis=-1),
    "p90": lambda errors_m: np.percentile(errors_m, 90, axis=-1),
}


def report(rows: list[tuple[OutlierSceneSpec, list[dict]]], modes: tuple[str, ...]) -> None:
    print(
        "error ratio to off [95 % interval] of the geometric mean, median and p90; inside stated 95 %; "
        "calls that end as a position / a bearing / nothing; median / p90 bearing error of those reported"
    )
    for name, members in slices(rows):
        picks = np.random.default_rng(0).integers(0, len(members), (BOOTSTRAP_DRAWS, len(members)))
        error_m = np.array([[solve["error_m"] + ERROR_FLOOR_M for solve in solves] for _, solves in members])
        print(f"{name} ({len(members)} scenes)")
        for index, mode in enumerate(modes):
            chosen = [solves[index] for _, solves in members]
            outcomes = [solve["outcome"] for solve in chosen]
            bearing_deg = [solve["bearing_error_deg"] for solve in chosen if solve["outcome"] != "nothing"]
            line = f"  {mode:14s}{np.median(error_m[:, index]):7.1f} m /{np.percentile(error_m[:, index], 90):6.0f} m"
            worse = []
            for label, statistic in STATISTICS.items():
                ratio, low, high = ratio_with_interval(statistic, error_m[:, index], error_m[:, 0], picks)
                line += f"  {ratio:.2f} [{low:.2f}, {high:.2f}]"
                worse += [label] * (high > WORSE_LIMIT or (members[0][0].wrong_peak_rate == 0.0 and low > HONEST_WORSE_LIMIT))
            line += f"  {np.mean([solve['inside_95'] for solve in chosen]):.3f}"
            line += "  " + " / ".join(str(outcomes.count(outcome)) for outcome in ("position", "bearing", "nothing"))
            line += f"  {np.median(bearing_deg):.1f} / {np.percentile(bearing_deg, 90):.0f} deg"
            print(f"{line}{'  FAILS ' + ' '.join(worse) if worse else ''}")


def report_times(specs: list[OutlierSceneSpec]) -> None:
    modes = ("off", "refit")
    rows = [(spec, solves) for spec in specs if (solves := solve_scene(spec, modes)) is not None]
    print("solve time ms: median / p95 / max")
    for rate in WRONG_PEAK_RATES:
        for geometry in GEOMETRIES:
            chosen = [solves for spec, solves in rows if (spec.wrong_peak_rate, spec.geometry) == (rate, geometry)]
            for index, mode in enumerate(modes):
                times_ms = 1_000.0 * np.array([solves[index]["elapsed_s"] for solves in chosen])
                print(f"{rate:.0%} wrong, {geometry}, {mode}: {np.median(times_ms):.0f} / {np.percentile(times_ms, 95):.0f} / {times_ms.max():.0f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-seed", type=int, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--modes", nargs="+", choices=tuple(MODES)[1:], default=tuple(MODES)[1:])
    parser.add_argument("--time", action="store_true")
    arguments = parser.parse_args()
    specs = scene_specs(arguments.first_seed, arguments.seeds)
    if arguments.time:
        report_times(specs)
        return
    modes = ("off", *arguments.modes)
    with ProcessPoolExecutor(arguments.workers) as pool:
        solved = list(pool.map(solve_scene, specs, [modes] * len(specs), chunksize=8))
    rows = [(spec, solves) for spec, solves in zip(specs, solved, strict=True) if solves is not None]
    print(json.dumps({"scenes": len(rows), "unsolved": len(specs) - len(rows)}))
    report(rows, modes)


if __name__ == "__main__":
    main()
