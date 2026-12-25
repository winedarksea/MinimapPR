"""Would TDOA pair weights that follow the real timing error beat weight = pair quality?

``pairs``: GCC-PHAT every microphone pair of random scenes (``tests/pair_weight_scenes.py``)
and tabulate the timing error against the pair quality Q, for same-node and cross-node pairs.

``solve``: solve other scenes with each weight curve, on the same audio and the
same pair delays, through both ingest paths:

* ``direct``: ``LocalizationEngine.localize`` (pairs, node bearings, level ratios).
  Three sensors go to ``localize_2d`` (path ``planar``), which ignores Q today.
* ``sidecar``: ``solve_localization_from_rust_tdoas`` on every pair. The delays come
  from the Python GCC-PHAT, a tested port of the sidecar's; the SRP direction, a
  very weak prior, is replaced by an unweighted plane-wave fit.
* ``height``: ``solve_height_constrained_from_rust_tdoas`` for three point nodes.

``--rust`` repeats the Cartesian solves with the Rust solver (``minimappr_py``).
A "curve" ``{"outlier_scale_s": seconds}`` keeps today's weights and changes the solver's
outlier scale instead; ``--baseline-outlier-scale-s 0`` compares it with plain least squares.
``--site-errors`` gives the solver a wrong sound speed and wrong node positions, and adds wind.
``report`` prints paired differences with 95 % bootstrap intervals over scenes.
``e8`` does the same for two or more ``--calls`` files of the ``point_network_bakeoff``
example, today's first; ``curves`` prints its ``--pair-quality-curve`` argument per curve.
Product code is patched while a curve is active, never changed.

    python scripts/measure_pair_timing_weights.py pairs --seeds 40 --curves curves.json
    python scripts/measure_pair_timing_weights.py solve --seeds 30 --first-seed 1000 --curves curves.json --json solve.json
    python scripts/measure_pair_timing_weights.py report solve.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from minimappr.config import Settings  # noqa: E402
from minimappr.core import cartesian_tdoa, height_constrained_localization, localization, rust_tdoa_solve  # noqa: E402
from minimappr.core import tdoa_measurements  # noqa: E402
from minimappr.core.clock_correlation_covariance import SensorClockOffsetUncertainty  # noqa: E402
from minimappr.core.height_constrained_ingest import gcc_phat_engine  # noqa: E402
from minimappr.core.height_constrained_localization import HeightConstrainedSolveRequest  # noqa: E402
from minimappr.core.height_constrained_localization_settings import height_constrained_solver_config_from_settings  # noqa: E402
from minimappr.core.localization_band_policy import solve_pair_front_ends  # noqa: E402
from minimappr.core.localization_dispatch import build_localizer_from_settings  # noqa: E402
from minimappr.core.node_position_covariance import NodePositionUncertainty  # noqa: E402
from minimappr.core.pair_timing_uncertainty import (  # noqa: E402
    inverse_variance_pair_weight,
    pair_timing_uncertainty_seconds,
    solver_reference_time_std_seconds,
)
from minimappr.core.tdoa_measurements import measure_pair_tdoas, normalized_pair_quality  # noqa: E402
from tests.pair_weight_report import TODAY, compare_e8_calls, report  # noqa: E402
from tests.pair_weight_scenes import (  # noqa: E402
    CLOCK_CLASSES,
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

EVERY_PAIR = 10_000
REFERENCE_STD_S = solver_reference_time_std_seconds(SAMPLE_RATE_HZ, Settings().gcc_phat_interp_factor)
# A delay this far off points at a different sound or cycle, not at timing noise.
GROSS_ERROR_S = 1.0e-3
MINIMUM_BIN_COUNT = 50
QUALITY_EDGES = (0.0, 0.52, 0.55, 0.58, 0.61, 0.64, 0.68, 0.72, 0.76, 0.80, 0.85, 0.90, 1.001)


# ---- measured pairs -------------------------------------------------------------------------


def engine() -> localization.LocalizationEngine:
    return gcc_phat_engine(build_localizer_from_settings(Settings()))


def all_pair_measurements(scene: PairWeightScene, solver: localization.LocalizationEngine) -> list:
    sensor_ids = sorted(scene.sensor_positions)
    with mock.patch.object(tdoa_measurements, "MAX_SELECTED_PAIR_COUNT", EVERY_PAIR):
        return measure_pair_tdoas(
            sensor_positions=scene.sensor_positions,
            sensor_windows=scene.sensor_windows,
            sensor_ids=sensor_ids,
            sample_rate_hz=SAMPLE_RATE_HZ,
            sound_speed_mps=SOUND_SPEED_MPS,
            max_tau_s=solver.max_tau_s,
            interpolation_factor=solver.interp_factor,
            sensor_timing_uncertainty_seconds=scene.sensor_clock_std_s,
            gcc_phat_function=localization.gcc_phat,
            sensor_node_ids=scene.sensor_node_ids,
            cross_node_tdoa_enabled=solver.cross_node_tdoa_enabled,
            cross_node_clock_search_margin=solver.cross_node_clock_search_margin,
            pair_front_ends=solve_pair_front_ends(
                solver.band_policy, scene.sensor_positions, sensor_ids, scene.sensor_node_ids, SOUND_SPEED_MPS
            ),
        )


def pair_rows(spec: SceneSpec) -> list[dict]:
    scene = draw_scene(spec)
    return [
        {
            "same_node": scene.sensor_node_ids[m.sensor_a] == scene.sensor_node_ids[m.sensor_b],
            "q": m.correlation_peak,
            "error_s": m.tdoa_seconds - scene.true_tdoa_s(m.sensor_a, m.sensor_b),
            "snr_db": min(scene.sensor_snr_db[m.sensor_a], scene.sensor_snr_db[m.sensor_b]),
            "baseline_m": float(np.linalg.norm(scene.sensor_positions[m.sensor_a] - scene.sensor_positions[m.sensor_b])),
            "kind": scene.source_kind,
            "echoes": scene.echoes,
            "layout": spec.layout,
            "seed": spec.seed,
        }
        for m in all_pair_measurements(scene, engine())
    ]


def is_gross_error(row: dict) -> bool:
    return abs(row["error_s"]) > min(GROSS_ERROR_S, 0.5 * row["baseline_m"] / SOUND_SPEED_MPS)


def core_error_std_s(rows: list[dict]) -> float:
    """Robust spread of the errors that are timing noise."""
    return 1.4826 * float(np.median([abs(row["error_s"]) for row in rows if not is_gross_error(row)]))


def capped_rms_error_s(rows: list[dict]) -> float:
    """RMS error, gross errors included at ``GROSS_ERROR_S``."""
    return float(np.sqrt(np.mean([min(abs(row["error_s"]), GROSS_ERROR_S) ** 2 for row in rows])))


# ---- weight curves --------------------------------------------------------------------------

# A curve maps pair quality to the measurement quality handed to
# ``inverse_variance_pair_weight``: reference variance over timing variance. It is
# written as points, {"cross": [[Q, weight], ...], "same": [...]}; "same": null
# keeps today's weight for same-node pairs. Every curve but today's also feeds the
# planar solve, which ignores Q today.
QualityCurve = Callable[[float], float]
# Median quality of cross-node pairs with a clean delay; ``2Q - 1`` is scaled to
# leave their weight as it is.
CLEAN_PAIR_QUALITY = 0.8
MINIMUM_FITTED_WEIGHT = 1.0e-5


def scaled_twice_quality_minus_one() -> list[list[float]]:
    scale = CLEAN_PAIR_QUALITY / (2.0 * CLEAN_PAIR_QUALITY - 1.0)
    floor = tdoa_measurements.MINIMUM_NORMALIZED_PAIR_QUALITY
    return [[float(q), float(np.clip(scale * (2.0 * q - 1.0), floor, 1.0))] for q in np.arange(0.5, 1.001, 0.01)]


def fitted_points(rows: list[dict], error_std_s: Callable[[list[dict]], float]) -> list[list[float]]:
    """Reference variance over error variance per quality bin, never falling as Q rises, at most 1."""
    points = []
    for low, high in zip(QUALITY_EDGES, QUALITY_EDGES[1:]):
        binned = [row for row in rows if low <= row["q"] < high]
        if len(binned) >= MINIMUM_BIN_COUNT:
            weight = (REFERENCE_STD_S / max(error_std_s(binned), REFERENCE_STD_S)) ** 2
            points.append([float(np.median([row["q"] for row in binned])), max(weight, MINIMUM_FITTED_WEIGHT)])
    weights = np.maximum.accumulate([weight for _, weight in points])
    return [[quality, float(weight)] for (quality, _), weight in zip(points, weights)]


def candidate_curves(rows: list[dict]) -> dict[str, dict]:
    """The curves to compare, fitted to the ``pairs`` rows. Same-node errors do not
    depend on Q, so those pairs get one weight, or keep today's."""
    same_node = [row for row in rows if row["same_node"]]
    cross_node = [row for row in rows if not row["same_node"]]
    curves = {"2Q-1": {"cross": scaled_twice_quality_minus_one(), "same": scaled_twice_quality_minus_one()}}
    for label, error_std_s in (("core", core_error_std_s), ("total", capped_rms_error_s)):
        cross_points = fitted_points(cross_node, error_std_s)
        same_weight = (REFERENCE_STD_S / error_std_s(same_node)) ** 2
        curves[f"{label}, one curve"] = {"cross": cross_points, "same": cross_points}
        curves[f"{label}, by pair type"] = {"cross": cross_points, "same": [[0.5, same_weight], [1.0, same_weight]]}
        curves[f"{label}, cross-node only"] = {"cross": cross_points, "same": None}
    return curves


def interpolated(points: list[list[float]] | None) -> QualityCurve:
    """Log-linear between points, constant outside them."""
    if points is None:
        return lambda quality: quality
    qualities, weights = np.asarray(points, dtype=np.float64).T
    return lambda quality: float(np.exp(np.interp(quality, qualities, np.log(weights))))


class CorrelationReplay:
    """Correlates each solve's pairs once: later solves get the same delays back, in call order."""

    def __init__(self) -> None:
        self._correlate = localization.gcc_phat
        self._results: dict[str, list[tuple[float, float]]] = {}
        self.last_quality = 1.0

    @contextmanager
    def for_solve(self, key: str) -> Iterator[None]:
        recorded = self._results.get(key)
        played: list[tuple[float, float]] = []

        def replayed(**kwargs):
            played.append(self._correlate(**kwargs) if recorded is None else recorded[len(played)])
            self.last_quality = played[-1][1]
            return played[-1]

        with mock.patch.object(localization, "gcc_phat", replayed):
            yield
        self._results[key] = played


@contextmanager
def weight_curve(points: dict | None, replay: CorrelationReplay) -> Iterator[None]:
    """Every solver weights its pairs by the curve; ``None`` is today's weighting, untouched."""
    if points is None or "cross" not in points:
        yield
        return
    cross_node, same_node = interpolated(points["cross"]), interpolated(points["same"])

    def curved(pair_quality: float, timing_uncertainty_seconds: float) -> float:
        # Every scene clock states an uncertainty, so only a same-node pair has none.
        return (cross_node if timing_uncertainty_seconds > 0.0 else same_node)(pair_quality)

    def curved_weight(*, measurement_quality: float, timing_uncertainty_seconds: float, **kwargs) -> float:
        return inverse_variance_pair_weight(
            measurement_quality=curved(measurement_quality, timing_uncertainty_seconds),
            timing_uncertainty_seconds=timing_uncertainty_seconds, **kwargs,
        )

    def curved_planar_weight(*, measurement_quality: float, **kwargs) -> float:
        del measurement_quality  # always 1.0: the planar solve ignores Q today
        return curved_weight(measurement_quality=normalized_pair_quality(replay.last_quality), **kwargs)

    patches = [
        mock.patch.object(tdoa_measurements, "inverse_variance_pair_weight", curved_weight),
        mock.patch.object(rust_tdoa_solve, "inverse_variance_pair_weight", curved_weight),
        mock.patch.object(localization, "inverse_variance_pair_weight", curved_planar_weight),
        # Three point nodes: every pair is cross-node. Only its confidence changes besides the weight.
        mock.patch.object(
            height_constrained_localization, "normalized_pair_quality", lambda peak: cross_node(normalized_pair_quality(peak))
        ),
        mock.patch.object(height_constrained_localization, "MINIMUM_PAIR_MEASUREMENT_QUALITY", MINIMUM_FITTED_WEIGHT),
    ]
    for patch in patches:
        patch.start()
    try:
        yield
    finally:
        for patch in reversed(patches):
            patch.stop()


# ---- solves ---------------------------------------------------------------------------------


def _plane_wave_direction(scene: PairWeightScene, measurements: list) -> tuple[float, float, float]:
    rows = [scene.sensor_positions[m.sensor_b] - scene.sensor_positions[m.sensor_a] for m in measurements]
    targets = [SOUND_SPEED_MPS * m.tdoa_seconds for m in measurements]
    direction, *_ = np.linalg.lstsq(np.vstack(rows), np.asarray(targets), rcond=None)
    return tuple(float(axis) for axis in direction)


def _rust_case(kwargs: dict) -> dict:
    """``solve_cartesian_tdoa`` keyword arguments as a ``minimappr_py`` case (no clock terms)."""
    case = {
        key: kwargs[key]
        for key in (
            "sound_speed_mps", "sample_rate_hz", "interpolation_factor", "reference_sensor", "reference_tdoa_s",
            "far_field_initial_range_m", "radial_refinement_enabled", "bearing_observed_obs_floor",
            "curvature_evidence_timing_floor_seconds", "minimum_near_field_range_apertures", "sensor_node_ids",
            "cone_radial_std_floor_m", "network_curvature_guard_enabled", "tdoa_outlier_scale_seconds",
            "sound_speed_uncertainty_fraction",
        )
        if key in kwargs
    }
    as_list = lambda vector: [float(axis) for axis in vector]  # noqa: E731
    fields = lambda item, names: {  # noqa: E731
        name: as_list(value) if isinstance(value := getattr(item, name), np.ndarray) else value for name in names
    }
    case["sensor_positions"] = {sensor_id: as_list(position) for sensor_id, position in kwargs["sensor_positions"].items()}
    case["measurements"] = [
        fields(m, ("sensor_a", "sensor_b", "tdoa_seconds", "correlation_peak", "weight")) for m in kwargs["measurements"]
    ]
    case["bearing_constraints"] = [
        fields(c, ("node_id", "origin_m", "direction", "strength", "quality")) for c in kwargs.get("bearing_constraints") or []
    ]
    case["amplitude_constraints"] = [
        fields(c, ("node_a", "node_b", "origin_a_m", "origin_b_m", "measured_log_amplitude_ratio", "strength"))
        for c in kwargs.get("amplitude_constraints") or []
    ]
    if kwargs.get("node_position_uncertainty") is not None:
        case["node_position_std_m"] = dict(kwargs["node_position_uncertainty"].node_position_std_m)
    if kwargs.get("bearing_prior") is not None:
        case["bearing_prior"] = fields(kwargs["bearing_prior"], ("direction", "strength", "quality"))
    return case


def score(scene: PairWeightScene, position_m, covariance, mode: str | None) -> dict:
    position = np.asarray(position_m, dtype=np.float64)
    centroid = np.mean(list(scene.sensor_positions.values()), axis=0)
    error = position - scene.source_m
    estimated, true = position - centroid, scene.source_m - centroid
    azimuth_error = math.atan2(estimated[1], estimated[0]) - math.atan2(true[1], true[0])
    horizontal_chi2 = None
    if covariance is not None:
        try:
            horizontal_chi2 = float(error[:2] @ np.linalg.solve(np.asarray(covariance)[:2, :2], error[:2]))
        except np.linalg.LinAlgError:
            pass
    return {
        # The reportability gate drops anything past the range envelope.
        "fix": mode == "range_refined" and float(np.linalg.norm(estimated)) <= Settings().localization_max_range_m,
        "horizontal_m": float(np.linalg.norm(error[:2])),
        "error_3d_m": float(np.linalg.norm(error)),
        "azimuth_deg": abs(math.degrees(math.remainder(azimuth_error, 2.0 * math.pi))),
        "chi2": horizontal_chi2,
    }


def solve_rows(spec: SceneSpec, curves: dict[str, dict | None], with_rust: bool) -> list[dict]:
    scene = draw_scene(spec)
    solver = engine()
    sensor_ids = sorted(scene.sensor_positions)
    settings = Settings()
    measurements = all_pair_measurements(scene, solver)
    index = {sensor_id: position for position, sensor_id in enumerate(sensor_ids)}
    pair_tdoas = [
        {
            "ch_a": index[m.sensor_a],
            "ch_b": index[m.sensor_b],
            "lag_seconds": m.tdoa_seconds,
            "confidence": m.correlation_peak,
            "timing_uncertainty_seconds": pair_timing_uncertainty_seconds(
                m.sensor_a, m.sensor_b,
                sensor_node_ids=scene.sensor_node_ids, sensor_timing_uncertainty_seconds=scene.sensor_clock_std_s,
            ),
        }
        for m in measurements
    ]
    steering = _plane_wave_direction(scene, measurements)
    audio = dict(sensor_positions=scene.sensor_positions, sensor_windows=scene.sensor_windows, sample_rate_hz=SAMPLE_RATE_HZ,
                 temperature_c=TEMPERATURE_C, humidity_fraction=HUMIDITY_FRACTION,
                 sensor_timing_uncertainty_seconds=scene.sensor_clock_std_s, sensor_node_ids=scene.sensor_node_ids)
    replay = CorrelationReplay()
    position_std_m = dict.fromkeys(sensor_ids, scene.node_position_std_m)

    def direct():
        with replay.for_solve("direct"):
            return solver.localize(**audio, node_position_std_m=position_std_m)

    def planar():
        with replay.for_solve("planar"):
            return solver.localize_2d(**audio, fixed_z_m=float(scene.source_m[2]))

    def sidecar():
        return rust_tdoa_solve.solve_localization_from_rust_tdoas(
            sensor_positions=scene.sensor_positions, ordered_sensor_ids=sensor_ids, pair_tdoas=pair_tdoas,
            steering_direction=steering, sound_speed_mps=SOUND_SPEED_MPS, sample_rate_hz=SAMPLE_RATE_HZ,
            interpolation_factor=solver.interp_factor, far_field_default_range_m=solver.far_field_default_range_m,
            far_field_max_range_m=solver.far_field_max_range_m, bearing_strength=solver.node_bearing_strength,
            clock_offset_uncertainty=SensorClockOffsetUncertainty.from_sensor_clock_offset_std(
                sensor_node_ids=scene.sensor_node_ids, sensor_clock_offset_std_s=scene.sensor_clock_std_s
            ),
            sensor_node_ids=scene.sensor_node_ids,
            node_position_uncertainty=NodePositionUncertainty.from_sensor_position_std(scene.sensor_node_ids, position_std_m),
            tdoa_outlier_scale_seconds=solver.tdoa_outlier_scale_seconds,
        )

    def height():
        result, _outcome = rust_tdoa_solve.solve_height_constrained_from_rust_tdoas(
            sensor_positions=scene.sensor_positions, ordered_sensor_ids=sensor_ids, pair_tdoas=pair_tdoas,
            request=HeightConstrainedSolveRequest(
                config=height_constrained_solver_config_from_settings(settings), sensor_node_ids=scene.sensor_node_ids,
                sensor_position_std_m=position_std_m, sensor_clock_offset_std_s=scene.sensor_clock_std_s,
            ),
            sound_speed_mps=SOUND_SPEED_MPS, sample_rate_hz=SAMPLE_RATE_HZ, interpolation_factor=solver.interp_factor,
        )
        return result

    paths = {"direct": direct, "sidecar": sidecar}
    if len(sensor_ids) == 3:
        three_nodes = len(set(scene.sensor_node_ids.values())) == 3
        paths = {"planar": planar, "height": height} if three_nodes else {"planar": planar}
    rows = []
    for path, solve in paths.items():
        for name, points in curves.items():
            captured: list[dict] = []
            solve_cartesian = cartesian_tdoa.solve_cartesian_tdoa

            def capturing(**kwargs):
                if points is not None and "outlier_scale_s" in points:
                    kwargs["tdoa_outlier_scale_seconds"] = points["outlier_scale_s"]
                captured.append(kwargs)
                return solve_cartesian(**kwargs)

            row = {**asdict(spec), "kind": scene.source_kind, "clock": scene.clock_class, "echoes": scene.echoes,
                   "aperture_m": scene.aperture_m(), "path": path, "curve": name}
            with weight_curve(points, replay), mock.patch.object(cartesian_tdoa, "solve_cartesian_tdoa", capturing), \
                    mock.patch.object(rust_tdoa_solve, "solve_cartesian_tdoa", capturing):
                try:
                    result = solve()
                except localization.LocalizationError:
                    result = None
            if result is not None:
                row |= score(scene, result.position_m, result.position_covariance_m2, result.range_projection_mode)
            rows.append(row)
            if with_rust and captured:
                import minimappr_py

                solved = minimappr_py.solve_cartesian_tdoa(_rust_case(captured[0]))
                rust_row = {**row, "path": f"{path} (Rust)"}
                if "error" not in solved:
                    rust_row |= score(scene, solved["position_m"], None, solved["range_projection_mode"])
                rows.append(rust_row)
    return rows


# ---- pair errors --------------------------------------------------------------------------------


def print_pair_table(rows: list[dict]) -> None:
    """Error spread and gross-error rate per quality bin; gross = more than 1 ms, or half the pair's own lag range."""
    for same_node in (True, False):
        subset = [row for row in rows if row["same_node"] == same_node]
        print(f"\n{'same-node' if same_node else 'cross-node'} pairs: {len(subset)}")
        print("| Q | pairs | median SNR dB | core std us | core std / ref | RMS us (gross capped) | gross % |")
        print("|---|---|---|---|---|---|---|")
        for low, high in zip(QUALITY_EDGES, QUALITY_EDGES[1:]):
            binned = [row for row in subset if low <= row["q"] < high]
            if len(binned) < MINIMUM_BIN_COUNT:
                continue
            core, rms = core_error_std_s(binned), capped_rms_error_s(binned)
            print(
                f"| {low:.2f}-{min(high, 1.0):.2f} | {len(binned)} | {np.median([row['snr_db'] for row in binned]):.0f} "
                f"| {core * 1e6:.1f} | {core / REFERENCE_STD_S:.1f} | {rms * 1e6:.0f} | {100 * np.mean([is_gross_error(row) for row in binned]):.1f} |"
            )


# ---- command line ---------------------------------------------------------------------------


def _specs(arguments: argparse.Namespace) -> list[SceneSpec]:
    layouts = arguments.layouts or list(LAYOUTS)
    return [
        SceneSpec(layout, range_band, snr_band, seed, site_errors=arguments.site_errors, clock_class=arguments.clock)
        for seed in range(arguments.first_seed, arguments.first_seed + arguments.seeds)
        for layout in layouts
        for range_band in LAYOUTS[layout].range_bands_m
        for snr_band in SNR_BANDS_DB
    ]


def _solve_task(task: tuple[SceneSpec, dict, bool]) -> list[dict]:
    return solve_rows(*task)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("pairs", "solve", "report", "e8", "curves"))
    parser.add_argument("inputs", nargs="*", type=Path, help="report: the solve step's JSON; e8: the --calls files")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--layouts", nargs="*")
    parser.add_argument("--curves", type=Path, help="pairs: write the fitted curves here; solve: the curves to compare")
    parser.add_argument("--baseline-outlier-scale-s", type=float, help="solve: the baseline's outlier scale, if not the default")
    parser.add_argument("--site-errors", action="store_true")
    parser.add_argument("--clock", choices=CLOCK_CLASSES, help="one clock class for every scene")
    parser.add_argument("--rust", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--slices", nargs="*", default=("range_band", "snr_band", "range_band+snr_band", "clock", "layout", "echoes", "kind"))
    arguments = parser.parse_args()
    if arguments.step == "report":
        report([row for path in arguments.inputs for row in json.loads(path.read_text())], tuple(arguments.slices))
        return
    if arguments.step == "e8":
        compare_e8_calls(arguments.inputs)
        return
    curves = json.loads(arguments.curves.read_text()) if arguments.curves and arguments.step != "pairs" else {}
    if arguments.step == "curves":
        for name, points in curves.items():
            print(name, ",".join(f"{quality:.4f}:{weight:.3g}" for quality, weight in points["cross"]), sep="\t")
        return
    baseline = None if arguments.baseline_outlier_scale_s is None else {"outlier_scale_s": arguments.baseline_outlier_scale_s}
    curves = {TODAY: baseline, **curves}
    specs = _specs(arguments)
    with ProcessPoolExecutor(arguments.workers) as pool:
        if arguments.step == "pairs":
            batches = pool.map(pair_rows, specs, chunksize=8)
        else:
            batches = pool.map(_solve_task, [(spec, curves, arguments.rust) for spec in specs], chunksize=4)
        rows = [row for batch in batches for row in batch]
    if arguments.json:
        arguments.json.write_text(json.dumps(rows))
    if arguments.step == "pairs":
        print_pair_table(rows)
        if arguments.curves:
            arguments.curves.write_text(json.dumps(candidate_curves(rows), indent=1))
    else:
        report(rows, tuple(arguments.slices))


if __name__ == "__main__":
    main()
