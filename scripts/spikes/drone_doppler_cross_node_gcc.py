"""C8 spike: does a time-scale (Doppler) grid rescue cross-node GCC-PHAT on the drone flyby scenes?

Research only; nothing in production imports this. Results: ``docs/use_case_gate_results.md``
("C8: Doppler-tolerant cross-node correlation").

A source moving at v changes each node's range at its own rate, so the cross-node lag drifts at
``rate = d(tau)/dt`` (up to ~0.09 s/s on ``fast_close``). Inside a window of length T the lag
smears by ``rate * T``: at 0.25 s and 0.05 s/s that is 12 ms, and PHAT's sharp peak is gone.
The variant stretches node a's window about its centre for a grid of rates (coarse, then fine
around the best few) and keeps the rate with the highest peak-to-sidelobe quality.

Rate convention: ``rate`` is d(tau)/d(t_b), the drift per second of node b's arrival time (the
scored truth is the lag of the sound reaching b at the window centre). With that convention the
exact stretch of a's window is ``1 + rate``; with the drift per second of a's time, r_a, the same
stretch is ``1 / (1 - r_a)`` (r_a = rate / (1 + rate)). ``--synthetic-check`` verifies this on an
analytic moving source.

For each node pair (ch0 of each tetra) and window centre (every 0.5 s, the continuous-source
cadence, 0.25 s window) it compares baseline (production ``gcc_phat`` with the cross-node band,
PHAT-beta and taper) against the grid, scores both against the ground-truth lag, then makes a
2-D TDOA fix per window from the pairs that pass a quality gate (z held at the true altitude,
an optimistic proxy for the solver) and counts consecutive fixes within the gate's association
radius as a track proxy.

Usage (renders the scenes from the git-ignored drone dataset, ~1 min, then ~3 min per scene)::

    python scripts/spikes/drone_doppler_cross_node_gcc.py --work-directory <scratch-dir> --scene gate_drone_flyby_fast_close
    python scripts/spikes/drone_doppler_cross_node_gcc.py --synthetic-check
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from minimappr.calibration.bundle import load_bundle
from minimappr.core.localization import gcc_phat
from minimappr.core.localization_band_policy import tukey_taper
from minimappr.sim.drone_flyby_gate_config import ALL_FLYBY_GATE_SCENES, DroneFlybyGateConfig
from minimappr.sim.drone_flyby_scene_preparation import prepare_flyby_scenes


@dataclass(frozen=True)
class SpikeConfig:
    # Production cross-node front end (Settings defaults).
    cross_node_band_hz: tuple[float, float] = (50.0, 11_000.0)
    cross_node_phat_beta: float = 0.7
    cross_node_taper_fraction: float = 0.2
    # Continuous-source family window and cadence.
    window_seconds: float = 0.25
    cadence_seconds: float = 0.5
    scan_start_seconds: float = 4.0
    scan_end_seconds: float = 36.0
    # Time-scale grid over d(tau)/d(t_b): truth peaks at |0.087| on fast_close (25 m/s, 40 m
    # triangle), so 0.10 covers it on both signs with margin.
    rate_max: float = 0.10
    # The quality peak is only about +/-0.0007 wide in rate (0.25 s window, PHAT): a 0.004 coarse
    # step lands up to 0.002 off and reads chance there, so the coarse step must stay <= 0.001.
    coarse_rate_step: float = 0.001
    fine_rate_step: float = 0.0001
    # Refine around this many best coarse rates (a narrow true peak can lose the coarse argmax
    # to a broad false one).
    fine_candidate_count: int = 3
    # Two samples of slack on the physical lag bound.
    max_lag_margin_samples: float = 2.0
    # Scoring.
    correct_lag_tolerance_ms: float = 0.5
    high_doppler_rate: float = 0.005
    quality_gates: tuple[float, ...] = (0.6, 0.62, 0.64)
    # Hybrid rule: take the grid's lag only when its quality reaches this, else the baseline's.
    hybrid_grid_quality_gate: float = 0.62
    association_radius_m: float = 20.0
    fix_grid_half_width_m: tuple[float, float] = (700.0, 400.0)
    fix_grid_step_m: float = 2.0
    emission_time_iterations: int = 20
    truth_rate_half_step_seconds: float = 0.05


METHODS = ("base", "grid", "hybrid")


def trajectory_position(trajectory: list[list[float]], time_s: float) -> np.ndarray:
    times = np.array([point[0] for point in trajectory])
    positions = np.array([point[1:] for point in trajectory])
    return np.array([np.interp(time_s, times, positions[:, axis]) for axis in range(3)])


def emission_time_s(trajectory, node_position, arrival_s, sound_speed_mps, iterations) -> float:
    emitted_s = arrival_s
    for _ in range(iterations):
        emitted_s = arrival_s - np.linalg.norm(trajectory_position(trajectory, emitted_s) - node_position) / sound_speed_mps
    return emitted_s


def truth_lag_s(trajectory, position_a, position_b, arrival_at_b_s, sound_speed_mps, config: SpikeConfig) -> float:
    """``gcc_phat(signal=a, reference=b)`` sign: a's delay for the sound reaching b at ``arrival_at_b_s``."""
    source = trajectory_position(
        trajectory, emission_time_s(trajectory, position_b, arrival_at_b_s, sound_speed_mps, config.emission_time_iterations)
    )
    return (np.linalg.norm(source - position_a) - np.linalg.norm(source - position_b)) / sound_speed_mps


def window_samples(signal, sample_rate_hz, centre_s, window_s) -> np.ndarray:
    half = int(round(window_s * sample_rate_hz / 2))
    centre = int(round(centre_s * sample_rate_hz))
    return signal[centre - half : centre + half].astype(np.float64)


def stretched_window_samples(signal, sample_rate_hz, centre_s, window_s, rate) -> np.ndarray:
    """Signal at ``centre + (t - centre) * (1 + rate)``: removes a lag drifting at ``rate`` per
    second of b's time (module docstring). Needs ``rate * window / 2`` of context outside the
    window (the production window has none)."""
    half = int(round(window_s * sample_rate_hz / 2))
    sample_positions = (centre_s + np.arange(-half, half) / sample_rate_hz * (1.0 + rate)) * sample_rate_hz
    left = np.floor(sample_positions).astype(int)
    fraction = sample_positions - left
    return (1.0 - fraction) * signal[left] + fraction * signal[left + 1]


def baseline_lag(signal_a, signal_b, sample_rate_hz, centre_s, max_lag_s, config: SpikeConfig):
    taper = config.cross_node_taper_fraction
    return gcc_phat(
        tukey_taper(window_samples(signal_a, sample_rate_hz, centre_s, config.window_seconds), taper),
        tukey_taper(window_samples(signal_b, sample_rate_hz, centre_s, config.window_seconds), taper),
        sample_rate_hz,
        max_lag_s,
        band_hz=config.cross_node_band_hz,
        phat_beta=config.cross_node_phat_beta,
    )


def best_lag_over_rates(signal_a, signal_b, sample_rate_hz, centre_s, max_lag_s, rates, config: SpikeConfig):
    taper = config.cross_node_taper_fraction
    reference = tukey_taper(window_samples(signal_b, sample_rate_hz, centre_s, config.window_seconds), taper)
    best_lag_s, best_quality, best_rate = 0.0, -1.0, 0.0
    for rate in rates:
        stretched = tukey_taper(
            stretched_window_samples(signal_a, sample_rate_hz, centre_s, config.window_seconds, rate), taper
        )
        lag_s, quality = gcc_phat(
            stretched, reference, sample_rate_hz, max_lag_s,
            band_hz=config.cross_node_band_hz, phat_beta=config.cross_node_phat_beta,
        )
        if quality > best_quality:
            # The raw lag is that of the sound reaching a at the centre, tau_b / (1 + rate) under a
            # linear drift; (1 + rate) refers it to b's arrival at the centre, the scored truth.
            best_lag_s, best_quality, best_rate = lag_s * (1.0 + rate), quality, rate
    return best_lag_s, best_quality, best_rate


def coarse_rate_qualities(signal_a, signal_b, sample_rate_hz, centre_s, max_lag_s, rates, config: SpikeConfig):
    taper = config.cross_node_taper_fraction
    reference = tukey_taper(window_samples(signal_b, sample_rate_hz, centre_s, config.window_seconds), taper)
    qualities = []
    for rate in rates:
        stretched = tukey_taper(
            stretched_window_samples(signal_a, sample_rate_hz, centre_s, config.window_seconds, rate), taper
        )
        qualities.append(
            gcc_phat(
                stretched, reference, sample_rate_hz, max_lag_s,
                band_hz=config.cross_node_band_hz, phat_beta=config.cross_node_phat_beta,
            )[1]
        )
    return np.array(qualities)


def time_scale_grid_lag(signal_a, signal_b, sample_rate_hz, centre_s, max_lag_s, config: SpikeConfig):
    coarse = np.arange(-config.rate_max, config.rate_max + config.coarse_rate_step / 2, config.coarse_rate_step)
    qualities = coarse_rate_qualities(signal_a, signal_b, sample_rate_hz, centre_s, max_lag_s, coarse, config)
    candidates = coarse[np.argsort(qualities)[::-1][: config.fine_candidate_count]]
    offsets = np.arange(
        -config.coarse_rate_step, config.coarse_rate_step + config.fine_rate_step / 2, config.fine_rate_step
    )
    fine = np.unique(np.round((candidates[:, None] + offsets[None, :]).ravel(), 6))
    return best_lag_over_rates(signal_a, signal_b, sample_rate_hz, centre_s, max_lag_s, fine, config)


def scan_scene(bundle_path: Path, config: SpikeConfig) -> tuple[list[dict], dict]:
    bundle = load_bundle(bundle_path)
    sound_speed_mps = float(bundle.manifest["environment"]["speed_of_sound_mps"])
    drone_events = [event for event in bundle.events if event.get("individual_id") == "drone-1"]
    # Ambient-only: no drone; lags are scored against an arbitrary path (only qualities matter).
    trajectory = drone_events[0]["trajectory_m"] if drone_events else [[0.0, 0.0, 1e4, 0.0], [40.0, 0.0, 1e4, 0.0]]
    nodes = {}
    for node in bundle.manifest["nodes"]:
        audio, sample_rate_hz = bundle.node_audio(node["node_id"])
        nodes[node["node_id"]] = (np.asarray(node["position_m"], float), audio[0].astype(np.float64), sample_rate_hz)
    rows = []
    for node_a, node_b in itertools.combinations(sorted(nodes), 2):
        position_a, signal_a, sample_rate_hz = nodes[node_a]
        position_b, signal_b, _ = nodes[node_b]
        max_lag_s = np.linalg.norm(position_a - position_b) / sound_speed_mps + config.max_lag_margin_samples / sample_rate_hz
        for centre_s in np.arange(config.scan_start_seconds, config.scan_end_seconds, config.cadence_seconds):
            truth_s = truth_lag_s(trajectory, position_a, position_b, centre_s, sound_speed_mps, config)
            step = config.truth_rate_half_step_seconds
            truth_rate = (
                truth_lag_s(trajectory, position_a, position_b, centre_s + step, sound_speed_mps, config)
                - truth_lag_s(trajectory, position_a, position_b, centre_s - step, sound_speed_mps, config)
            ) / (2 * step)
            base_lag_s, base_quality = baseline_lag(signal_a, signal_b, sample_rate_hz, centre_s, max_lag_s, config)
            grid_lag_s, grid_quality, grid_rate = time_scale_grid_lag(
                signal_a, signal_b, sample_rate_hz, centre_s, max_lag_s, config
            )
            rows.append(
                dict(
                    pair=[node_a, node_b], t=float(centre_s), truth_lag_ms=truth_s * 1e3, truth_rate=truth_rate,
                    base_err_ms=(base_lag_s - truth_s) * 1e3, base_q=base_quality,
                    grid_err_ms=(grid_lag_s - truth_s) * 1e3, grid_q=grid_quality, grid_rate=grid_rate,
                )
            )
            use_grid = grid_quality >= config.hybrid_grid_quality_gate
            rows[-1].update(
                hybrid_err_ms=rows[-1]["grid_err_ms" if use_grid else "base_err_ms"],
                hybrid_q=grid_quality if use_grid else base_quality,
            )
    context = dict(
        trajectory=trajectory, sound_speed_mps=sound_speed_mps, has_drone=bool(drone_events),
        node_positions={node_id: value[0].tolist() for node_id, value in nodes.items()},
    )
    return rows, context


def lag_accuracy_summary(rows: list[dict], config: SpikeConfig) -> dict:
    summary = {}
    subsets = {
        "all": rows,
        "high_doppler": [row for row in rows if abs(row["truth_rate"]) >= config.high_doppler_rate],
        "low_doppler": [row for row in rows if abs(row["truth_rate"]) < config.high_doppler_rate],
    }
    for subset_name, subset in subsets.items():
        for method in METHODS:
            if not subset:
                continue
            errors = np.abs([row[f"{method}_err_ms"] for row in subset])
            qualities = np.array([row[f"{method}_q"] for row in subset])
            correct = errors <= config.correct_lag_tolerance_ms
            summary[f"{subset_name}.{method}"] = dict(
                n=len(subset), correct_fraction=float(correct.mean()), median_abs_error_ms=float(np.median(errors)),
                median_quality=float(np.median(qualities)),
                quality_p99_when_wrong=float(np.percentile(qualities[~correct], 99)) if (~correct).any() else None,
            )
    return summary


def truth_rate_distribution(rows: list[dict], config: SpikeConfig) -> dict:
    """|d(tau)/dt| percentiles of the scored pair-windows, split at the high-Doppler threshold."""
    rates = np.abs([row["truth_rate"] for row in rows])
    low = rates[rates < config.high_doppler_rate]
    return dict(
        n=int(rates.size), high_doppler_count=int((rates >= config.high_doppler_rate).sum()),
        max=float(rates.max()) if rates.size else None,
        low_doppler_p50=float(np.percentile(low, 50)) if low.size else None,
        low_doppler_p95=float(np.percentile(low, 95)) if low.size else None,
        low_doppler_max=float(low.max()) if low.size else None,
    )


def fix_track_proxy(rows, context, method, audible_window_s, quality_gate, config: SpikeConfig) -> dict:
    nodes = {node_id: np.array(position) for node_id, position in context["node_positions"].items()}
    half_x, half_y = config.fix_grid_half_width_m
    grid_x, grid_y = np.meshgrid(
        np.arange(-half_x, half_x + 1, config.fix_grid_step_m), np.arange(-half_y, half_y + 1, config.fix_grid_step_m)
    )
    speed = context["sound_speed_mps"]
    fix_count, good_count, longest_run, run, errors = 0, 0, 0, 0, []
    times = sorted({row["t"] for row in rows if audible_window_s[0] <= row["t"] <= audible_window_s[1]})
    reference_node = sorted(nodes)[1]
    for time_s in times:
        passing = [row for row in rows if row["t"] == time_s and row[f"{method}_q"] >= quality_gate]
        if len(passing) < 2:
            run = 0
            continue
        emitted_s = emission_time_s(context["trajectory"], nodes[reference_node], time_s, speed, config.emission_time_iterations)
        truth = trajectory_position(context["trajectory"], emitted_s)
        cost = np.zeros_like(grid_x)
        for row in passing:
            position_a, position_b = nodes[row["pair"][0]], nodes[row["pair"][1]]
            measured_s = (row["truth_lag_ms"] + row[f"{method}_err_ms"]) / 1e3
            range_a = np.sqrt((grid_x - position_a[0]) ** 2 + (grid_y - position_a[1]) ** 2 + (truth[2] - position_a[2]) ** 2)
            range_b = np.sqrt((grid_x - position_b[0]) ** 2 + (grid_y - position_b[1]) ** 2 + (truth[2] - position_b[2]) ** 2)
            cost += ((range_a - range_b) / speed - measured_s) ** 2
        best = np.unravel_index(np.argmin(cost), cost.shape)
        error_m = float(np.hypot(grid_x[best] - truth[0], grid_y[best] - truth[1]))
        fix_count += 1
        errors.append(error_m)
        run = run + 1 if error_m <= config.association_radius_m else 0
        good_count += error_m <= config.association_radius_m
        longest_run = max(longest_run, run)
    return dict(
        windows=len(times), fixes=fix_count, fixes_within_radius=int(good_count),
        longest_consecutive_good_fixes=longest_run, median_fix_error_m=float(np.median(errors)) if errors else None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--work-directory", type=Path)
    parser.add_argument("--synthetic-check", action="store_true", help="verify the stretch/lag convention and exit")
    parser.add_argument("--scene", action="append", choices=[scene.name for scene in ALL_FLYBY_GATE_SCENES])
    parser.add_argument("--output", type=Path, default=None, help="JSON with every row and summary")
    arguments = parser.parse_args()
    config = SpikeConfig()
    if arguments.synthetic_check:
        from drone_doppler_synthetic_check import run_synthetic_check

        run_synthetic_check(config)
        return
    if arguments.work_directory is None:
        parser.error("--work-directory is required unless --synthetic-check")
    scenes = [scene for scene in ALL_FLYBY_GATE_SCENES if not arguments.scene or scene.name in arguments.scene]
    report = {}
    for prepared in prepare_flyby_scenes(scenes, arguments.work_directory, DroneFlybyGateConfig()):
        rows, context = scan_scene(prepared.bundle_path, config)
        audibility = prepared.audibility
        if audibility is not None and audibility.audible_start_ns is not None:
            start_ns = audibility.window_start_ns[0]
            audible_window_s = (
                (audibility.audible_start_ns - start_ns) / 1e9, (audibility.audible_end_ns - start_ns) / 1e9
            )
        else:
            audible_window_s = (config.scan_start_seconds, config.scan_end_seconds)
        audible_rows = [row for row in rows if audible_window_s[0] <= row["t"] <= audible_window_s[1]]
        scene_report = dict(
            audible_window_s=audible_window_s, lag_accuracy=lag_accuracy_summary(audible_rows, config),
            truth_rate_distribution=truth_rate_distribution(audible_rows, config),
        )
        if context["has_drone"]:
            for method in METHODS:
                for gate in config.quality_gates:
                    scene_report[f"fixes.{method}.q{gate}"] = fix_track_proxy(rows, context, method, audible_window_s, gate, config)
        else:
            for method in METHODS:
                qualities = np.array([row[f"{method}_q"] for row in rows])
                scene_report[f"quality.{method}"] = {
                    "median": float(np.median(qualities)),
                    **{f"fraction_at_or_above_{gate}": float((qualities >= gate).mean()) for gate in config.quality_gates},
                }
        report[prepared.scene.name] = scene_report
        print(prepared.scene.name, json.dumps(scene_report, indent=1))
        if arguments.output is not None:
            arguments.output.with_suffix(f".{prepared.scene.name}.rows.json").write_text(json.dumps(rows))
    if arguments.output is not None:
        arguments.output.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
