#!/usr/bin/env python3
"""Phone alignment error against simulated truth, over many seeds.

    python scripts/measure_phone_alignment.py --seeds 40 --processes 4

Runs the acceptance session of ``tests/phone_alignment_session_simulator.py``
(three phones with 50 ppm drift and unknown clock offsets, noise, reflections, a
missed sweep, a late phone, two tetras) and prints how large the clock error is
and how often it stays inside its stated uncertainty. Everything the stated
accuracies leave open (tape, tetra positions, air, own path) is drawn per seed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from minimappr.calibration.bundle import load_bundle  # noqa: E402
from minimappr.calibration.phone_alignment.clock_position_solve import SessionSolution  # noqa: E402
from minimappr.calibration.phone_alignment.session_alignment import align_session  # noqa: E402
from minimappr.calibration.phone_alignment.session_description import load_session_file  # noqa: E402
from tests.phone_alignment_session_simulator import SimulatedTruth, acceptance_setup, simulate_session  # noqa: E402

_SIGMA_95_PERCENT = 1.96


def measure_seed(seed: int) -> dict:
    """Clock error of each phone at the first, middle and last sweep it heard."""
    with tempfile.TemporaryDirectory(prefix="phone-alignment-") as folder:
        session_path, truth = simulate_session(Path(folder), acceptance_setup(seed), seed)
        bundle_path, entries = load_session_file(session_path)
        try:
            alignment = align_session(load_bundle(bundle_path), entries)
        except ValueError as exc:
            return {"seed": seed, "failure": str(exc), "phones": []}
    phones = [
        {
            "phone_id": phone_id,
            "clock_is_determined": phone.clock_is_determined,
            "clock_is_checked": phone.clock_is_checked,
            **clock_errors_at_heard_sweeps(alignment.solution, phone_id, truth),
        }
        for phone_id, phone in alignment.solution.phones.items()
    ]
    return {"seed": seed, "failure": None, "unaligned": alignment.unaligned_reason_by_phone, "phones": phones}


def clock_errors_at_heard_sweeps(solution: SessionSolution, phone_id: str, truth: SimulatedTruth) -> dict[str, dict]:
    """Error and stated error at the first, middle and last sweep, each on its own capture stretch's clock."""
    clock = solution.phones[phone_id].clock
    heard = sorted(
        (item.time_s * clock.sample_rate_hz, item.segment) for item in solution.arrivals_used if item.receiver_id == phone_id
    )
    errors = {}
    for name, (sample, segment) in (("first", heard[0]), ("middle", heard[len(heard) // 2]), ("last", heard[-1])):
        error_s = float(clock.time_at_sample(sample, segment)) - float(truth.phone_time_s(phone_id, sample))
        errors[name] = {"error_us": error_s * 1e6, "std_us": clock.std_at_sample(sample, segment) * 1e6}
    return errors


def summary(results: list[dict]) -> dict:
    report: dict = {
        "sessions": len(results),
        "failed_sessions": {item["seed"]: item["failure"] for item in results if item["failure"]},
        "unaligned_phones": sum(len(item.get("unaligned", {})) for item in results),
    }
    solved = [phone for item in results for phone in item["phones"]]
    # An undetermined clock states a huge error, which would count as covered.
    phones = [phone for phone in solved if phone["clock_is_determined"]]
    report["undetermined_clocks"] = len(solved) - len(phones)
    if not phones:
        return report
    for name in ("first", "middle", "last"):
        error = np.abs([phone[name]["error_us"] for phone in phones])
        std = np.asarray([phone[name]["std_us"] for phone in phones])
        report[name] = {
            "clocks": len(phones),
            "median_error_us": float(np.median(error)),
            "p95_error_us": float(np.percentile(error, 95)),
            "median_stated_1_sigma_us": float(np.median(std)),
            "coverage_1_sigma": float(np.mean(error <= std)),
            "coverage_95_percent": float(np.mean(error <= _SIGMA_95_PERCENT * std)),
            "largest_error_in_sigma": float(np.max(error / std)),
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=40)
    parser.add_argument("--processes", type=int, default=4)
    parser.add_argument("--json", type=Path, help="also write every phone's numbers here")
    arguments = parser.parse_args(argv)
    with Pool(arguments.processes) as pool:
        results = pool.map(measure_seed, range(arguments.seeds), chunksize=1)
    report = summary(results)
    print(json.dumps(report, indent=2))
    if arguments.json is not None:
        arguments.json.write_text(json.dumps({"summary": report, "sessions": results}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
