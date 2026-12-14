#!/usr/bin/env python3
"""Python-vs-Rust scorecard for mirrored minimappr-core modules (plan item 0.3).

For each mirrored pair (Cartesian TDOA solver, single-window SRP-PHAT, onset
clustering) it runs both languages on the same seeded ground-truth cases and
reports four axes: accuracy (median / p90 error, coverage), latency (in-process
p50 / p99 per language, plus the production call: in-process for Python, the
sidecar oracle subprocess round trip for Rust until a pyo3 binding exists),
reliability (NaN, errors, non-convergence, degraded results) and envelope (E5
range-matrix cells passed at the estimator level). A Python mirror may be
retired only when Rust is >= Python on all four.

    python scripts/core_vs_python_scorecard.py            # full run, release sidecar
    python scripts/core_vs_python_scorecard.py --quick    # a few cases, no E5 envelope
    python scripts/core_vs_python_scorecard.py --json out.json

Helpers live in ``tests/core_scorecard_*.py``.
"""

from __future__ import annotations

import argparse
import datetime
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests import core_scorecard_cartesian, core_scorecard_onset, core_scorecard_srp  # noqa: E402
from tests.core_scorecard_common import json_report, markdown_report, sidecar_binary  # noqa: E402
from tests.core_scorecard_scenes import e5_cell_scenes  # noqa: E402

PAIRS = ("cartesian", "srp", "onset")
FULL = {"cartesian": 40, "srp": 30, "onset": 15, "repeats": 3}
QUICK = {"cartesian": 2, "srp": 1, "onset": 1, "repeats": 1}
QUICK_E5_CELL_IDS = {"10m-single_tetra-gps_locked-gps", "10m-four_node_spread-gps_locked-gps"}


def _git_head() -> str:
    completed = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return completed.stdout.strip() or "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="few cases, two E5 cells (test mode)")
    parser.add_argument("--pairs", default=",".join(PAIRS), help=f"comma list of {PAIRS}")
    parser.add_argument("--profile", choices=("release", "debug"), default="release", help="sidecar build profile")
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--no-envelope", action="store_true", help="skip the E5 envelope")
    parser.add_argument("--json", type=Path, help="also write the full JSON report here")
    parser.add_argument("--machine", default=platform.machine(), help="machine label for the header")
    args = parser.parse_args(argv)
    sizes = QUICK if args.quick else FULL
    pairs = [pair.strip() for pair in args.pairs.split(",") if pair.strip()]
    unknown = set(pairs) - set(PAIRS)
    if unknown:
        parser.error(f"unknown pairs {sorted(unknown)}")

    binary = sidecar_binary(args.profile)
    e5_cells = None
    if not args.no_envelope and {"cartesian", "srp"} & set(pairs):
        e5_cells = e5_cell_scenes(QUICK_E5_CELL_IDS if args.quick else None)
    reports = []
    if "cartesian" in pairs:
        reports.append(core_scorecard_cartesian.run_pair(
            binary, cases_per_layout=sizes["cartesian"], repeats=sizes["repeats"], seed=args.seed, e5_cells=e5_cells,
        ))
    if "srp" in pairs:
        reports.append(core_scorecard_srp.run_pair(
            binary, cases_per_layout=sizes["srp"], repeats=sizes["repeats"], seed=args.seed, e5_cells=e5_cells,
        ))
    if "onset" in pairs:
        reports.append(core_scorecard_onset.run_pair(
            binary, cases_per_layout=sizes["onset"], repeats=sizes["repeats"], seed=args.seed,
        ))

    metadata = {
        "date": datetime.date.today().isoformat(),
        "machine": args.machine,
        "commit": _git_head(),
        "sidecar_profile": args.profile,
        "quick": args.quick,
        "seed": args.seed,
        "repeats": sizes["repeats"],
    }
    header = (
        f"Scorecard {metadata['date']}, {metadata['machine']}, commit {metadata['commit']}, "
        f"sidecar {args.profile}, seed {args.seed}, {sizes['repeats']} timing repeats per case"
        + (" (QUICK: not a verdict)" if args.quick else "")
    )
    print(markdown_report(reports, header))
    if args.json:
        args.json.write_text(json_report(reports, metadata), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
