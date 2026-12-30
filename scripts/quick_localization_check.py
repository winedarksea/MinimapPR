#!/usr/bin/env python3
"""Does a change to localization help? Two builds on the same scenes, in about a minute.

OLD and NEW are git revisions, or directories holding a ``minimappr`` package (for
uncommitted work: give the checkout itself). Each build solves through its own
``build_localizer_from_settings``; the scenes and the scoring are this checkout's
(``scripts/quick_check_scenes.py``, ``scripts/quick_check_verdict.py``).

    python scripts/quick_localization_check.py HEAD .
    python scripts/quick_localization_check.py main . --fresh-seeds      # for a final claim
    python scripts/quick_localization_check.py HEAD HEAD --record        # add HEAD to the history
    python scripts/quick_localization_check.py . --self-test             # are broken builds caught?

Fixed seeds are for daily use; a change tuned until it passes on them should be confirmed
with ``--fresh-seeds``. Exit code 1 on "worse" (or a failed self-test).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime
import io
import multiprocessing
import os
import pickle
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Every solve runs in a pool of processes; BLAS threads inside them cost many times the CPU they
# save. Set before NumPy is imported, which is when the libraries read it.
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.quick_check_scenes import render_scenes  # noqa: E402
from scripts.quick_check_verdict import (  # noqa: E402
    UNPROVEN,
    WORSE,
    headline_numbers,
    judge,
    print_report,
    scored_rows,
    swapped_labels,
)
from scripts.solver_route import ALGORITHM_CHOICES, ALGORITHM_HELP  # noqa: E402

WORKER = ROOT / "scripts" / "quick_check_solve_worker.py"
HISTORY = ROOT / "docs" / "localization_quick_check_history.csv"
DAILY_FIRST_SEED = 71_000
DAILY_SEEDS = 5
DEFAULT_WORKERS = 10
# Label permutations behind the self-test's false alarm rate.
FALSE_ALARM_TRIALS = 100
# (broken variant, solver forced for both sides). Only gcc_phat keeps the position term on every
# build that has a dispatcher, so its removal is shown against that solver.
SELF_TEST_VARIANTS = (("swapped channels", None), ("turned node", None), ("wrong peak", None), ("no position term", "gcc_phat"))
HISTORY_NOTES = (
    "# One line per revision, solver and seeds, from scripts/quick_localization_check.py --record.",
    "# Shares are 0-1; inside/outside = source within the convex hull of the nodes (or not); one_node = no network.",
    "# coverage = share of 95 % regions of positions that hold the truth. 'production' = the dispatcher picks the solver.",
    "# Rows are comparable only with equal solver, first_seed, seeds, and the same scene code.",
)


def _git(*arguments: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", "-C", str(cwd), *arguments], capture_output=True, check=True, text=True).stdout.strip()


@contextlib.contextmanager
def build_tree(name: str) -> Iterator[tuple[Path, str]]:
    """(directory holding that build's ``minimappr``, its label). A revision is exported to a
    temporary directory, which is removed afterwards."""
    directory = Path(name)
    if directory.is_dir():
        if not (directory / "minimappr").is_dir():
            raise SystemExit(f"{name}: no minimappr package in it")
        try:
            label = _git("rev-parse", "--short", "HEAD", cwd=directory)
            if _git("status", "--porcelain", "--", "minimappr", cwd=directory):
                label += "+changes"
        except subprocess.CalledProcessError:
            label = directory.resolve().name
        yield directory.resolve(), label
        return
    label = _git("rev-parse", "--short", f"{name}^{{commit}}")
    archive = subprocess.run(["git", "-C", str(ROOT), "archive", label, "minimappr"], capture_output=True, check=True).stdout
    exported = Path(tempfile.mkdtemp(prefix="quick-check-build-"))
    try:
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(exported, filter="data")
        yield exported, label
    finally:
        shutil.rmtree(exported)


def solve_scenes(tree: Path, scenes: Path, algorithm: str | None, broken: str | None, workers: int) -> dict:
    """One worker process tree per build, with that build alone on PYTHONPATH."""
    environment = {key: value for key, value in os.environ.items() if not key.startswith("MINIMAPPR_")}
    environment["PYTHONPATH"] = str(tree)
    with tempfile.NamedTemporaryFile(prefix="quick-check-results-", suffix=".pkl") as out:
        command = [sys.executable, str(WORKER), "--tree", str(tree), "--scenes", str(scenes), "--out", out.name, "--workers", str(workers)]
        command += ["--algorithm", algorithm] if algorithm else []
        command += ["--broken", broken] if broken else []
        subprocess.run(command, env=environment, check=True)
        return pickle.loads(Path(out.name).read_bytes())


def record(label: str, solver: str, first_seed: int, seeds: int, numbers: dict, history: Path = HISTORY) -> None:
    """Adds the line, or replaces the one of the same revision, solver and seeds."""
    key = {"revision": label, "solver": solver, "first_seed": str(first_seed), "seeds": str(seeds)}
    rows = []
    if history.exists():
        lines = [line for line in history.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
        rows = [row for row in csv.DictReader(lines) if any(row[name] != value for name, value in key.items())]
    row = {"date": datetime.date.today().isoformat(), **key, **{name: "" if value is None else value for name, value in numbers.items()}}
    fields = list(dict.fromkeys(name for entry in (*rows, row) for name in entry))
    with history.open("w", encoding="utf-8", newline="") as stream:
        stream.write("".join(f"{note}\n" for note in HISTORY_NOTES))
        writer = csv.DictWriter(stream, fields, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows([*rows, row])


def describe_solvers(label: str, rows: list[dict]) -> str:
    counts = Counter(row["solver"] or "no solution" for row in rows)
    return f"{label}: " + ", ".join(f"{name} {count}" for name, count in counts.most_common())


def compare(old: Path, new: Path, scenes: list, directory: Path, arguments: argparse.Namespace) -> tuple[str, list[dict], list[dict]]:
    old_rows = scored_rows(scenes, solve_scenes(old, directory, arguments.algorithm, None, arguments.workers))
    new_rows = scored_rows(scenes, solve_scenes(new, directory, arguments.algorithm, None, arguments.workers))
    verdict, judged = judge(old_rows, new_rows)
    print(describe_solvers("old solvers", old_rows))
    print(describe_solvers("new solvers", new_rows))
    print_report(old_rows, new_rows, verdict, judged)
    return verdict, old_rows, new_rows


def self_test(old: Path, new: Path, scenes: list, directory: Path, arguments: argparse.Namespace) -> bool:
    """Broken builds must be worse; an unchanged one must not."""
    solved: dict[tuple, list[dict]] = {}

    def rows_of(tree: Path, algorithm: str | None, broken: str | None = None) -> list[dict]:
        key = tree, algorithm, broken
        if key not in solved:
            solved[key] = scored_rows(scenes, solve_scenes(tree, directory, algorithm, broken, arguments.workers))
        return solved[key]

    passed = True

    def check(title: str, expected: str, old_rows: list[dict], new_rows: list[dict]) -> None:
        nonlocal passed
        verdict, judged = judge(old_rows, new_rows)
        ok = verdict == expected
        passed &= ok
        print(f"\n=== {title}: {verdict} (expected {expected}) {'ok' if ok else 'FAILED'}")
        print_report(old_rows, new_rows, verdict, judged)

    for broken, algorithm in SELF_TEST_VARIANTS:
        algorithm = algorithm or arguments.algorithm
        check(f"broken: {broken}", WORSE, rows_of(new, algorithm), rows_of(new, algorithm, broken))
    again = scored_rows(scenes, solve_scenes(old, directory, arguments.algorithm, None, arguments.workers))
    check("old against old, solved twice", UNPROVEN, again, rows_of(old, arguments.algorithm))
    # Two runs that differ only by chance, so the paired differences are real but mean nothing.
    first = rows_of(new, arguments.algorithm, "jitter 1")
    second = rows_of(new, arguments.algorithm, "jitter 2")
    check("two runs that differ by noise 30 dB down", UNPROVEN, first, second)
    rng = np.random.default_rng(0)
    false_alarms = Counter(judge(*swapped_labels(first, second, rng))[0] for _ in range(FALSE_ALARM_TRIALS))
    calls = FALSE_ALARM_TRIALS - false_alarms[UNPROVEN]
    print(f"\nfalse alarms: {calls} of {FALSE_ALARM_TRIALS} label swaps of the noise pair were called better or worse")
    print("SELF-TEST PASSED" if passed else "SELF-TEST FAILED")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", help="git revision or directory")
    parser.add_argument("new", nargs="?", help="git revision or directory; with --self-test it defaults to OLD")
    parser.add_argument("--algorithm", choices=ALGORITHM_CHOICES, help="both builds: " + ALGORITHM_HELP)
    parser.add_argument("--seeds", type=int, default=DAILY_SEEDS)
    seed_choice = parser.add_mutually_exclusive_group()
    seed_choice.add_argument("--first-seed", type=int, default=DAILY_FIRST_SEED)
    seed_choice.add_argument("--fresh-seeds", action="store_true", help="seeds nobody has tuned to")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--record", action="store_true", help=f"add NEW's numbers to {HISTORY.relative_to(ROOT)}")
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()
    if arguments.new is None:
        if not arguments.self_test:
            parser.error("NEW is needed")
        arguments.new = arguments.old
    if arguments.fresh_seeds:
        arguments.first_seed = 100_000 + secrets.randbelow(900_000)
    started = time.monotonic()
    with build_tree(arguments.old) as (old, old_label), build_tree(arguments.new) as (new, new_label), \
            tempfile.TemporaryDirectory(prefix="quick-check-scenes-") as temporary:
        directory = Path(temporary)
        with ProcessPoolExecutor(arguments.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            scenes = render_scenes(arguments.first_seed, arguments.seeds, directory, pool)
        solver = arguments.algorithm or "production"
        print(f"{old_label} -> {new_label}, solver {solver}, seeds {arguments.first_seed}+{arguments.seeds}, {len(scenes)} scenes "
              f"(rendered in {time.monotonic() - started:.0f} s)", flush=True)
        if arguments.self_test:
            passed = self_test(old, new, scenes, directory, arguments)
        else:
            verdict, _, new_rows = compare(old, new, scenes, directory, arguments)
            passed = verdict != WORSE
            if arguments.record:
                record(new_label, solver, arguments.first_seed, arguments.seeds, headline_numbers(new_rows))
                print(f"recorded {new_label} in {HISTORY.relative_to(ROOT)}")
    print(f"{time.monotonic() - started:.0f} s with {arguments.workers} processes")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
