#!/usr/bin/env python3
"""Run the range matrix with the network curvature guard off and on; one TSV row per run.

    python scripts/run_guard_matrix.py --route direct  --workers 12 --output direct.tsv
    python scripts/run_guard_matrix.py --route sidecar --workers 12 --output sidecar.tsv
    python scripts/run_guard_matrix.py --route direct --cell-set position_error --output extra.tsv
    python scripts/run_guard_matrix.py --route direct --cells 'ntp_timed-hand_measured' --seeds 2 --output trial.tsv
    python scripts/compare_guard_matrix.py direct.tsv

Split a run by --cells or --first-seed into several files if wanted: the comparison takes them
together. The sidecar route starts one app and one sidecar per run. The direct route solves off and
on from one rendering.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Parallel processes with BLAS threads each cost many times the CPU they save. Read at NumPy's import.
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.guard_matrix_rows import (  # noqa: E402
    CELL_SET_MATRIX,
    CELL_SET_POSITION_ERROR,
    GUARD_OFF,
    GUARD_ON,
    ROUTE_DIRECT,
    ROUTE_SIDECAR,
    MatrixRow,
    append_rows,
    write_header,
)
from tests.range_matrix_cells import RangeMatrixCell, all_cells  # noqa: E402
from tests.range_matrix_position_error_cells import position_error_cells  # noqa: E402

PLANNED_SEEDS = {ROUTE_DIRECT: 20, ROUTE_SIDECAR: 10}
# The matrix tests' own noise seed, so the first sidecar run is the known one.
DEFAULT_FIRST_SEED = 5050
DEFAULT_WORKERS = 2
ERROR_TEXT_LENGTH = 300
CELLS_BY_SET = {CELL_SET_MATRIX: all_cells, CELL_SET_POSITION_ERROR: position_error_cells}
BOTH_GUARDS = (GUARD_OFF, GUARD_ON)

# (route, cell set, cell, seed, guard settings to run)
Job = tuple[str, str, RangeMatrixCell, int, tuple[str, ...]]

_direct_route = None


def make_jobs(route: str, cell_set: str, cells: list[RangeMatrixCell], seeds: range) -> list[Job]:
    """Every cell of a seed before the next seed: a stopped run has whole seeds."""
    guard_groups = (BOTH_GUARDS,) if route == ROUTE_DIRECT else tuple((guard,) for guard in BOTH_GUARDS)
    return [(route, cell_set, cell, seed, guards) for seed in seeds for cell in cells for guards in guard_groups]


def _solve_job(job: Job) -> list[MatrixRow]:
    global _direct_route
    route, cell_set, cell, seed, guards = job
    if route == ROUTE_SIDECAR:
        from scripts.guard_matrix_sidecar_route import run_sidecar_cell

        return [run_sidecar_cell(cell_set, cell, seed, guard) for guard in guards]
    if _direct_route is None:
        from scripts.guard_matrix_direct_route import DirectRoute

        _direct_route = DirectRoute()
    return _direct_route.run(cell_set, cell, seed)


def run_job(job: Job) -> list[MatrixRow]:
    """A run that breaks becomes a row that says so; the comparison then calls the gate incomplete."""
    route, cell_set, cell, seed, guards = job
    started = time.perf_counter()
    try:
        rows = _solve_job(job)
    except (Exception, SystemExit) as error:
        traceback.print_exc()
        text = f"{type(error).__name__}: {error}"[:ERROR_TEXT_LENGTH]
        rows = [MatrixRow(route, cell_set, cell.cell_id, seed, guard, status=text) for guard in guards]
    for row in rows:
        row.seconds = (time.perf_counter() - started) / len(rows)
    return rows


def run_jobs(jobs: list[Job], workers: int, output: Path) -> int:
    """Writes rows as they arrive; returns how many runs broke."""
    write_header(output)
    broken = finished = 0
    started = time.perf_counter()
    # Fresh interpreters: the sidecar route runs a whole app, which must not inherit another one's state.
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(run_job, job) for job in jobs]):
            rows = future.result()
            append_rows(output, rows)
            broken += sum(row.status != "ok" for row in rows)
            finished += 1
            if finished % max(len(jobs) // 10, 1) == 0:
                print(f"{finished}/{len(jobs)} jobs, {time.perf_counter() - started:.0f} s", flush=True)
    return broken


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--route", choices=(ROUTE_DIRECT, ROUTE_SIDECAR), required=True)
    parser.add_argument("--cell-set", choices=tuple(CELLS_BY_SET), default=CELL_SET_MATRIX)
    parser.add_argument("--cells", default="", help="only cells whose name matches this regular expression")
    parser.add_argument("--seeds", type=int, help="noise seeds per cell (default: the plan's number)")
    parser.add_argument("--first-seed", type=int, default=DEFAULT_FIRST_SEED)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--output", type=Path, required=True, help="new TSV file")
    arguments = parser.parse_args()
    if arguments.route == ROUTE_SIDECAR and arguments.cell_set != CELL_SET_MATRIX:
        parser.error("the position-error cells run on the direct route only")
    cells = [cell for cell in CELLS_BY_SET[arguments.cell_set]() if re.search(arguments.cells, cell.cell_id)]
    if not cells:
        parser.error(f"no cell matches {arguments.cells!r}")
    seed_count = PLANNED_SEEDS[arguments.route] if arguments.seeds is None else arguments.seeds
    if arguments.route == ROUTE_SIDECAR:
        from tests.rust_sidecar_binary import build_rust_sidecar_binary

        # Once here: the workers' own calls then find it built.
        build_rust_sidecar_binary()
    seeds = range(arguments.first_seed, arguments.first_seed + seed_count)
    broken = run_jobs(make_jobs(arguments.route, arguments.cell_set, cells, seeds), arguments.workers, arguments.output)
    print(f"{len(cells)} cells x {seed_count} seeds, guard off and on: {broken} runs broke; {arguments.output}")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
