#!/usr/bin/env python3
"""Judge the curvature guard on range-matrix runs (``scripts/run_guard_matrix.py``).

    python scripts/compare_guard_matrix.py direct.tsv sidecar.tsv
    python scripts/compare_guard_matrix.py direct.tsv --every-cell
    python scripts/compare_guard_matrix.py extra.tsv

Each route gets its own verdict against the plan's limits (``scripts/guard_matrix_verdict.py``).
Beside pass or fail, each cell shows what was published, in which range mode and how far off. The
position-error cells have no limits: they are reported, never judged.

Exit code 0 only if every route judged is a PASS.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.guard_matrix_rows import (  # noqa: E402
    BEARING,
    CELL_SET_MATRIX,
    CELL_SET_POSITION_ERROR,
    POSITION,
    ROUTE_DIRECT,
    ROUTE_SIDECAR,
    WEAK_POSITION,
    MatrixRow,
    read_rows,
)
from scripts.guard_matrix_verdict import (  # noqa: E402
    NTP_CELLS,
    PASS,
    PLANNED_SEED_COUNTS,
    CellRuns,
    judge_route,
    lost_positions,
    missing_runs,
    outcome_changes,
    reject_impossible_rows,
    runs_by_cell,
)
from tests.range_matrix_cells import all_cells  # noqa: E402
from tests.range_matrix_position_error_cells import position_error_cells  # noqa: E402

# A wrong point nearer than this share of the true range is the collapse the guard exists for.
NEAR_FIX_RANGE_SHARE = 0.5


def _median(rows: list[MatrixRow], column: str) -> str:
    values = [value for row in rows if (value := getattr(row, column)) is not None]
    return f"{statistics.median(values):.3g}" if values else "-"


def _count(rows: list[MatrixRow], column: str) -> str:
    return f"{sum(bool(getattr(row, column)) for row in rows)}/{len(rows)}"


def _names(rows: list[MatrixRow], column: str) -> str:
    counts = Counter(getattr(row, column) or "-" for row in rows)
    return ", ".join(f"{name} {count}" for name, count in counts.most_common())


def _changed(runs: CellRuns) -> bool:
    if any(row.guard_acted for row in runs.on.values()) or lost_positions(runs):
        return True
    sides = [list(side.values()) for side in (runs.off, runs.on)]
    return any(_count(sides[0], column) != _count(sides[1], column) for column in ("passed", "position_right"))


def print_cells(cells: dict[str, CellRuns], every_cell: bool) -> None:
    print("| cell | oracle | pass off -> on | right position off -> on | published off -> on | range mode off | range mode on "
          "| median error m off -> on | median bearing error deg off -> on | median confidence off -> on | guard acted |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    left_out = 0
    for name, runs in cells.items():
        if not (every_cell or name in NTP_CELLS or _changed(runs)):
            left_out += 1
            continue
        off, on = list(runs.off.values()), list(runs.on.values())
        row = (off or on)[0]
        changes = ", ".join(f"{a} -> {b} {count}" if a != b else f"{a} {count}" for (a, b), count in outcome_changes(runs).items())
        print(
            f"| {name} | {row.guaranteed}..{row.max_honest} | {_count(off, 'passed')} -> {_count(on, 'passed')} "
            f"| {_count(off, 'position_right')} -> {_count(on, 'position_right')} | {changes} "
            f"| {_names(off, 'range_mode')} | {_names(on, 'range_mode')} "
            f"| {_median(off, 'position_error_m')} -> {_median(on, 'position_error_m')} "
            f"| {_median(off, 'bearing_error_deg')} -> {_median(on, 'bearing_error_deg')} "
            f"| {_median(off, 'confidence')} -> {_median(on, 'confidence')} | {_count(on, 'guard_acted')} |"
        )
    if left_out:
        print(f"\n{left_out} cells not shown: the guard did not act there and no count changed.")


def print_losses(cells: dict[str, CellRuns]) -> None:
    """Every right position lost, split by what the user would have seen without the guard."""
    print("\nRight positions lost (each cell's runs without the guard, by how the position was published):\n")
    found = False
    for name, runs in cells.items():
        lost = lost_positions(runs)
        if not lost:
            continue
        found = True
        before = [runs.off[row.seed] for row in lost if row.seed in runs.off]
        print(
            f"- {name}: {len(lost)} lost; before: {_names(before, 'outcome')}, median error {_median(before, 'position_error_m')} m; "
            f"now: {_names(lost, 'outcome')}, median error {_median(lost, 'position_error_m')} m. "
            f"Most the oracle calls honest here: {lost[0].max_honest}"
        )
    if not found:
        print("- none")


def print_route(route: str, rows: list[MatrixRow], planned_seed_count: int, every_cell: bool) -> str:
    print(f"\n## Route {route}\n")
    result = judge_route(rows, [cell.cell_id for cell in all_cells()], planned_seed_count)
    cells = runs_by_cell(rows)
    print_cells(cells, every_cell)
    print_losses(cells)
    print(f"\nGuard: consulted {result.guard_checks} times, acted {result.guard_acted} times, "
          f"in {result.runs_guard_acted} of {result.runs_with_guard} runs.")
    for note in result.notes:
        print(f"Note: {note}")
    print(f"\n**{route}: {result.verdict}**: {'; '.join(result.reasons)}")
    return result.verdict


def is_false_near_fix(row: MatrixRow) -> bool:
    if row.outcome not in (POSITION, WEAK_POSITION) or row.position_right:
        return False
    return row.claimed_range_m is not None and row.claimed_range_m < NEAR_FIX_RANGE_SHARE * row.true_range_m


def print_position_error_cells(rows: list[MatrixRow]) -> None:
    print("\n## Nodes off their stated positions (reported, no limits)\n")
    reject_impossible_rows(rows)
    print("| cell | seeds | oracle (seeds) | wrong claimed position off -> on | false near fix, any strength, off -> on "
          "| right position off -> on | bearing only off -> on | guard acted | pass off -> on |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, runs in runs_by_cell(rows).items():
        sides = [[pair[side] for pair in runs.pairs] for side in (0, 1)]
        def both(test) -> str:
            return " -> ".join(str(sum(map(test, side))) for side in sides)
        oracle = ", ".join(f"{a}..{b} {count}" for (a, b), count in Counter((r.guaranteed, r.max_honest) for r in sides[0]).items())
        print(
            f"| {name} | {len(runs.pairs)} | {oracle} | {both(lambda r: r.outcome == POSITION and not r.position_right)} "
            f"| {both(is_false_near_fix)} | {both(lambda r: r.position_right)} | {both(lambda r: r.outcome == BEARING)} "
            f"| {_count(sides[1], 'guard_acted')} | {both(lambda r: r.passed)} |"
        )
    planned = [cell.cell_id for cell in position_error_cells()]
    for problem in missing_runs(rows, planned, PLANNED_SEED_COUNTS[ROUTE_DIRECT]):
        print(f"\n**INCOMPLETE**: {problem}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+", help="TSV files; parts of one run may be split over several")
    parser.add_argument("--every-cell", action="store_true", help="also print cells the guard did not touch")
    arguments = parser.parse_args()
    rows = read_rows(arguments.files)
    verdicts = []
    for route in (ROUTE_DIRECT, ROUTE_SIDECAR):
        chosen = [row for row in rows if (row.route, row.cell_set) == (route, CELL_SET_MATRIX)]
        if chosen:
            verdicts.append(print_route(route, chosen, PLANNED_SEED_COUNTS[route], arguments.every_cell))
    extra = [row for row in rows if row.cell_set == CELL_SET_POSITION_ERROR]
    if extra:
        print_position_error_cells(extra)
    if not verdicts:
        print("\nNo cells of the 64: nothing was judged.")
        return 1
    return 0 if set(verdicts) == {PASS} else 1


if __name__ == "__main__":
    raise SystemExit(main())
