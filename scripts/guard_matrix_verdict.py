"""Verdict of the curvature guard gate for one route of the range matrix.

Limits, fixed in the plan before any run:
- both NTP cells the guard is meant for pass in every run with the guard on;
- no cell loses a position that was right with the guard off;
- flaky cells: no proven drop in pass rate.

How a lost position is counted. On the direct route a seed solves the same audio twice, so any
seed whose right position is gone is a loss. Two sidecar runs differ by scheduling too: there a
cell whose position was right in every run without the guard must keep it in every run, and a cell
that only sometimes had one is flaky and may not drop provably.

A weak position (range observability too low to claim) counts as a position here: the plan's limit
makes no exception for it. The losses of claimed positions alone are given as a note.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from scipy.stats import binomtest, fisher_exact

from scripts.guard_matrix_rows import GUARD_OFF, GUARD_ON, POSITION, ROUTE_DIRECT, ROUTE_SIDECAR, STATUS_OK, MatrixRow

PASS, FAIL, NO_EVIDENCE, INCOMPLETE = "PASS", "FAIL", "NO EVIDENCE", "INCOMPLETE"
PLANNED_SEED_COUNTS = {ROUTE_DIRECT: 20, ROUTE_SIDECAR: 10}
# The two cells the guard was written for: without it both collapse to a near fix through the sidecar.
NTP_CELLS = ("100m-four_node_spread-ntp_timed-hand_measured", "1000m-four_node_spread-ntp_timed-hand_measured")
# One-sided: only a drop counts.
PROVEN_DROP_P_VALUE = 0.05
MAXIMUM_LISTED_NAMES = 6
# What a solve that the guard left alone must share with the solve that had no guard.
RESULT_COLUMNS = ("outcome", "passed", "range_mode", "x_m", "y_m", "z_m", "confidence", "residual_us")


@dataclass
class CellRuns:
    """One cell's usable runs by seed. Paired seeds only on the direct route mean the same audio solved twice."""

    cell: str
    off: dict[int, MatrixRow] = field(default_factory=dict)
    on: dict[int, MatrixRow] = field(default_factory=dict)

    @property
    def pairs(self) -> list[tuple[MatrixRow, MatrixRow]]:
        return [(self.off[seed], self.on[seed]) for seed in sorted(self.off.keys() & self.on.keys())]


@dataclass(frozen=True)
class RouteVerdict:
    verdict: str
    reasons: list[str]
    # Said beside the verdict, decides nothing.
    notes: list[str]
    guard_checks: int
    guard_acted: int
    runs_guard_acted: int
    runs_with_guard: int


def runs_by_cell(rows: list[MatrixRow]) -> dict[str, CellRuns]:
    cells: dict[str, CellRuns] = {}
    for row in rows:
        if row.status == STATUS_OK:
            runs = cells.setdefault(row.cell, CellRuns(row.cell))
            (runs.on if row.guard == GUARD_ON else runs.off)[row.seed] = row
    return cells


def reject_impossible_rows(rows: list[MatrixRow]) -> None:
    """Raises ``ValueError`` when the files cannot be an off/on comparison at all."""
    for row in rows:
        name = f"{row.cell} seed {row.seed} guard {row.guard}"
        if row.guard not in (GUARD_OFF, GUARD_ON):
            raise ValueError(f"{name}: unknown guard setting")
        if row.status == STATUS_OK and row.guard_seen not in ("", row.guard):
            raise ValueError(f"{name}: the solver was handed the setting {row.guard_seen!r}")
    for runs in runs_by_cell(rows).values():
        for off, on in runs.pairs:
            if off.route != ROUTE_DIRECT or on.guard_acted:
                continue
            changed = [column for column in RESULT_COLUMNS if getattr(off, column) != getattr(on, column)]
            if changed:
                raise ValueError(f"{on.cell} seed {on.seed}: {', '.join(changed)} differ, but not because of the guard")


def missing_runs(rows: list[MatrixRow], planned_cells: list[str], planned_seed_count: int) -> list[str]:
    """What keeps the run from being the planned one."""
    problems = []
    broken = [row for row in rows if row.status != STATUS_OK]
    if broken:
        problems.append(f"{len(broken)} runs broke, first: {broken[0].cell} seed {broken[0].seed}: {broken[0].status}")
    cells = runs_by_cell(rows)
    short = []
    for cell in planned_cells:
        runs = cells.get(cell, CellRuns(cell))
        both = len(runs.pairs)
        if both < planned_seed_count:
            short.append(f"{cell} ({both} of {planned_seed_count})")
    if short:
        problems.append(f"{len(short)} of {len(planned_cells)} cells lack planned seeds: {_listed(short)}")
    return problems


def _listed(names: list[str]) -> str:
    more = f" and {len(names) - MAXIMUM_LISTED_NAMES} more" if len(names) > MAXIMUM_LISTED_NAMES else ""
    return ", ".join(names[:MAXIMUM_LISTED_NAMES]) + more


def drop_p_value(runs: CellRuns, column: str) -> float:
    """One-sided probability of a drop this large if the guard changed nothing."""
    pairs = runs.pairs
    if pairs and pairs[0][0].route == ROUTE_DIRECT:
        lost = sum(getattr(off, column) and not getattr(on, column) for off, on in pairs)
        gained = sum(getattr(on, column) and not getattr(off, column) for off, on in pairs)
        return float(binomtest(lost, lost + gained, alternative="greater").pvalue) if lost + gained else 1.0
    offs, ons = ([getattr(row, column) for row in side.values()] for side in (runs.off, runs.on))
    table = [[sum(offs), len(offs) - sum(offs)], [sum(ons), len(ons) - sum(ons)]]
    return float(fisher_exact(table, alternative="greater")[1])


def lost_positions(runs: CellRuns) -> list[MatrixRow]:
    """The guarded runs without the right position they owed (see the module text)."""
    if runs.pairs and runs.pairs[0][0].route == ROUTE_DIRECT:
        return [on for off, on in runs.pairs if off.position_right and not on.position_right]
    if runs.off and all(row.position_right for row in runs.off.values()):
        return [row for row in runs.on.values() if not row.position_right]
    return []


def lost_claimed_positions(runs: CellRuns) -> list[MatrixRow]:
    """Of the lost positions, those that had been published as a position, not as a direction."""
    lost = lost_positions(runs)
    if lost and lost[0].route == ROUTE_SIDECAR:
        return lost if all(row.outcome == POSITION for row in runs.off.values()) else []
    return [row for row in lost if runs.off[row.seed].outcome == POSITION]


def _drop_text(runs: CellRuns, column: str, p_value: float) -> str:
    counts = [f"{sum(getattr(row, column) for row in side.values())}/{len(side)}" for side in (runs.off, runs.on)]
    return f"{runs.cell} {counts[0]} -> {counts[1]} (p {p_value:.3f})"


def limit_failures(cells: dict[str, CellRuns]) -> tuple[list[str], list[str]]:
    """(broken limits, drops too small to prove)."""
    failures, notes = [], []
    for name in NTP_CELLS:
        guarded = list(cells[name].on.values()) if name in cells else []
        failed = sum(not row.passed for row in guarded)
        if failed:
            failures.append(f"NTP cell {name} failed in {failed} of {len(guarded)} runs with the guard on")
    losing = [f"{cell} ({len(lost)} of {len(runs.on)})" for cell, runs in cells.items() if (lost := lost_positions(runs))]
    if losing:
        failures.append(f"{len(losing)} cells lost a right position: {_listed(losing)}")
        claimed = [cell for cell, runs in cells.items() if lost_claimed_positions(runs)]
        notes.append(
            f"{len(claimed)} of these {len(losing)} cells lost a position the server claims as one"
            + (f": {_listed(claimed)}" if claimed else "; the others were already shown as a bearing (weak range)")
        )
    for column, what in (("passed", "pass rate"), ("position_right", "rate of right positions")):
        proven, unproven = [], []
        for runs in cells.values():
            off_rate, on_rate = (
                sum(getattr(row, column) for row in side.values()) / max(len(side), 1) for side in (runs.off, runs.on)
            )
            if not runs.off or not runs.on or on_rate >= off_rate:
                continue
            p_value = drop_p_value(runs, column)
            (proven if p_value < PROVEN_DROP_P_VALUE else unproven).append(_drop_text(runs, column, p_value))
        if proven:
            failures.append(f"proven drop in {what}: {_listed(proven)}")
        if unproven:
            notes.append(f"drop in {what}, not proven: {_listed(unproven)}")
    return failures, notes


def judge_route(rows: list[MatrixRow], planned_cells: list[str], planned_seed_count: int) -> RouteVerdict:
    """``rows``: one route's matrix cells. Limits already broken are named in an incomplete run too."""
    reject_impossible_rows(rows)
    guarded = [row for row in rows if row.guard == GUARD_ON and row.status == STATUS_OK]
    acted = sum(row.guard_acted for row in guarded)
    problems = missing_runs(rows, planned_cells, planned_seed_count)
    failures, notes = limit_failures(runs_by_cell(rows))
    if problems:
        verdict, reasons = INCOMPLETE, [*problems, *(f"already broken: {failure}" for failure in failures)]
    elif failures:
        verdict, reasons = FAIL, failures
    elif acted == 0:
        verdict, reasons = NO_EVIDENCE, ["the guard never acted, so these runs prove nothing about it"]
    else:
        verdict, reasons = PASS, ["all limits hold"]
    return RouteVerdict(
        verdict, reasons, notes, sum(row.guard_checks for row in guarded), acted,
        sum(row.guard_acted > 0 for row in guarded), len(guarded),
    )


def outcome_changes(runs: CellRuns) -> dict[tuple[str, str], int]:
    changes: dict[tuple[str, str], int] = defaultdict(int)
    for off, on in runs.pairs:
        changes[off.outcome, on.outcome] += 1
    return dict(changes)
