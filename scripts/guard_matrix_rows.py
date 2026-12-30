"""One line per range-matrix run for the curvature guard gate: both routes write this TSV.

A row says what one cell did under one noise seed with the guard off or on: whether it passed
the cell's own criteria, what it published (nothing, a bearing or a position) and how far off
that was. Passing alone hides the loss the gate is about: a right position that became a
bearing still passes every cell whose oracle only guarantees a bearing.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from types import ModuleType

import numpy as np

from minimappr.core.range_projection import range_mode_is_unobservable
from minimappr.sim.replay_entity_metrics import angular_difference_deg, bearing_deg
from minimappr.sim.replay_tier_scoring import detection_claims_range, detection_has_position_fix
from tests.range_matrix_cells import TIER_SCORING_CONFIG
from tests.range_matrix_scoring import CellOutcome
from tests.range_observability_oracle import ObservabilityVerdict

ROUTE_DIRECT, ROUTE_SIDECAR = "direct", "sidecar"
CELL_SET_MATRIX, CELL_SET_POSITION_ERROR = "matrix", "position_error"
GUARD_OFF, GUARD_ON = "off", "on"
STATUS_OK = "ok"
# A weak position is a solved point whose range observability is too low to claim: it is stored where
# it was solved but shown as a bearing. The guard can move it, and no pass criterion looks at it.
NOTHING, BEARING, WEAK_POSITION, POSITION = "nothing", "bearing", "weak_position", "position"
MICROSECONDS_PER_SECOND = 1.0e6


@dataclass
class MatrixRow:
    """Numbers are ``None`` where the run published nothing they could describe."""

    route: str
    cell_set: str
    cell: str
    seed: int
    guard: str
    # "ok", or the error that stopped the run. Only an "ok" row says anything about the cell.
    status: str
    passed: bool = False
    violations: str = ""
    achieved: str = ""
    guaranteed: str = ""
    max_honest: str = ""
    outcome: str = NOTHING
    # A position, weak or not, inside the oracle's range tolerance (3-D) and with the right bearing.
    position_right: bool = False
    range_mode: str = ""
    x_m: float | None = None
    y_m: float | None = None
    z_m: float | None = None
    position_error_m: float | None = None
    bearing_error_deg: float | None = None
    true_range_m: float | None = None
    claimed_range_m: float | None = None
    confidence: float | None = None
    residual_us: float | None = None
    detections: int = 0
    # What the solver itself was handed: "off", "on", "" (never called) or "off+on".
    guard_seen: str = ""
    guard_checks: int = 0
    guard_acted: int = 0
    seconds: float | None = None

    @property
    def key(self) -> tuple[str, str, str, int, str]:
        return self.route, self.cell_set, self.cell, self.seed, self.guard


COLUMNS = tuple(column.name for column in fields(MatrixRow))
_INTEGER_COLUMNS = {"seed", "detections", "guard_checks", "guard_acted"}
_BOOLEAN_COLUMNS = {"passed", "position_right"}
_NUMBER_COLUMNS = {
    "x_m", "y_m", "z_m", "position_error_m", "bearing_error_deg", "true_range_m", "claimed_range_m",
    "confidence", "residual_us", "seconds",
}


@dataclass
class GuardWatch:
    settings_seen: list[bool] = field(default_factory=list)
    checks: int = 0
    acted: int = 0

    def columns(self) -> dict[str, object]:
        seen = "+".join(name for name, value in ((GUARD_OFF, False), (GUARD_ON, True)) if value in self.settings_seen)
        return {"guard_seen": seen, "guard_checks": self.checks, "guard_acted": self.acted}


@contextmanager
def watched_guard(module_calling_the_solver: ModuleType) -> Iterator[GuardWatch]:
    """Counts at the solver, not in the settings: a switch that stops halfway must show.

    ``module_calling_the_solver`` is the one whose ``solve_cartesian_tdoa`` name the route calls.
    """
    from minimappr.core import cartesian_tdoa

    watch = GuardWatch()
    real_solve = module_calling_the_solver.solve_cartesian_tdoa
    real_guard = cartesian_tdoa.network_far_field_alternative_if_curvature_unsupported

    def watched_solve(*positional, **inputs):
        watch.settings_seen.append(bool(inputs.get("network_curvature_guard_enabled", False)))
        return real_solve(*positional, **inputs)

    def watched_check(**inputs):
        alternative = real_guard(**inputs)
        watch.checks += 1
        watch.acted += alternative is not None
        return alternative

    module_calling_the_solver.solve_cartesian_tdoa = watched_solve
    cartesian_tdoa.network_far_field_alternative_if_curvature_unsupported = watched_check
    try:
        yield watch
    finally:
        module_calling_the_solver.solve_cartesian_tdoa = real_solve
        cartesian_tdoa.network_far_field_alternative_if_curvature_unsupported = real_guard


def _described_detection(detection: dict, truth_m: np.ndarray, verdict: ObservabilityVerdict) -> dict[str, object]:
    features = detection.get("feature_summary") or {}
    residual_s = features.get("localization_residual_rms_seconds")
    described: dict[str, object] = {
        "outcome": NOTHING,
        "range_mode": features.get("localization_range_projection_mode") or "",
        # A stored detection carries the solve's confidence here; the classifier's is "label_confidence".
        "confidence": detection.get("confidence"),
        "residual_us": None if residual_s is None else float(residual_s) * MICROSECONDS_PER_SECOND,
    }
    if not detection_has_position_fix(detection):
        return described
    position_m = np.asarray(detection["position_m"], dtype=np.float64)[:3]
    observer_m = np.asarray(verdict.observer_position_m)
    error_m = float(np.linalg.norm(position_m - truth_m))
    bearing_error = float(angular_difference_deg(bearing_deg(observer_m, position_m), bearing_deg(observer_m, truth_m)))
    if detection_claims_range(detection):
        outcome = POSITION
    else:
        outcome = BEARING if range_mode_is_unobservable(described["range_mode"] or None) else WEAK_POSITION
    return described | {
        "outcome": outcome,
        "position_right": outcome != BEARING
        and error_m <= verdict.range_tolerance_m
        and bearing_error <= TIER_SCORING_CONFIG.bearing_correct_max_error_deg,
        "x_m": float(position_m[0]),
        "y_m": float(position_m[1]),
        "z_m": float(position_m[2]),
        "position_error_m": error_m,
        "bearing_error_deg": bearing_error,
        "claimed_range_m": float(np.linalg.norm(position_m - observer_m)),
    }


def _telling_order(described: dict[str, object]) -> tuple[int, float]:
    """A right position first, then a wrong one (the worst thing to publish), then a weak one, then a bearing."""
    rank = (POSITION, WEAK_POSITION, BEARING, NOTHING).index(str(described["outcome"])) + 1
    if described.get("position_right"):
        rank = 0
    return rank, float(described.get("position_error_m") or 0.0)


def describe_run(
    outcome: CellOutcome, verdict: ObservabilityVerdict, event_detections: list[dict], truth_m: np.ndarray
) -> dict[str, object]:
    """The row's result columns. One run can store several detections; the row shows the most telling one."""
    described = [_described_detection(detection, truth_m, verdict) for detection in event_detections]
    return {
        "passed": not outcome.violations,
        "violations": " | ".join(outcome.violations),
        "achieved": outcome.achieved_class.name,
        "guaranteed": verdict.guaranteed_class.name,
        "max_honest": verdict.max_honest_class.name,
        "true_range_m": verdict.true_range_m,
        "detections": len(event_detections),
        **(min(described, key=_telling_order) if described else {}),
    }


def _written(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool | np.bool_):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(float(value))
    return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")


def _read(column: str, text: str) -> object:
    if column in _BOOLEAN_COLUMNS:
        if text not in ("true", "false"):
            raise ValueError(f"column {column} holds {text!r}, not true or false")
        return text == "true"
    if column in _INTEGER_COLUMNS:
        return int(text)
    if column in _NUMBER_COLUMNS:
        return float(text) if text else None
    return text


def write_header(path: Path) -> None:
    """Refuses to replace a file: hours of runs may be in it."""
    with path.open("x", encoding="utf-8", newline="") as handle:
        handle.write("\t".join(COLUMNS) + "\n")


def append_rows(path: Path, rows: Iterable[MatrixRow]) -> None:
    """Appended as they finish, so a stopped run leaves a readable (and visibly incomplete) file."""
    with path.open("a", encoding="utf-8", newline="") as handle:
        for row in rows:
            values = asdict(row)
            handle.write("\t".join(_written(values[column]) for column in COLUMNS) + "\n")


def read_rows(paths: Iterable[Path]) -> list[MatrixRow]:
    """Rows of all files together. A run found twice is an error: it would count double."""
    rows: list[MatrixRow] = []
    for path in paths:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
            if tuple(reader.fieldnames or ()) != COLUMNS:
                raise ValueError(f"{path} is not a guard matrix file of this version")
            for line in reader:
                if None in line or None in line.values():
                    raise ValueError(f"{path}: a line is cut off (seed {line.get('seed')}, cell {line.get('cell')})")
                rows.append(MatrixRow(**{column: _read(column, line[column]) for column in COLUMNS}))
    if len({row.key for row in rows}) != len(rows):
        raise ValueError("the files hold one run twice")
    return rows
