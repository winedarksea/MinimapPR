"""Standard result record for the use-case benchmark gates (bird chorus,
drone flyby, long-range ladder), and its markdown summary row.

A gate builds ``GateCriterion``s (metric name, comparison, threshold), scores
a run into a metrics dict, and calls::

    result = build_gate_result(
        gate="bird_chorus", scenario="four_bird_real_audio", backend="rust_sidecar",
        classifier_mode="real", metrics={...}, criteria=[...],
        effective_settings=replay.effective_settings, run_label="wave0-baseline",
    )
    json_path = write_gate_result(result)            # bench_results/use_case_gates/<gate>/<scenario>/<ts>_<backend>.json
    record_gate_result_row(result, json_path)        # docs/use_case_gate_results.md

The record is stamped with the git sha, whether tracked files were dirty
(untracked files are ignored: the owner's checkout always holds some), the UTC
time and the effective Settings snapshot. A criterion whose metric is
missing fails (observed ``None``), it never passes by default.

The markdown table keeps one row per (gate, scenario, backend, classifier,
run label): a later run with the same key replaces the row, so a
``wave0-baseline`` row survives later ``latest`` runs. The table sits between
``RESULTS_TABLE_START_MARKER`` and ``RESULTS_TABLE_END_MARKER``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import operator
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_ROOT = REPOSITORY_ROOT / "bench_results" / "use_case_gates"
DEFAULT_RESULTS_DOCUMENT = REPOSITORY_ROOT / "docs" / "use_case_gate_results.md"
GATE_RESULT_SCHEMA_VERSION = 1
DEFAULT_RUN_LABEL = "latest"
RESULTS_TABLE_START_MARKER = "<!-- use-case-gate-results:start -->"
RESULTS_TABLE_END_MARKER = "<!-- use-case-gate-results:end -->"
RESULTS_TABLE_HEADER = (
    "| Gate | Scenario | Backend | Classifier | Run label | Result | Criteria (observed vs threshold) | Git | Recorded (UTC) | JSON |",
    "|---|---|---|---|---|---|---|---|---|---|",
)
ROW_KEY_COLUMN_COUNT = 5
SIGNIFICANT_DIGITS_IN_TABLE = 3
GIT_SHORT_SHA_LENGTH = 10
TIMESTAMP_FILE_FORMAT = "%Y%m%dT%H%M%SZ"

_COMPARISONS: dict[str, Callable[[float, float], bool]] = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
    "==": operator.eq,
}


@dataclass(frozen=True, slots=True)
class GateCriterion:
    """Pass when ``metrics[metric] <comparison> threshold``."""

    name: str
    metric: str
    comparison: str
    threshold: float

    def __post_init__(self) -> None:
        if self.comparison not in _COMPARISONS:
            raise ValueError(f"comparison must be one of {sorted(_COMPARISONS)}, got {self.comparison!r}")

    def evaluate(self, metrics: Mapping[str, Any]) -> "CriterionOutcome":
        observed = metrics.get(self.metric)
        passed = (
            isinstance(observed, (int, float))
            and not isinstance(observed, bool)
            and math.isfinite(float(observed))
            and _COMPARISONS[self.comparison](float(observed), float(self.threshold))
        )
        return CriterionOutcome(criterion=self, observed=observed, passed=bool(passed))


@dataclass(frozen=True, slots=True)
class CriterionOutcome:
    criterion: GateCriterion
    observed: Any
    passed: bool

    def as_json(self) -> dict[str, Any]:
        return {
            "name": self.criterion.name,
            "metric": self.criterion.metric,
            "comparison": self.criterion.comparison,
            "threshold": self.criterion.threshold,
            "observed": self.observed,
            "passed": self.passed,
        }


@dataclass(frozen=True, slots=True)
class GitStamp:
    sha: str
    dirty: bool


@dataclass(slots=True)
class GateResult:
    gate: str
    scenario: str
    backend: str
    classifier_mode: str
    metrics: dict[str, Any]
    outcomes: list[CriterionOutcome]
    git: GitStamp
    effective_settings: dict[str, Any]
    recorded_at_utc: datetime
    run_label: str = DEFAULT_RUN_LABEL
    notes: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(outcome.passed for outcome in self.outcomes)

    def as_json(self) -> dict[str, Any]:
        return {
            "schema_version": GATE_RESULT_SCHEMA_VERSION,
            "gate": self.gate,
            "scenario": self.scenario,
            "backend": self.backend,
            "classifier_mode": self.classifier_mode,
            "run_label": self.run_label,
            "passed": self.passed,
            "criteria": [outcome.as_json() for outcome in self.outcomes],
            "thresholds": {
                outcome.criterion.name: {"comparison": outcome.criterion.comparison, "value": outcome.criterion.threshold}
                for outcome in self.outcomes
            },
            "metrics": json_safe(self.metrics),
            "git": {"sha": self.git.sha, "dirty": self.git.dirty},
            "recorded_at_utc": self.recorded_at_utc.isoformat(),
            "notes": self.notes,
            "extra": json_safe(self.extra),
            "effective_settings": json_safe(self.effective_settings),
        }


def json_safe(value: Any) -> Any:
    """Paths, enums, tuples, sets and dataclasses in a JSON-serialisable shape."""
    if isinstance(value, Enum):
        return json_safe(value.value)
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {item.name: json_safe(getattr(value, item.name)) for item in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = sorted(value, key=repr) if isinstance(value, (set, frozenset)) else value
        return [json_safe(item) for item in items]
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def settings_snapshot(settings: Any) -> dict[str, Any]:
    """Every field of a ``Settings`` dataclass as JSON-safe values."""
    if not dataclasses.is_dataclass(settings):
        raise TypeError(f"expected a Settings dataclass, got {type(settings).__name__}")
    return json_safe(settings)


def current_git_stamp(repository_root: Path = REPOSITORY_ROOT) -> GitStamp:
    """HEAD sha and whether tracked files differ from it. Raises outside a git checkout:
    an unstamped result could not be traced back to the code that produced it.

    The results document is excluded: the runner itself rewrites it after each
    result, which would otherwise mark every later row of a run dirty."""
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    results_document_pathspec = DEFAULT_RESULTS_DOCUMENT.relative_to(REPOSITORY_ROOT).as_posix()
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "--", ".", f":(exclude){results_document_pathspec}"],
        cwd=repository_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return GitStamp(sha=sha, dirty=bool(status.strip()))


def build_gate_result(
    *,
    gate: str,
    scenario: str,
    backend: str,
    classifier_mode: str,
    metrics: Mapping[str, Any],
    criteria: Sequence[GateCriterion],
    effective_settings: Mapping[str, Any],
    run_label: str = DEFAULT_RUN_LABEL,
    notes: str | None = None,
    extra: Mapping[str, Any] | None = None,
    git: GitStamp | None = None,
    recorded_at_utc: datetime | None = None,
) -> GateResult:
    """Evaluate ``criteria`` on ``metrics`` and stamp the record (git/time default to now)."""
    if not criteria:
        raise ValueError("a gate result needs at least one criterion")
    criterion_names = [criterion.name for criterion in criteria]
    if len(set(criterion_names)) != len(criterion_names):
        raise ValueError(f"criterion names must be unique: {criterion_names}")
    return GateResult(
        gate=gate,
        scenario=scenario,
        backend=str(json_safe(backend)),
        classifier_mode=str(json_safe(classifier_mode)),
        metrics=dict(metrics),
        outcomes=[criterion.evaluate(metrics) for criterion in criteria],
        git=git if git is not None else current_git_stamp(),
        effective_settings=dict(effective_settings),
        recorded_at_utc=recorded_at_utc or datetime.now(timezone.utc),
        run_label=run_label,
        notes=notes,
        extra=dict(extra or {}),
    )


def gate_scenario_results_directory(gate: str, scenario: str, results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    """``<results_root>/<gate>/<scenario>``: every gate shares this layout, so
    two scenarios recorded in the same second cannot overwrite each other and
    a baseline lookup only ever reads its own scenario's records."""
    for component in (gate, scenario):
        if not component or component in {".", ".."} or "/" in component or "\\" in component:
            raise ValueError(f"gate and scenario must be single path components, got {component!r}")
    return results_root / gate / scenario


def gate_result_path(result: GateResult, results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    timestamp = result.recorded_at_utc.astimezone(timezone.utc).strftime(TIMESTAMP_FILE_FORMAT)
    return gate_scenario_results_directory(result.gate, result.scenario, results_root) / (
        f"{timestamp}_{result.backend}.json"
    )


def write_gate_result(result: GateResult, results_root: Path = DEFAULT_RESULTS_ROOT) -> Path:
    """Write ``<results_root>/<gate>/<scenario>/<timestamp>_<backend>.json`` and return its path."""
    path = gate_result_path(result, results_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.as_json(), indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def _format_number(value: Any) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "missing" if value is None else str(value)
    if isinstance(value, int):
        return str(value)
    return f"{value:.{SIGNIFICANT_DIGITS_IN_TABLE}g}"


def _table_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def gate_result_table_row(result: GateResult, json_path: Path | None, document_path: Path) -> str:
    criteria_text = "; ".join(
        f"{outcome.criterion.name} {_format_number(outcome.observed)} {outcome.criterion.comparison} "
        f"{_format_number(outcome.criterion.threshold)}{'' if outcome.passed else ' FAIL'}"
        for outcome in result.outcomes
    )
    git_text = result.git.sha[:GIT_SHORT_SHA_LENGTH] + ("+dirty" if result.git.dirty else "")
    json_text = ""
    if json_path is not None:
        try:
            json_text = str(Path(json_path).resolve().relative_to(document_path.resolve().parent.parent))
        except ValueError:
            json_text = str(json_path)
    cells = [
        result.gate,
        result.scenario,
        result.backend,
        result.classifier_mode,
        result.run_label,
        "PASS" if result.passed else "FAIL",
        criteria_text,
        git_text,
        result.recorded_at_utc.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        json_text,
    ]
    return "| " + " | ".join(_table_cell(cell) for cell in cells) + " |"


def _row_key(row: str) -> tuple[str, ...]:
    cells = [cell.strip() for cell in row.strip().strip("|").split(" | ")]
    return tuple(cells[:ROW_KEY_COLUMN_COUNT])


def record_gate_result_row(
    result: GateResult, json_path: Path | None, document_path: Path = DEFAULT_RESULTS_DOCUMENT
) -> None:
    """Insert or replace this result's row in the markdown results table."""
    text = document_path.read_text(encoding="utf-8")
    if RESULTS_TABLE_START_MARKER not in text or RESULTS_TABLE_END_MARKER not in text:
        raise ValueError(f"{document_path} has no results table markers")
    head, _, rest = text.partition(RESULTS_TABLE_START_MARKER)
    table_text, _, tail = rest.partition(RESULTS_TABLE_END_MARKER)
    existing_rows = [
        line for line in table_text.splitlines() if line.startswith("|") and line not in RESULTS_TABLE_HEADER
    ]
    new_row = gate_result_table_row(result, json_path, document_path)
    new_key = _row_key(new_row)
    rows = [new_row if _row_key(row) == new_key else row for row in existing_rows]
    if new_row not in rows:
        rows.append(new_row)
    table_lines = [*RESULTS_TABLE_HEADER, *rows]
    document_path.write_text(
        head + RESULTS_TABLE_START_MARKER + "\n" + "\n".join(table_lines) + "\n" + RESULTS_TABLE_END_MARKER + tail,
        encoding="utf-8",
    )
