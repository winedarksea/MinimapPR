"""Shared plumbing for the Python-vs-Rust scorecard (plan item 0.3).

Every mirrored pair produces one ``SideOutcome`` per case and language; this
module turns them into the four axes (accuracy, latency, reliability,
envelope) and the verdict. The bar is the owner's: Rust retires a Python
mirror only when it is at least as good on *every* axis, so a tie counts as
"not worse" and an unmeasured axis blocks retirement.

Rust runs through the sidecar's hidden oracle subcommands, the only
Python-to-Rust path today. Each oracle reports ``compute_seconds`` (its own
in-process wall time); the subprocess round trip is timed here and is the
production call overhead until a pyo3 binding (plan Phase 4) replaces it.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from minimappr.sim.rust_build_artifacts import REPOSITORY_ROOT, build_rust_sidecar_binary
from minimappr.utils.platform_compatibility import executable_file_name

LANGUAGES = ("python", "rust")
RELEASE_SIDECAR_PATH = REPOSITORY_ROOT / "target" / "release" / executable_file_name("minimappr-ingest-sidecar")
# A fit whose RMS residual exceeds this many raw sample periods did not reach
# the data: neither solver exposes a convergence flag, so both get this proxy.
NON_CONVERGENCE_RESIDUAL_SAMPLE_PERIODS = 10.0
# Accuracy ties: relative slack plus an absolute floor per error unit, so
# float-rounding differences between twins never decide a verdict.
ACCURACY_RELATIVE_TIE = 0.02
ACCURACY_ABSOLUTE_TIE = {"position_m": 0.005, "horizontal_m": 0.005, "bearing_deg": 0.05}
ORACLE_TIMEOUT_SECONDS = 1800


@dataclass
class SideOutcome:
    """One language's result on one case."""

    case_id: str
    # Unit of ``error_value``: "position_m" | "horizontal_m" | "bearing_deg".
    error_unit: str
    # None when no usable estimate came back.
    error_value: float | None = None
    errored: bool = False
    error_text: str | None = None
    nan: bool = False
    non_converged: bool = False
    # The estimator refused or flagged the result unusable (no fix). A range
    # mode is a claim, judged by the envelope, not a degradation.
    degraded: bool = False
    compute_seconds: float | None = None
    # Production call wall time (Rust: subprocess round trip; Python: in-process call).
    call_seconds: float | None = None


@dataclass
class EnvelopeCell:
    cell_id: str
    guaranteed: str
    max_honest: str
    achieved: dict[str, str] = field(default_factory=dict)
    passed: dict[str, bool] = field(default_factory=dict)


@dataclass
class PairReport:
    pair: str
    python_path: str
    rust_path: str
    outcomes: dict[str, list[SideOutcome]]
    envelope: list[EnvelopeCell] | None
    envelope_note: str
    notes: list[str] = field(default_factory=list)


def sidecar_binary(profile: str) -> Path:
    """Release by default (the shipped profile); debug is what the parity tests build."""
    if profile == "debug":
        return build_rust_sidecar_binary()
    subprocess.run(
        ["cargo", "build", "--release", "--quiet", "-p", "minimappr-ingest-sidecar", "--bin", "minimappr-ingest-sidecar"],
        cwd=str(REPOSITORY_ROOT),
        check=True,
        timeout=ORACLE_TIMEOUT_SECONDS,
    )
    return RELEASE_SIDECAR_PATH


def run_oracle(binary: Path, mode: str, payload: dict) -> tuple[dict, float]:
    """(parsed stdout, round-trip wall seconds including JSON encode/decode)."""
    started = time.perf_counter()
    completed = subprocess.run(
        [str(binary), mode],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        check=True,
        timeout=ORACLE_TIMEOUT_SECONDS,
    )
    parsed = json.loads(completed.stdout)
    return parsed, time.perf_counter() - started


def python_warm_up(call: Callable[[], object]) -> None:
    """One untimed call (imports, caches, FFT plans) before the timed cases."""
    timed_python_call(call, 1)


def timed_python_call(call: Callable[[], object], repeats: int) -> tuple[object | None, Exception | None, float]:
    """(last result, exception if any, median wall seconds over ``repeats`` calls)."""
    durations, result, failure = [], None, None
    for _ in range(repeats):
        started = time.perf_counter()
        try:
            result, failure = call(), None
        except Exception as exc:  # noqa: BLE001 - every exception is a scored reliability event
            result, failure = None, exc
        durations.append(time.perf_counter() - started)
    return result, failure, float(np.median(durations))


def rust_batch_compute(binary: Path, mode: str, cases: Sequence[dict], repeats: int) -> tuple[list[dict], list[float]]:
    """Run every case ``repeats`` times in one oracle process: (first results, median compute_seconds).

    One untimed warm-up case first, as Python gets (``timed_python_call`` callers warm up too).
    """
    parsed, _ = run_oracle(binary, mode, {"cases": [cases[0]] + [case for case in cases for _ in range(repeats)]})
    results = parsed["results"][1:]
    first = [results[index * repeats] for index in range(len(cases))]
    medians = [
        float(np.median([results[index * repeats + r]["compute_seconds"] for r in range(repeats)]))
        for index in range(len(cases))
    ]
    return first, medians


def rust_round_trips(binary: Path, mode: str, cases: Sequence[dict]) -> list[float]:
    """One single-case oracle process per case: today's production call overhead."""
    return [run_oracle(binary, mode, {"cases": [case]})[1] for case in cases]


def is_finite_vector(values) -> bool:
    if values is None:
        return False
    array = np.asarray(values, dtype=np.float64)
    return bool(array.size) and bool(np.all(np.isfinite(array)))


def bearing_error_deg(estimate_m, truth_m, observer_m) -> float:
    estimate = np.asarray(estimate_m, dtype=np.float64) - np.asarray(observer_m, dtype=np.float64)
    truth = np.asarray(truth_m, dtype=np.float64) - np.asarray(observer_m, dtype=np.float64)
    cosine = float(estimate @ truth / max(np.linalg.norm(estimate) * np.linalg.norm(truth), 1e-12))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def _quantile(values: list[float], q: float) -> float | None:
    return float(np.quantile(values, q)) if values else None


def _covered(outcome: SideOutcome) -> bool:
    return not (outcome.errored or outcome.nan or outcome.degraded) and outcome.error_value is not None


def side_summary(outcomes: Sequence[SideOutcome]) -> dict:
    total = len(outcomes)
    covered = [o for o in outcomes if _covered(o)]
    errors_by_unit: dict[str, list[float]] = {}
    for outcome in covered:
        errors_by_unit.setdefault(outcome.error_unit, []).append(outcome.error_value)
    compute = [o.compute_seconds for o in outcomes if o.compute_seconds is not None]
    calls = [o.call_seconds for o in outcomes if o.call_seconds is not None]
    return {
        "cases": total,
        "coverage": len(covered) / total if total else None,
        "error_by_unit": {
            unit: {"count": len(values), "median": _quantile(values, 0.5), "p90": _quantile(values, 0.9)}
            for unit, values in sorted(errors_by_unit.items())
        },
        "compute_p50_s": _quantile(compute, 0.5),
        "compute_p99_s": _quantile(compute, 0.99),
        "call_p50_s": _quantile(calls, 0.5),
        "call_p99_s": _quantile(calls, 0.99),
        "nan": sum(o.nan for o in outcomes),
        "errors": sum(o.errored for o in outcomes),
        "non_converged": sum(o.non_converged for o in outcomes),
        "degraded": sum(o.degraded for o in outcomes),
        "error_examples": sorted({o.error_text for o in outcomes if o.error_text})[:3],
    }


def paired_errors(report: PairReport) -> dict[str, dict[str, dict]]:
    """{unit: {language: quantiles}} over the cases *both* sides covered, so
    neither side's accuracy is flattered by dropping its hard cases."""
    pairs_by_unit: dict[str, list[tuple[float, float]]] = {}
    for python, rust in zip(report.outcomes["python"], report.outcomes["rust"]):
        if python.case_id != rust.case_id:
            raise ValueError(f"case order differs: {python.case_id} vs {rust.case_id}")
        if _covered(python) and _covered(rust):
            pairs_by_unit.setdefault(python.error_unit, []).append((python.error_value, rust.error_value))
    return {
        unit: {
            language: {
                "count": len(pairs),
                "median": _quantile([pair[index] for pair in pairs], 0.5),
                "p90": _quantile([pair[index] for pair in pairs], 0.9),
            }
            for index, language in enumerate(LANGUAGES)
        }
        for unit, pairs in sorted(pairs_by_unit.items())
    }


def _not_worse(rust: float | None, python: float | None, unit: str) -> bool:
    if python is None:
        return True
    if rust is None:
        return False
    return rust <= python * (1.0 + ACCURACY_RELATIVE_TIE) + ACCURACY_ABSOLUTE_TIE[unit]


def axis_verdicts(report: PairReport) -> dict[str, str]:
    """Per axis: "rust>=python", "python better" or "not measured"."""
    python, rust = side_summary(report.outcomes["python"]), side_summary(report.outcomes["rust"])
    paired = paired_errors(report)
    accuracy_ok = (rust["coverage"] or 0.0) >= (python["coverage"] or 0.0) and all(
        _not_worse(sides["rust"][quantile], sides["python"][quantile], unit)
        for unit, sides in paired.items()
        for quantile in ("median", "p90")
    )
    # Today's production path for Rust-from-Python is the subprocess round trip.
    latency_ok = rust["call_p50_s"] is not None and (
        rust["call_p50_s"] <= python["call_p50_s"] and rust["call_p99_s"] <= python["call_p99_s"]
    )
    reliability_ok = all(rust[key] <= python[key] for key in ("nan", "errors", "non_converged", "degraded"))
    if report.envelope is None:
        envelope = "not measured"
    else:
        python_passes = {cell.cell_id for cell in report.envelope if cell.passed["python"]}
        rust_passes = {cell.cell_id for cell in report.envelope if cell.passed["rust"]}
        envelope = "rust>=python" if python_passes <= rust_passes else "python better"
    return {
        "accuracy": "rust>=python" if accuracy_ok else "python better",
        "latency": "rust>=python" if latency_ok else "python better",
        "reliability": "rust>=python" if reliability_ok else "python better",
        "envelope": envelope,
    }


def verdict_line(report: PairReport) -> str:
    axes = axis_verdicts(report)
    if all(value == "rust>=python" for value in axes.values()):
        return "Rust >= Python on all four axes: eligible to retire the Python mirror (confirm on Bluefin)."
    failing = [f"{axis} ({value})" for axis, value in axes.items() if value != "rust>=python"]
    return "keep Python: Rust is not >= Python on " + ", ".join(failing) + "."


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{value:.{digits}g}"


def _fmt_ms(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 1e3:.3g}"


UNIT_SUFFIX = {"position_m": "m", "horizontal_m": "m horiz", "bearing_deg": "deg"}


def _errors_text(by_unit: dict) -> str:
    if not by_unit:
        return "n/a"
    return "; ".join(
        f"{_fmt(values['median'])} / {_fmt(values['p90'])} {UNIT_SUFFIX[unit]} (n={values['count']})"
        for unit, values in by_unit.items()
    )


def markdown_report(reports: Sequence[PairReport], header: str) -> str:
    lines = [header, ""]
    lines.append(
        "| Pair | Side | Cases | Coverage | Error median / p90 (own covered cases) | Error median / p90 (both covered) "
        "| In-proc p50 / p99 (ms) | Call p50 / p99 (ms) | NaN | Errors | Non-conv | Degraded | E5 cells passed |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for report in reports:
        paired = paired_errors(report)
        for language in LANGUAGES:
            summary = side_summary(report.outcomes[language])
            envelope = (
                "not measured"
                if report.envelope is None
                else f"{sum(cell.passed[language] for cell in report.envelope)}/{len(report.envelope)}"
            )
            paired_side = {unit: sides[language] for unit, sides in paired.items()}
            lines.append(
                f"| {report.pair} | {language} | {summary['cases']} | {_fmt(summary['coverage'])} "
                f"| {_errors_text(summary['error_by_unit'])} | {_errors_text(paired_side)} "
                f"| {_fmt_ms(summary['compute_p50_s'])} / {_fmt_ms(summary['compute_p99_s'])} "
                f"| {_fmt_ms(summary['call_p50_s'])} / {_fmt_ms(summary['call_p99_s'])} "
                f"| {summary['nan']} | {summary['errors']} | {summary['non_converged']} | {summary['degraded']} | {envelope} |"
            )
    lines.append("")
    for report in reports:
        axes = axis_verdicts(report)
        lines.append(f"- **{report.pair}** ({report.python_path} vs {report.rust_path}): {verdict_line(report)}")
        lines.append(f"  Axes: {', '.join(f'{axis} {value}' for axis, value in axes.items())}. Envelope: {report.envelope_note}.")
        for note in report.notes:
            lines.append(f"  - {note}")
        for language in LANGUAGES:
            examples = side_summary(report.outcomes[language])["error_examples"]
            if examples:
                lines.append(f"  - {language} errors, e.g.: {'; '.join(examples)}")
    envelope_lines = _envelope_detail(reports)
    if envelope_lines:
        lines += ["", "E5 cells (estimator level) where the two sides differ:", "", *envelope_lines]
    return "\n".join(lines) + "\n"


def _envelope_detail(reports: Sequence[PairReport]) -> list[str]:
    lines = []
    for report in reports:
        for cell in report.envelope or []:
            if cell.passed["python"] != cell.passed["rust"]:
                lines.append(
                    f"- {report.pair} `{cell.cell_id}` (needs {cell.guaranteed}..{cell.max_honest}): "
                    f"python {cell.achieved['python']} {'pass' if cell.passed['python'] else 'FAIL'}, "
                    f"rust {cell.achieved['rust']} {'pass' if cell.passed['rust'] else 'FAIL'}"
                )
    return lines


def json_report(reports: Sequence[PairReport], metadata: dict) -> str:
    return json.dumps(
        {
            "metadata": metadata,
            "pairs": [
                {
                    "pair": report.pair,
                    "python_path": report.python_path,
                    "rust_path": report.rust_path,
                    "summary": {language: side_summary(report.outcomes[language]) for language in LANGUAGES},
                    "paired_errors": paired_errors(report),
                    "axes": axis_verdicts(report),
                    "verdict": verdict_line(report),
                    "envelope": None if report.envelope is None else [asdict(cell) for cell in report.envelope],
                    "envelope_note": report.envelope_note,
                    "notes": report.notes,
                    "outcomes": {language: [asdict(o) for o in report.outcomes[language]] for language in LANGUAGES},
                }
                for report in reports
            ],
        },
        indent=2,
    )
