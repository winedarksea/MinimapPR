"""Use-case gate result record: criteria, JSON file, markdown table row."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.sim.use_case_gate_results import (
    DEFAULT_RESULTS_DOCUMENT,
    RESULTS_TABLE_END_MARKER,
    RESULTS_TABLE_HEADER,
    RESULTS_TABLE_START_MARKER,
    GateCriterion,
    GitStamp,
    build_gate_result,
    current_git_stamp,
    record_gate_result_row,
    settings_snapshot,
    write_gate_result,
)

RECORDED_AT = datetime(2026, 11, 28, 9, 30, 5, tzinfo=timezone.utc)
STAMP = GitStamp(sha="0123456789abcdef0123", dirty=True)
CRITERIA = (
    GateCriterion(name="recall", metric="individual_recall", comparison=">=", threshold=0.75),
    GateCriterion(name="swaps", metric="swap_count", comparison="<=", threshold=0),
)


def _result(metrics: dict, *, backend: str = "rust_sidecar", run_label: str = "latest", recorded_at=RECORDED_AT):
    return build_gate_result(
        gate="bird_chorus",
        scenario="four_bird",
        backend=backend,
        classifier_mode="stub",
        metrics=metrics,
        criteria=CRITERIA,
        effective_settings={"trigger_rms": 0.003, "snippet_dir": Path("/tmp/snippets")},
        run_label=run_label,
        git=STAMP,
        recorded_at_utc=recorded_at,
    )


def test_criteria_pass_fail_and_missing_metric_fails() -> None:
    passing = _result({"individual_recall": 0.8, "swap_count": 0})
    assert passing.passed
    failing = _result({"individual_recall": 0.5, "swap_count": 0})
    assert not failing.passed
    assert [outcome.passed for outcome in failing.outcomes] == [False, True]
    missing = _result({"swap_count": 0})
    assert not missing.passed
    assert missing.outcomes[0].observed is None
    not_a_number = _result({"individual_recall": float("nan"), "swap_count": 0})
    assert not not_a_number.passed


def test_criterion_rejects_unknown_comparison_and_duplicate_names() -> None:
    with pytest.raises(ValueError, match="comparison"):
        GateCriterion(name="x", metric="x", comparison="~=", threshold=1.0)
    with pytest.raises(ValueError, match="unique"):
        build_gate_result(
            gate="g", scenario="s", backend="b", classifier_mode="stub", metrics={},
            criteria=[CRITERIA[0], CRITERIA[0]], effective_settings={}, git=STAMP,
        )


def test_written_json_carries_stamp_thresholds_and_settings(tmp_path: Path) -> None:
    result = _result({"individual_recall": 0.8, "swap_count": 0, "per_bird": {"a": (1, 2)}})
    path = write_gate_result(result, results_root=tmp_path)
    assert path == tmp_path / "bird_chorus" / "four_bird" / "20261128T093005Z_rust_sidecar.json"
    record = json.loads(path.read_text())
    assert record["gate"] == "bird_chorus"
    assert record["backend"] == "rust_sidecar"
    assert record["classifier_mode"] == "stub"
    assert record["scenario"] == "four_bird"
    assert record["passed"] is True
    assert record["git"] == {"sha": STAMP.sha, "dirty": True}
    assert record["thresholds"] == {"recall": {"comparison": ">=", "value": 0.75}, "swaps": {"comparison": "<=", "value": 0}}
    assert record["criteria"][0] == {
        "name": "recall", "metric": "individual_recall", "comparison": ">=", "threshold": 0.75, "observed": 0.8, "passed": True,
    }
    assert record["metrics"]["per_bird"] == {"a": [1, 2]}
    assert record["effective_settings"]["snippet_dir"] == "/tmp/snippets"
    assert record["recorded_at_utc"] == "2026-11-28T09:30:05+00:00"


def test_settings_snapshot_is_json_serialisable() -> None:
    snapshot = settings_snapshot(Settings())
    assert "trigger_rms" in snapshot
    json.dumps(snapshot)
    with pytest.raises(TypeError):
        settings_snapshot({"not": "a dataclass"})


def test_git_stamp_reads_this_checkout() -> None:
    stamp = current_git_stamp()
    assert len(stamp.sha) == 40
    assert isinstance(stamp.dirty, bool)


def test_git_stamp_ignores_the_results_document_the_runner_rewrites(tmp_path: Path) -> None:
    import subprocess

    def git(*arguments: str) -> None:
        subprocess.run(["git", *arguments], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "gate@example.invalid")
    git("config", "user.name", "gate")
    (tmp_path / "docs").mkdir()
    results_document = tmp_path / "docs" / "use_case_gate_results.md"
    code_file = tmp_path / "code.py"
    results_document.write_text("rows\n")
    code_file.write_text("x = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    results_document.write_text("rows\nnew row\n")
    assert current_git_stamp(tmp_path).dirty is False
    code_file.write_text("x = 2\n")
    assert current_git_stamp(tmp_path).dirty is True


def _empty_document(tmp_path: Path) -> Path:
    document = tmp_path / "docs" / "results.md"
    document.parent.mkdir()
    document.write_text(
        "# Results\n\n" + RESULTS_TABLE_START_MARKER + "\n" + "\n".join(RESULTS_TABLE_HEADER) + "\n"
        + RESULTS_TABLE_END_MARKER + "\n\n## Owner bench checklist\n- [ ] item\n",
        encoding="utf-8",
    )
    return document


def _table_rows(document: Path) -> list[str]:
    table = document.read_text().split(RESULTS_TABLE_START_MARKER)[1].split(RESULTS_TABLE_END_MARKER)[0]
    return [line for line in table.splitlines() if line.startswith("|") and line not in RESULTS_TABLE_HEADER]


def test_markdown_row_appends_replaces_same_key_and_keeps_other_labels(tmp_path: Path) -> None:
    document = _empty_document(tmp_path)
    json_path = tmp_path / "bench_results" / "use_case_gates" / "bird_chorus" / "x_rust_sidecar.json"
    record_gate_result_row(_result({"individual_recall": 0.5, "swap_count": 0}, run_label="wave0-baseline"), json_path, document)
    record_gate_result_row(_result({"individual_recall": 0.6, "swap_count": 1}), json_path, document)
    record_gate_result_row(_result({"individual_recall": 0.9, "swap_count": 0}), json_path, document)
    record_gate_result_row(_result({"individual_recall": 0.9, "swap_count": 0}, backend="python_direct"), None, document)
    rows = _table_rows(document)
    assert len(rows) == 3
    baseline, latest_sidecar, latest_direct = rows
    assert "| wave0-baseline | FAIL |" in baseline
    assert "recall 0.5 >= 0.75 FAIL" in baseline
    assert "| latest | PASS |" in latest_sidecar
    assert "recall 0.9 >= 0.75;" in latest_sidecar
    assert "0123456789+dirty" in latest_sidecar
    assert "bench_results/use_case_gates/bird_chorus/x_rust_sidecar.json" in latest_sidecar
    assert "| python_direct |" in latest_direct
    assert document.read_text().endswith("## Owner bench checklist\n- [ ] item\n")


def test_markdown_row_requires_table_markers(tmp_path: Path) -> None:
    document = tmp_path / "plain.md"
    document.write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="markers"):
        record_gate_result_row(_result({"individual_recall": 1.0, "swap_count": 0}), None, document)


def test_repository_results_document_has_the_table_and_checklist() -> None:
    text = DEFAULT_RESULTS_DOCUMENT.read_text(encoding="utf-8")
    assert RESULTS_TABLE_START_MARKER in text and RESULTS_TABLE_END_MARKER in text
    assert RESULTS_TABLE_HEADER[0] in text
    assert "## Owner bench checklist" in text
