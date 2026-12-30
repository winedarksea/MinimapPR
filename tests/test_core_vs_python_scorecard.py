"""Smoke test of the Python-vs-Rust scorecard (scripts/core_vs_python_scorecard.py).

Runs ``--quick`` (a few cases per pair, two E5 cells) against the debug
sidecar the parity tests build, and checks the report's shape: both sides
present for every pair, timings from both languages (the oracles' added
``compute_seconds``), and a verdict per pair. The numbers are not judged:
quick mode is too small to be a verdict.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from tests.rust_sidecar_binary import cargo_is_available

pytestmark = pytest.mark.parity

SCRIPT_DIRECTORY = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.skipif(not cargo_is_available(), reason="cargo toolchain required to build the Rust sidecar oracle")
def test_quick_scorecard_reports_every_axis_for_every_pair(tmp_path: Path, capsys) -> None:
    sys.path.insert(0, str(SCRIPT_DIRECTORY))
    try:
        import core_vs_python_scorecard
    finally:
        sys.path.remove(str(SCRIPT_DIRECTORY))
    json_path = tmp_path / "scorecard.json"
    assert core_vs_python_scorecard.main(["--quick", "--profile", "debug", "--json", str(json_path)]) == 0
    markdown = capsys.readouterr().out
    assert "| Pair | Side |" in markdown and "QUICK" in markdown

    report = json.loads(json_path.read_text(encoding="utf-8"))
    pairs = {pair["pair"]: pair for pair in report["pairs"]}
    assert set(pairs) == {"cartesian_tdoa", "srp_phat_window", "onset_clustering"}
    for name, pair in pairs.items():
        assert set(pair["axes"]) == {"accuracy", "latency", "reliability", "envelope"}, name
        assert pair["verdict"], name
        for language in ("python", "rust"):
            summary = pair["summary"][language]
            assert summary["cases"] > 0, (name, language)
            assert summary["compute_p50_s"] is not None and summary["compute_p50_s"] > 0.0, (name, language)
            assert summary["call_p50_s"] is not None, (name, language)
    assert pairs["onset_clustering"]["axes"]["envelope"] == "not measured"
    for name in ("cartesian_tdoa", "srp_phat_window"):
        envelope = pairs[name]["envelope"]
        assert envelope is not None and len(envelope) == 2, name
        assert all(set(cell["passed"]) == {"python", "rust"} for cell in envelope), name
