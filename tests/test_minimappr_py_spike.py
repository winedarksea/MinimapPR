"""Phase 4.1 pyo3 spike: ``minimappr_py`` against the Python twins and the oracle.

Skips unless the extension is installed (``cd minimappr-py && maturin develop
--release``). ``sound_speed`` must equal Python exactly (same formula, same
operation order). ``solve_cartesian_tdoa`` runs the same Rust code as the
sidecar ``tdoa-solver-oracle``, so its results must equal the oracle's bit for
bit when fed the same JSON text (``solve_cartesian_tdoa_json``; the dict entry
skips serde_json's 1-ULP input rounding, so it can differ slightly); against
the Python goldens the dict entry gets the parity gate's own comparison.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from minimappr.core.sound_speed import speed_of_sound_mps
from tests.rust_sidecar_binary import build_rust_sidecar_binary, cargo_is_available
from tests.test_tdoa_solver_cross_language_parity import _compare_result, _load_goldens

pytestmark = pytest.mark.parity

minimappr_py = pytest.importorskip("minimappr_py")

SOUND_SPEED_CASES_PATH = Path(__file__).resolve().parent / "fixtures" / "sound_speed_cases.json"
ORACLE_MODE = "tdoa-solver-oracle"


def _golden_cartesian_cases() -> list[dict]:
    cases, _arrays = _load_goldens()
    return [case for case in cases if case["kind"] == "cartesian"]


def test_sound_speed_matches_python_exactly():
    fixture = json.loads(SOUND_SPEED_CASES_PATH.read_text(encoding="utf-8"))
    for case in fixture["model_cases"]:
        expected = speed_of_sound_mps(case["temperature_c"], case["humidity_fraction"])
        assert minimappr_py.speed_of_sound_mps(case["temperature_c"], case["humidity_fraction"]) == expected, case


def test_cartesian_solve_matches_oracle_bit_for_bit():
    if not cargo_is_available():
        pytest.skip("cargo is not available to build the oracle")
    cases = _golden_cartesian_cases()
    completed = subprocess.run(
        [str(build_rust_sidecar_binary()), ORACLE_MODE],
        input=json.dumps({"cases": cases}),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
    )
    oracle_results = json.loads(completed.stdout)["results"]
    for index, (case, oracle) in enumerate(zip(cases, oracle_results, strict=True)):
        oracle.pop("compute_seconds")
        assert minimappr_py.solve_cartesian_tdoa_json(json.dumps(case)) == oracle, f"case {index}"


def test_cartesian_solve_matches_python_goldens():
    cases, arrays = _load_goldens()
    for index, case in enumerate(cases):
        if case["kind"] == "cartesian":
            _compare_result(index, case, minimappr_py.solve_cartesian_tdoa(case), arrays)


def test_malformed_case_raises_value_error():
    with pytest.raises(ValueError, match="invalid cartesian case"):
        minimappr_py.solve_cartesian_tdoa({"kind": "cartesian", "sensor_positions": {}})
