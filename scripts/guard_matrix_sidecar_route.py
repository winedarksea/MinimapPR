"""Range-matrix cells through the real sidecar and the full app, with the curvature guard off or on.

The guard is set through the environment, which the app and the sidecar it starts both inherit.
The sidecar has no such setting: it measures the pair delays, and the app's Python solver, which
does the final solve, applies the guard. The counts in each row come from that solver.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from minimappr.core import rust_tdoa_solve
from scripts.guard_matrix_rows import GUARD_ON, ROUTE_SIDECAR, STATUS_OK, MatrixRow, describe_run, watched_guard
from tests.conftest import HEURISTIC_ROUTING_JSON
from tests.range_matrix_cells import RangeMatrixCell, realize_cell
from tests.range_matrix_live_run import run_range_matrix_cell

GUARD_ENVIRONMENT_VARIABLE = "MINIMAPPR_LOCALIZATION_NETWORK_CURVATURE_GUARD_ENABLED"


def run_sidecar_cell(cell_set: str, cell: RangeMatrixCell, seed: int, guard: str) -> MatrixRow:
    realized = realize_cell(cell)
    with tempfile.TemporaryDirectory(prefix="guard_matrix_", ignore_cleanup_errors=True) as directory:
        work = Path(directory)
        routing = work / "classifier_routing.json"
        routing.write_text(HEURISTIC_ROUTING_JSON, encoding="utf-8")
        with pytest.MonkeyPatch.context() as monkeypatch, watched_guard(rust_tdoa_solve) as watch:
            # As tests/conftest.py isolates every matrix test from this machine's saved settings.
            monkeypatch.setenv("MINIMAPPR_CONFIG_PATH", str(work / "config.yml"))
            monkeypatch.setenv("MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH", str(routing))
            result = run_range_matrix_cell(
                monkeypatch,
                work,
                cell,
                noise_seed=seed,
                extra_app_environment={GUARD_ENVIRONMENT_VARIABLE: "true" if guard == GUARD_ON else "false"},
            )
    truth_m = np.asarray(realized.scene.source_position_enu_m, dtype=np.float64)
    return MatrixRow(
        route=ROUTE_SIDECAR, cell_set=cell_set, cell=cell.cell_id, seed=seed, guard=guard, status=STATUS_OK,
        **describe_run(result.outcome, realized.oracle_verdict(), result.event_detections or [], truth_m),
        **watch.columns(),
    )
