"""Scoring and verdict of the curvature guard gate (scripts/run_guard_matrix.py, compare_guard_matrix.py)."""

from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np
import pytest

from minimappr.core import cartesian_tdoa
from minimappr.models import LocalizationResult
from scripts import compare_guard_matrix, run_guard_matrix
from scripts.guard_matrix_direct_route import DirectRoute, RenderedCell, render_cell, scored_result
from scripts.guard_matrix_rows import (
    BEARING,
    CELL_SET_MATRIX,
    CELL_SET_POSITION_ERROR,
    GUARD_OFF,
    GUARD_ON,
    POSITION,
    ROUTE_DIRECT,
    ROUTE_SIDECAR,
    STATUS_OK,
    WEAK_POSITION,
    MatrixRow,
    append_rows,
    read_rows,
    watched_guard,
    write_header,
)
from scripts.guard_matrix_verdict import FAIL, INCOMPLETE, NO_EVIDENCE, NTP_CELLS, PASS, judge_route
from tests.range_matrix_cells import RealizedCell, all_cells, realize_cell
from tests.range_matrix_position_error_cells import (
    STATED_POSITION_STDS_M,
    position_error_cells,
    realize_position_error_cell,
)

OTHER_CELL = "100m-four_node_spread-gps_locked-gps"
PLANNED_CELLS = [*NTP_CELLS, OTHER_CELL]
SEEDS = 10
CELLS_BY_ID = {cell.cell_id: cell for cell in all_cells()}


def _row(route: str, cell: str, seed: int, guard: str, **changes) -> MatrixRow:
    right = MatrixRow(
        route, CELL_SET_MATRIX, cell, seed, guard, STATUS_OK, passed=True, achieved="FIX_3D", guaranteed="BEARING_CORRECT",
        max_honest="FIX_3D", outcome=POSITION, position_right=True, range_mode="range_refined", x_m=1.0, y_m=2.0, z_m=3.0,
        position_error_m=1.0, bearing_error_deg=0.1, true_range_m=100.0, claimed_range_m=99.0, confidence=0.2,
        residual_us=2.0, detections=1, guard_seen=guard, guard_checks=int(guard == GUARD_ON),
    )
    return replace(right, **changes)


def _run(route: str = ROUTE_DIRECT, seeds: int = SEEDS) -> dict[tuple[str, int, str], MatrixRow]:
    """A clean run. In the NTP cells the guard turns a wrong near fix into a bearing, as intended."""
    rows = {
        (cell, seed, guard): _row(route, cell, seed, guard)
        for cell in PLANNED_CELLS for seed in range(seeds) for guard in (GUARD_OFF, GUARD_ON)
    }
    for (cell, seed, guard), row in rows.items():
        if cell in NTP_CELLS and guard == GUARD_OFF:
            rows[cell, seed, guard] = replace(row, passed=False, position_right=False, position_error_m=80.0)
        elif cell in NTP_CELLS:
            rows[cell, seed, guard] = _as_bearing(row)
    return rows


def _as_bearing(row: MatrixRow) -> MatrixRow:
    return replace(
        row, outcome=BEARING, position_right=False, range_mode="range_bearing_projected", position_error_m=50.0, guard_acted=1
    )


def _judge(rows: dict) -> tuple[str, str]:
    result = judge_route(list(rows.values()), PLANNED_CELLS, SEEDS)
    return result.verdict, "; ".join(result.reasons)


@pytest.mark.parametrize("route", [ROUTE_DIRECT, ROUTE_SIDECAR])
def test_a_guard_that_only_removes_false_fixes_passes(route: str):
    assert _judge(_run(route))[0] == PASS


@pytest.mark.parametrize("route", [ROUTE_DIRECT, ROUTE_SIDECAR])
@pytest.mark.parametrize("published", [POSITION, WEAK_POSITION])
def test_a_planted_loss_fails_although_the_cell_still_passes(route: str, published: str):
    rows = _run(route)
    rows[OTHER_CELL, 3, GUARD_OFF] = replace(rows[OTHER_CELL, 3, GUARD_OFF], outcome=published)
    planted = rows[OTHER_CELL, 3, GUARD_ON] = _as_bearing(rows[OTHER_CELL, 3, GUARD_ON])
    assert planted.passed
    result = judge_route(list(rows.values()), PLANNED_CELLS, SEEDS)
    assert result.verdict == FAIL
    assert f"1 cells lost a right position: {OTHER_CELL} (1 of {SEEDS})" in "; ".join(result.reasons)
    claimed_count = int(published == POSITION)
    assert any(f"{claimed_count} of these 1 cells lost a position the server claims" in note for note in result.notes)


@pytest.mark.parametrize("cell", NTP_CELLS)
def test_one_failed_run_of_an_ntp_cell_fails(cell: str):
    rows = _run()
    rows[cell, 0, GUARD_ON] = replace(rows[cell, 0, GUARD_ON], passed=False)
    verdict, reasons = _judge(rows)
    assert verdict == FAIL and f"{cell} failed in 1 of {SEEDS} runs" in reasons


@pytest.mark.parametrize("route, failing_with_guard, expected", [
    (ROUTE_DIRECT, 6, FAIL), (ROUTE_DIRECT, 2, PASS), (ROUTE_SIDECAR, 6, FAIL), (ROUTE_SIDECAR, 2, PASS),
])
def test_a_flaky_cell_fails_only_on_a_proven_drop(route: str, failing_with_guard: int, expected: str):
    rows = _run(route)
    for seed in range(SEEDS):
        key = (OTHER_CELL, seed, GUARD_ON)
        rows[key] = replace(rows[key], passed=seed >= failing_with_guard + 1, guard_acted=1)
    first = (OTHER_CELL, 0, GUARD_OFF)
    rows[first] = replace(rows[first], passed=False)
    result = judge_route(list(rows.values()), PLANNED_CELLS, SEEDS)
    assert result.verdict == expected
    # A drop too small to prove is still said.
    assert any("not proven" in note for note in result.notes) == (expected == PASS)


def test_a_sidecar_cell_that_was_only_sometimes_right_is_flaky_not_lost():
    rows = _run(ROUTE_SIDECAR)
    off_miss, on_miss = (OTHER_CELL, 1, GUARD_OFF), (OTHER_CELL, 2, GUARD_ON)
    rows[off_miss] = replace(rows[off_miss], position_right=False)
    rows[on_miss] = replace(rows[on_miss], position_right=False)
    assert _judge(rows)[0] == PASS


def test_a_guard_that_never_acted_is_no_evidence():
    rows = {key: replace(_row(ROUTE_DIRECT, *key), guard_acted=0) for key in _run()}
    assert _judge(rows)[0] == NO_EVIDENCE


def test_missing_and_broken_runs_are_incomplete_and_still_name_the_losses():
    rows = _run()
    rows[OTHER_CELL, 3, GUARD_ON] = _as_bearing(rows[OTHER_CELL, 3, GUARD_ON])
    del rows[OTHER_CELL, 5, GUARD_ON]
    broken = (NTP_CELLS[0], 0, GUARD_ON)
    rows[broken] = MatrixRow(ROUTE_DIRECT, CELL_SET_MATRIX, *broken, status="RuntimeError: no port")
    verdict, reasons = _judge(rows)
    assert verdict == INCOMPLETE
    assert "1 runs broke" in reasons and "2 of 3 cells lack planned seeds" in reasons
    assert "already broken" in reasons and OTHER_CELL in reasons
    assert judge_route([], PLANNED_CELLS, SEEDS).verdict == INCOMPLETE


def test_a_switch_that_did_not_reach_the_solver_is_refused():
    rows = _run()
    key = (OTHER_CELL, 0, GUARD_ON)
    with pytest.raises(ValueError, match="handed the setting 'off'"):
        _judge(rows | {key: replace(rows[key], guard_seen=GUARD_OFF)})


def test_a_direct_result_may_differ_only_where_the_guard_acted():
    rows = _run()
    key = (OTHER_CELL, 0, GUARD_ON)
    with pytest.raises(ValueError, match="x_m differ, but not because of the guard"):
        _judge(rows | {key: replace(rows[key], x_m=1.5)})


def test_rows_survive_the_file_and_doubles_are_refused(tmp_path):
    path = tmp_path / "rows.tsv"
    rows = [_row(ROUTE_DIRECT, OTHER_CELL, 0, GUARD_OFF, violations="a\tb\n\"c"), _row(ROUTE_DIRECT, OTHER_CELL, 0, GUARD_ON, x_m=None)]
    write_header(path)
    append_rows(path, rows)
    assert read_rows([path]) == [replace(rows[0], violations='a b "c'), rows[1]]
    with pytest.raises(FileExistsError):
        write_header(path)
    with pytest.raises(ValueError, match="twice"):
        read_rows([path, path])
    path.write_text(path.read_text(encoding="utf-8")[:-40], encoding="utf-8")
    with pytest.raises(ValueError, match="cut off"):
        read_rows([path])


def _silent_render(cell_id: str) -> RenderedCell:
    return RenderedCell(realize_cell(CELLS_BY_ID[cell_id]), {}, emission_seconds=1.0)


def _result(realized: RealizedCell, *, range_share: float, mode: str, observability: float) -> LocalizationResult:
    truth_m = np.asarray(realized.scene.source_position_enu_m)
    position_m = realized.observer_position_m + range_share * (truth_m - realized.observer_position_m)
    return LocalizationResult(
        position_m=tuple(position_m), confidence=0.3, gdop=1.0, reference_sensor="tetra-a:ch0", tdoa_s={},
        position_covariance_m2=(np.eye(3) * 25.0).tolist(), range_projection_mode=mode, range_observability=observability,
        residual_rms_seconds=2.0e-6, resolved_algorithm="gcc_phat",
    )


@pytest.mark.parametrize("range_share, mode, observability, outcome, right", [
    (1.05, "range_refined", 0.5, POSITION, True),
    (0.2, "range_refined", 0.5, POSITION, False),
    (1.05, "range_refined", 0.01, WEAK_POSITION, True),
    # A placeholder that happens to lie near the truth is still no position.
    (1.05, "range_bearing_projected", 0.05, BEARING, False),
])
def test_a_solve_result_is_scored_as_what_it_publishes(range_share, mode, observability, outcome, right):
    rendered = _silent_render(NTP_CELLS[0])
    scored = scored_result(
        rendered, _result(rendered.realized, range_share=range_share, mode=mode, observability=observability)
    )
    assert (scored["outcome"], scored["position_right"], scored["range_mode"]) == (outcome, right, mode)
    assert scored["position_error_m"] == pytest.approx(abs(range_share - 1.0) * scored["true_range_m"])
    assert (scored["residual_us"], scored["confidence"]) == (pytest.approx(2.0), 0.3)


def test_a_near_collapse_fails_its_cell_and_no_solve_is_only_heard():
    rendered = _silent_render(NTP_CELLS[0])
    collapse = scored_result(rendered, _result(rendered.realized, range_share=0.2, mode="range_refined", observability=0.5))
    assert not collapse["passed"] and "outside stated uncertainty" in collapse["violations"]
    nothing = scored_result(rendered, None)
    assert (nothing["outcome"], nothing["achieved"], nothing["passed"]) == ("nothing", "HEARD", False)


def test_the_direct_route_hands_the_guard_setting_to_the_solver_on_one_rendering():
    off, on = DirectRoute().run(CELL_SET_MATRIX, CELLS_BY_ID["10m-planar_point_coplanar-ntp_timed-hand_measured"], 5050)
    assert (off.guard, off.guard_seen, off.guard_checks) == (GUARD_OFF, GUARD_OFF, 0)
    assert (on.guard, on.guard_seen) == (GUARD_ON, GUARD_ON)
    assert off.status == on.status == STATUS_OK and off.bearing_error_deg is not None


def test_the_solve_gets_the_stated_errors_and_the_stated_positions():
    cell = position_error_cells()[0]
    rendered = render_cell(CELL_SET_POSITION_ERROR, cell, 7)
    arguments = DirectRoute().solve_arguments(rendered)
    assert set(arguments["node_position_std_m"].values()) == {STATED_POSITION_STDS_M[0]}
    assert len(set(arguments["sensor_node_ids"].values())) == len(rendered.realized.reported_nodes)
    true_positions = rendered.realized.scene.sensor_positions_enu_m()
    misplacement = {
        node: arguments["sensor_positions"][sensor] - true_positions[sensor] for sensor, node in arguments["sensor_node_ids"].items()
    }
    assert min(float(np.linalg.norm(shift)) for shift in misplacement.values()) > 0.05


def test_position_error_cells_move_the_nodes_by_the_stated_amount_and_stay_out_of_the_64():
    assert not {cell.cell_id for cell in position_error_cells()} & set(CELLS_BY_ID)
    for std_m in STATED_POSITION_STDS_M:
        cell = next(cell for cell in position_error_cells() if cell.position_source.endswith(f"_{std_m}m"))
        shifts = [
            np.asarray(reported.entered_position_enu_m) - realized.scene.node_position_enu_m(reported.scene_node.node_id)
            for seed in range(40) for realized in [realize_position_error_cell(cell, seed)] for reported in realized.reported_nodes
        ]
        assert np.std(shifts) == pytest.approx(std_m, rel=0.1)
    again = [realize_position_error_cell(cell, 3).scene for _ in range(2)]
    assert again[0] == again[1] != realize_position_error_cell(cell, 4).scene


def test_the_watch_puts_the_real_solver_back():
    real = cartesian_tdoa.solve_cartesian_tdoa, cartesian_tdoa.network_far_field_alternative_if_curvature_unsupported
    with pytest.raises(RuntimeError), watched_guard(cartesian_tdoa):
        raise RuntimeError
    assert real == (cartesian_tdoa.solve_cartesian_tdoa, cartesian_tdoa.network_far_field_alternative_if_curvature_unsupported)


def test_a_broken_job_becomes_rows_that_say_so(monkeypatch: pytest.MonkeyPatch):
    def broken(job):
        raise RuntimeError("no port")

    monkeypatch.setattr(run_guard_matrix, "_solve_job", broken)
    jobs = run_guard_matrix.make_jobs(ROUTE_DIRECT, CELL_SET_MATRIX, [CELLS_BY_ID[OTHER_CELL]], range(1))
    assert [(row.guard, row.status) for row in run_guard_matrix.run_job(jobs[0])] == [
        (GUARD_OFF, "RuntimeError: no port"), (GUARD_ON, "RuntimeError: no port")
    ]


@pytest.mark.parametrize("planted_loss, exit_code, verdict", [(False, 0, PASS), (True, 1, FAIL)])
def test_the_command_judges_the_file(tmp_path, monkeypatch, capsys, planted_loss: bool, exit_code: int, verdict: str):
    rows = _run(seeds=20)
    for cell in CELLS_BY_ID:
        for seed in range(20):
            for guard in (GUARD_OFF, GUARD_ON):
                rows.setdefault((cell, seed, guard), _row(ROUTE_DIRECT, cell, seed, guard))
    if planted_loss:
        rows[OTHER_CELL, 3, GUARD_ON] = _as_bearing(rows[OTHER_CELL, 3, GUARD_ON])
    path = tmp_path / "direct.tsv"
    write_header(path)
    append_rows(path, rows.values())
    monkeypatch.setattr(sys, "argv", ["compare_guard_matrix.py", str(path)])
    assert compare_guard_matrix.main() == exit_code
    printed = capsys.readouterr().out
    assert f"**direct: {verdict}**" in printed
    assert ("- none" in printed) != planted_loss


def test_the_position_error_cells_are_reported_but_never_pass_the_gate(tmp_path, monkeypatch, capsys):
    cell = position_error_cells()[0].cell_id
    near = {"position_right": False, "claimed_range_m": 20.0, "outcome": WEAK_POSITION}
    rows = [replace(_row(ROUTE_DIRECT, cell, 0, guard, **near), cell_set=CELL_SET_POSITION_ERROR) for guard in (GUARD_OFF, GUARD_ON)]
    path = tmp_path / "extra.tsv"
    write_header(path)
    append_rows(path, rows)
    monkeypatch.setattr(sys, "argv", ["compare_guard_matrix.py", str(path)])
    assert compare_guard_matrix.main() == 1
    printed = capsys.readouterr().out
    # One false near fix without the guard, still there with it; one seed of the twenty planned.
    assert f"| {cell} | 1 | BEARING_CORRECT..FIX_3D 1 | 0 -> 0 | 1 -> 1 |" in printed
    assert "**INCOMPLETE**" in printed and "nothing was judged" in printed
