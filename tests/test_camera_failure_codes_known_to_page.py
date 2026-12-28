"""The page must know every code with which a requested camera move can fail.

After a ``FAILED`` move the page keeps the camera's Stop unless the code shows that the camera rests.
A code it does not know counts as "may still turn", which is safe but asks for a needless Stop, so a
new one has to be put into one of the two lists of ``minimappr-frontend/src/api/ptz.rs`` on purpose.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]
EFFECTORS = REPOSITORY / "minimappr" / "core" / "effectors"
PAGE_CODES = REPOSITORY / "minimappr-frontend" / "src" / "api" / "ptz.rs"

# Errors whose first argument is the code. Others have it as ``reason=``.
_CODE_IS_FIRST_ARGUMENT = {"SlewError", "ReolinkCameraError", "UpwardMoveRefused"}
# Its codes answer calibration requests; an aim turns the only one it can meet into ``REJECTED``.
_CALIBRATION_ERROR = "CalibrationError"
# These answer only calibration requests.
_CALIBRATION_MODULES = {"calibration_check", "ptz_calibration_control"}
# Raised while connecting or taking a still, never by a move.
_NOT_FROM_A_MOVE = {"onvif_package_missing", "rtsp_frame_grab_failed", "snapshot_unsupported"}
# ``short_failure_reason`` of a plain ``TimeoutError``.
_FROM_BUILTIN_ERRORS = {"timeout"}
# Codes that are worked out, with where they come from; ``_worked_out_codes`` reads those.
_WORKED_OUT = {
    ("reolink_motor_orders", "UpwardMoveRefused"),
    # A failed still or arrival after an aim that succeeded.
    ("ptz_requested_aim", "ExecutionResult"),
    # Codes of the same errors, passed on.
    ("automatic_aim", "ExecutionResult"),
    ("follow_session", "ExecutionResult"),
    ("onvif_ptz", "ExecutionResult"),
    ("ptz_automatic_control", "ExecutionResult"),
    ("ptz_capture", "ExecutionResult"),
    ("ptz_movement", "ExecutionResult"),
    ("registry", "ExecutionResult"),
}


def _trees() -> dict[str, ast.Module]:
    return {path.stem: ast.parse(path.read_text(encoding="utf-8")) for path in EFFECTORS.glob("*.py")}


def _text_constants(trees: dict[str, ast.Module]) -> dict[str, str]:
    return {
        target.id: node.value.value
        for tree in trees.values()
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        for target in node.targets
        if isinstance(target, ast.Name)
    }


def _worked_out_codes(tree: ast.Module, constants: dict[str, str]) -> set[str]:
    """What the ``why_not_...`` checks of an upward move can return."""
    return {
        constants[name.id]
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef) and function.name.startswith("why_not_")
        for returned in ast.walk(function)
        if isinstance(returned, ast.Return) and returned.value is not None
        for name in ast.walk(returned.value)
        if isinstance(name, ast.Name) and name.id in constants
    }


def _code_argument(call: ast.Call) -> ast.expr | None:
    name = getattr(call.func, "id", None) or getattr(call.func, "attr", None)
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    if name == "ExecutionResult":
        status = keywords.get("status")
        is_failed = isinstance(status, ast.Constant) and status.value == "FAILED"
        return keywords.get("failure_class") if is_failed else None
    if name in _CODE_IS_FIRST_ARGUMENT and call.args:
        return call.args[0]
    if name is not None and name.endswith(("Error", "Refused")) and name != _CALIBRATION_ERROR:
        return keywords.get("reason")
    return None


def _failure_codes_of_moves() -> tuple[set[str], set[tuple[str, str]]]:
    trees = _trees()
    constants = _text_constants(trees)
    codes = _worked_out_codes(trees["upward_move_limit"], constants) | _FROM_BUILTIN_ERRORS
    worked_out = set()
    for module, tree in trees.items():
        if module in _CALIBRATION_MODULES:
            continue
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
            code = _code_argument(call)
            if isinstance(code, ast.Constant) and isinstance(code.value, str):
                codes.add(code.value)
            elif isinstance(code, ast.Name) and code.id in constants:
                codes.add(constants[code.id])
            elif code is not None:
                worked_out.add((module, getattr(call.func, "id", None) or call.func.attr))
    return codes - _NOT_FROM_A_MOVE, worked_out


def _page_list(name: str) -> set[str]:
    found = re.search(rf"const {name}: \[&str; \d+\] = \[(.*?)\];", PAGE_CODES.read_text(encoding="utf-8"), re.DOTALL)
    assert found is not None, f"{name} is not in {PAGE_CODES.name}"
    return set(re.findall(r'"([^"]+)"', found.group(1)))


def test_the_page_names_every_code_of_a_failed_move() -> None:
    codes, _ = _failure_codes_of_moves()
    at_rest = _page_list("FAILURES_WITH_CAMERA_AT_REST")
    may_turn = _page_list("FAULTS_AFTER_WHICH_IT_MAY_TURN")
    assert not at_rest & may_turn
    assert codes - at_rest - may_turn == set(), "decide whether the camera rests after these"
    assert (at_rest | may_turn) - codes == set(), "the server has no such code any more"


def test_no_other_place_works_out_a_code() -> None:
    _, worked_out = _failure_codes_of_moves()
    assert worked_out == _WORKED_OUT, "make sure that the test above sees the codes of a new place"
