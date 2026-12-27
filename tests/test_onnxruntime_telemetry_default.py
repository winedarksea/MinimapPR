"""ONNX Runtime's usage reports to Microsoft are off by default.

Importing it is enough to start them, and it reads the switch only then. These tests never load it.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TELEMETRY_SWITCH = "ORT_DISABLE_TELEMETRY"

# Reports the switch at the moment the library would load, and stops it from loading.
_IMPORT_ONNXRUNTIME = f"""
import os, sys
class StopBeforeLoading:
    def find_spec(self, name, path=None, target=None):
        if name == "onnxruntime":
            print(repr(os.environ.get({TELEMETRY_SWITCH!r})))
            raise SystemExit(0)
sys.meta_path.insert(0, StopBeforeLoading())
import {{first_import}}
import onnxruntime
"""


def _switch_when_onnxruntime_loads(first_import: str, **environment: str) -> str:
    child_environment = {key: value for key, value in os.environ.items() if key != TELEMETRY_SWITCH}
    child_environment.update(environment)
    completed = subprocess.run(
        [sys.executable, "-c", _IMPORT_ONNXRUNTIME.format(first_import=first_import)],
        cwd=REPOSITORY_ROOT,
        env=child_environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return completed.stdout.strip().splitlines()[-1]


@pytest.mark.parametrize(
    "first_import", ["minimappr", "minimappr.__main__", "minimappr.main", "minimappr.sidecar_classifier_helper", "minimappr.sim.run_demo"]
)
def test_telemetry_is_off_before_onnxruntime_loads(first_import: str) -> None:
    assert _switch_when_onnxruntime_loads(first_import) == "'1'"


def test_an_explicit_telemetry_choice_is_kept() -> None:
    assert _switch_when_onnxruntime_loads("minimappr", **{TELEMETRY_SWITCH: "0"}) == "'0'"


@pytest.mark.parametrize("empty_value", ["", "  "])
def test_an_empty_choice_counts_as_none(empty_value: str) -> None:
    assert _switch_when_onnxruntime_loads("minimappr", **{TELEMETRY_SWITCH: empty_value}) == "'1'"


@pytest.mark.parametrize(("switch", "expected_calls"), [("1", 1), (" On ", 1), ("0", 0), ("false", 0)])
def test_the_windows_event_switch_follows_the_same_choice(monkeypatch: pytest.MonkeyPatch, switch: str, expected_calls: int) -> None:
    """The Windows builds do not read the variable; only the library's own function stops their events."""
    from minimappr.classifiers.onnxruntime_loading import import_onnxruntime

    calls: list[None] = []
    stand_in = types.ModuleType("onnxruntime")
    stand_in.disable_telemetry_events = lambda: calls.append(None)
    monkeypatch.setitem(sys.modules, "onnxruntime", stand_in)
    monkeypatch.setenv(TELEMETRY_SWITCH, switch)
    assert import_onnxruntime() is stand_in
    assert len(calls) == expected_calls


def test_this_test_run_has_telemetry_off() -> None:
    """Some test modules load onnxruntime before anything of ours; conftest.py must come first."""
    conftest = (REPOSITORY_ROOT / "tests/conftest.py").read_text(encoding="utf-8")
    assert re.search(r"^import minimappr\b", conftest, re.MULTILINE)


# tf2onnx loads onnxruntime by itself while it converts.
_LOADING_LIBRARIES = ("onnxruntime", "tf2onnx")
_LOADER_FILE = "minimappr/classifiers/onnxruntime_loading.py"


def _names_a_loading_library(name: str | None) -> bool:
    return (name or "").split(".")[0] in _LOADING_LIBRARIES


def _calls(node: ast.AST, function_name: str) -> bool:
    return isinstance(node, ast.Call) and ast.unparse(node.func).split(".")[-1] == function_name


def _library_load_lines(tree: ast.Module) -> list[int]:
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            loads = any(_names_a_loading_library(alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            loads = node.level == 0 and _names_a_loading_library(node.module)
        elif _calls(node, "import_module") or _calls(node, "importorskip") or _calls(node, "__import__"):
            loads = bool(node.args) and isinstance(node.args[0], ast.Constant) and _names_a_loading_library(str(node.args[0].value))
        elif isinstance(node, ast.List):  # a child process: [sys.executable, "-m", "tf2onnx.convert", ...]
            values = [element.value if isinstance(element, ast.Constant) else None for element in node.elts]
            loads = any(flag == "-m" and _names_a_loading_library(str(module)) for flag, module in zip(values, values[1:]))
        else:
            continue
        if loads:
            lines.append(node.lineno)
    return lines


def _switch_line(tree: ast.Module) -> int | None:
    """First top-level statement that sets the switch: later ones, or ones inside a function, may run too late."""
    for statement in tree.body:
        if isinstance(statement, ast.Import) and any(alias.name.split(".")[0] == "minimappr" for alias in statement.names):
            return statement.lineno
        if isinstance(statement, ast.ImportFrom) and statement.level == 0 and (statement.module or "").split(".")[0] == "minimappr":
            return statement.lineno
        if isinstance(statement, ast.Assign) and ast.unparse(statement.targets[0]) == f"os.environ['{TELEMETRY_SWITCH}']":
            return statement.lineno
    return None


def _loads_before_the_switch(source: str) -> list[int]:
    tree = ast.parse(source)
    switch_line = _switch_line(tree)
    return [line for line in _library_load_lines(tree) if switch_line is None or line < switch_line]


@pytest.mark.parametrize(
    ("source", "early_lines"),
    [
        ("import minimappr\nimport onnxruntime", []),
        ("import onnxruntime\nimport minimappr", [1]),
        ("import minimappr_py\nimport onnxruntime", [2]),
        ("def convert():\n    import tf2onnx\n", [2]),
        ("def f():\n    import minimappr\n    from onnxruntime import quantization\n", [3]),
        ("import os\nos.environ['ORT_DISABLE_TELEMETRY'] = '1'\nimport tf2onnx.convert", []),
        ("command = [executable, '-m', 'tf2onnx.convert']", [1]),
        ("importlib.import_module('onnxruntime.quantization')", [1]),
    ],
)
def test_the_order_check_itself(source: str, early_lines: list[int]) -> None:
    assert _loads_before_the_switch(source) == early_lines


def _python_files() -> dict[str, str]:
    skipped_directories = {".git", "node_modules", "target", "build", ".venv", "__pycache__"}
    files = {}
    for directory, subdirectories, names in os.walk(REPOSITORY_ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in skipped_directories]
        for name in names:
            if name.endswith(".py"):
                path = Path(directory) / name
                files[path.relative_to(REPOSITORY_ROOT).as_posix()] = path.read_text(encoding="utf-8")
    return files


def test_no_file_loads_onnxruntime_before_the_switch() -> None:
    early = {}
    for name, source in _python_files().items():
        # Our package's __init__ runs before its modules, and conftest.py before the tests.
        if name.startswith(("minimappr/", "tests/")) or not any(library in source for library in _LOADING_LIBRARIES):
            continue
        if lines := _loads_before_the_switch(source):
            early[name] = lines
    assert early == {}


def test_the_server_loads_onnxruntime_in_one_place() -> None:
    """Elsewhere the Windows events would stay on."""
    loading = [
        name
        for name, source in _python_files().items()
        if name.startswith("minimappr/") and "onnxruntime" in source and _library_load_lines(ast.parse(source))
    ]
    assert loading == [_LOADER_FILE]
