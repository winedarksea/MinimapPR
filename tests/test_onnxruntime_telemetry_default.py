"""ONNX Runtime's usage reports to Microsoft are off by default.

Importing it is enough to start them, and it reads the switch only then. These tests never load it.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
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


def test_this_test_run_has_telemetry_off() -> None:
    """Some test modules load onnxruntime before anything of ours; conftest.py must come first."""
    conftest = (REPOSITORY_ROOT / "tests/conftest.py").read_text(encoding="utf-8")
    assert re.search(r"^import minimappr\b", conftest, re.MULTILINE)


def test_every_script_that_loads_onnxruntime_has_the_switch() -> None:
    loads_onnxruntime = re.compile(r"^\s*(import|from) onnxruntime\b", re.MULTILINE)
    sets_the_switch = re.compile(rf"^\s*(import|from) minimappr\b|setdefault\(\"{TELEMETRY_SWITCH}\"", re.MULTILINE)
    scripts = {path: path.read_text(encoding="utf-8") for path in (REPOSITORY_ROOT / "scripts").rglob("*.py")}
    loading = {path: text for path, text in scripts.items() if loads_onnxruntime.search(text)}
    assert loading
    without = [str(path.relative_to(REPOSITORY_ROOT)) for path, text in loading.items() if not sets_the_switch.search(text)]
    assert without == []
