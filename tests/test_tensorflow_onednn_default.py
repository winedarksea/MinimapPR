"""TensorFlow's oneDNN option is off by default, so generated code cannot pile up per clip length."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ONEDNN_OPTION = "TF_ENABLE_ONEDNN_OPTS"
MEBIBYTE = 1024 * 1024


def _run_python(code: str, **environment: str) -> str:
    child_environment = {key: value for key, value in os.environ.items() if key != ONEDNN_OPTION}
    child_environment.update(environment)
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY_ROOT,
        env=child_environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    return completed.stdout.strip().splitlines()[-1]


def test_importing_minimappr_turns_onednn_off() -> None:
    assert _run_python(f"import os, minimappr; print(os.environ.get({ONEDNN_OPTION!r}))") == "0"


def test_an_explicit_onednn_choice_is_kept() -> None:
    code = f"import os, minimappr; print(os.environ.get({ONEDNN_OPTION!r}))"
    assert _run_python(code, **{ONEDNN_OPTION: "1"}) == "1"


# 32 different YAMNet patch counts, called from as many threads as the server's
# to_thread pool: oneDNN keeps its kernels per thread and per input shape.
_CLASSIFY_MANY_LENGTHS = """
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from minimappr.classifiers.yamnet import YAMNetClassifier
from minimappr.core.process_memory import read_process_memory
classifier = YAMNetClassifier(min_confidence=0.0)
noise = np.random.default_rng(0).normal(0.0, 0.01, 16000 * 20).astype(np.float32)
classifier.classify(noise[:16000], 16000)
before = read_process_memory()["anonymous_executable_mapped_bytes"]
lengths = [int(16000 * (0.96 + 0.48 * extra_patches)) for extra_patches in range(32)]
with ThreadPoolExecutor(16) as pool:
    list(pool.map(lambda length: classifier.classify(noise[:length], 16000), lengths * 2))
print(json.dumps(read_process_memory()["anonymous_executable_mapped_bytes"] - before))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_generated_code_stays_flat_over_32_clip_lengths() -> None:
    if importlib.util.find_spec("tensorflow") is None:  # importing it here would load it into pytest
        pytest.skip("tensorflow is not installed")
    grown_bytes = json.loads(_run_python(_CLASSIFY_MANY_LENGTHS))
    # Measured 0 with oneDNN off and about 450 MiB with it on.
    assert grown_bytes < 16 * MEBIBYTE
