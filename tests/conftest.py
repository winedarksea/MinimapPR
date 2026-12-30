from __future__ import annotations

import functools
import sys
import threading
from pathlib import Path

import aiosqlite.core
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Sets library defaults (ONNX Runtime telemetry off) before a test module loads the library.
import minimappr  # noqa: E402, F401


# A test that fails before `storage.close()` leaves its connection's thread waiting, and the
# interpreter joins such threads at exit: the run printed its summary and then never ended.
aiosqlite.core.Thread = functools.partial(threading.Thread, daemon=True)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """pytest-xdist sends captured output as UTF-8; a test that logs a lone surrogate killed its worker."""
    report = (yield).get_result()
    report.sections = [
        (name, content.encode("utf-8", "backslashreplace").decode("utf-8")) for name, content in report.sections
    ]


@pytest.fixture(autouse=True)
def _remove_process_logging():
    """A test that ran the app's lifespan must not leave its log setup to the next test."""
    yield
    logging_setup = sys.modules.get("minimappr.core.logging_setup")
    if logging_setup is not None:
        logging_setup.uninstall_process_logging()


HEURISTIC_ROUTING_JSON = """{
  "version": 1,
  "classifiers": {"heuristic": {"backend": "heuristic"}},
  "contexts": {
    "detection_trigger": {"run": ["heuristic"]},
    "localized_render": {"run": ["heuristic"]},
    "omni_continuous": {"run": ["heuristic"]}
  },
  "chains": [],
  "triggers": []
}
"""


@pytest.fixture
async def temp_storage(tmp_path):
    """An initialized `Storage` on a per-test SQLite file, closed on teardown.

    Building this by hand is repeated across many test modules; new tests should
    take this fixture rather than add another copy.
    """
    from minimappr.storage.db import Storage

    store = Storage(tmp_path / "test.db")
    await store.initialize()
    try:
        yield store
    finally:
        await store.close()


@pytest.fixture(autouse=True)
def _isolate_config_overrides(monkeypatch, tmp_path):
    """Point the persisted-overrides file at a per-test tmp path.

    Without this, ``PATCH /api/v1/config`` (which now persists to YAML) would
    write the repo's default ``data/config.yml`` and pollute other tests.
    """
    monkeypatch.setenv("MINIMAPPR_CONFIG_PATH", str(tmp_path / "config.yml"))


@pytest.fixture(autouse=True)
def _heuristic_classifier_routing(monkeypatch, tmp_path):
    """Default every test to heuristic-only classifier routing.

    The shipped routing config always runs YAMNet (+BirdNET) — loading real
    models in every TestClient/from_env test would be prohibitively slow.
    Tests exercising real routing write their own config and re-set
    MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH. Every context names the heuristic
    explicitly: a context with zero runnable members is a factory error.
    """
    routing_path = tmp_path / "classifier_routing.json"
    routing_path.write_text(HEURISTIC_ROUTING_JSON, encoding="utf-8")
    monkeypatch.setenv("MINIMAPPR_CLASSIFIER_ROUTING_CONFIG_PATH", str(routing_path))
    return routing_path

