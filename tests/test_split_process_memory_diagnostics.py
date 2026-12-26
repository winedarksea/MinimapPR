"""Split mode: the API process's diagnostics name the memory of both processes.

The web client only reaches the API process, but the classifiers (and so most of
the memory) live in the ingest process.
"""

from __future__ import annotations

import socket
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minimappr.api.process_memory_routes import PROCESS_MEMORY_PATH, PROCESS_MEMORY_TIMEOUT_SECONDS
from minimappr.main import app
from tests.test_ingest_process_split import _configure_split_api_role, _fake_ingest_worker

DIAGNOSTICS_PATH = "/api/v1/system/diagnostics"
# The endpoint's other work, on a busy machine.
_OTHER_WORK_ALLOWANCE_SECONDS = 3.0


def test_api_process_reports_both_processes(monkeypatch, tmp_path: Path) -> None:
    _configure_split_api_role(monkeypatch, tmp_path, "memory-both")
    ingest_memory = {"resident_bytes": 6_400_000_000, "anonymous_executable_mapped_bytes": 2_850_000_000}
    observed = _fake_ingest_worker(monkeypatch, {"pid": 4242, "memory": ingest_memory})
    with TestClient(app) as client:
        diagnostics = client.get(DIAGNOSTICS_PATH).json()
    assert observed["url"] == f"http://127.0.0.1:19091{PROCESS_MEMORY_PATH}"
    assert diagnostics["process_memory_by_role"]["ingest"] == {
        "available": True,
        "pid": 4242,
        "memory": ingest_memory,
        "unavailable_reason": None,
    }
    own = diagnostics["process_memory_by_role"]["api"]
    assert own["available"] is True
    assert own["pid"] == diagnostics["process"]["pid"]
    assert own["memory"] == diagnostics["process"]["memory"]


def test_stopped_ingest_process_reads_unavailable(monkeypatch, tmp_path: Path) -> None:
    _configure_split_api_role(monkeypatch, tmp_path, "memory-stopped")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        monkeypatch.setenv("MINIMAPPR_INGEST_PORT", str(probe.getsockname()[1]))
        with TestClient(app) as client:
            response = client.get(DIAGNOSTICS_PATH)
    assert response.status_code == 200
    ingest = response.json()["process_memory_by_role"]["ingest"]
    assert ingest["available"] is False
    assert ingest["memory"] is None
    assert "unreachable" in ingest["unavailable_reason"]


def test_hung_ingest_process_does_not_stall_the_page(monkeypatch, tmp_path: Path) -> None:
    _configure_split_api_role(monkeypatch, tmp_path, "memory-hung")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()  # connects, never answers
        monkeypatch.setenv("MINIMAPPR_INGEST_PORT", str(listener.getsockname()[1]))
        with TestClient(app) as client:
            started = time.monotonic()
            response = client.get(DIAGNOSTICS_PATH)
            elapsed_seconds = time.monotonic() - started
    assert response.status_code == 200
    assert response.json()["process_memory_by_role"]["ingest"]["available"] is False
    assert elapsed_seconds < PROCESS_MEMORY_TIMEOUT_SECONDS + _OTHER_WORK_ALLOWANCE_SECONDS


@pytest.mark.parametrize("worker_answer", [[], {}, {"detail": "old version"}])
def test_answer_without_memory_reads_unavailable(monkeypatch, tmp_path: Path, worker_answer) -> None:
    _configure_split_api_role(monkeypatch, tmp_path, "memory-odd")
    _fake_ingest_worker(monkeypatch, worker_answer)
    with TestClient(app) as client:
        ingest = client.get(DIAGNOSTICS_PATH).json()["process_memory_by_role"]["ingest"]
    assert ingest["available"] is False
    assert ingest["unavailable_reason"]


def test_ingest_process_serves_its_own_memory(monkeypatch, tmp_path: Path) -> None:
    _configure_split_api_role(monkeypatch, tmp_path, "memory-ingest")
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", "ingest")
    with TestClient(app) as client:
        answer = client.get(PROCESS_MEMORY_PATH).json()
        assert set(answer) == {"pid", "memory"}
        assert "process_memory_by_role" not in client.get(DIAGNOSTICS_PATH).json()


def test_combined_process_diagnostics_are_unchanged(monkeypatch, tmp_path: Path) -> None:
    _configure_split_api_role(monkeypatch, tmp_path, "memory-combined")
    monkeypatch.setenv("MINIMAPPR_PROCESS_ROLE", "combined")
    with TestClient(app) as client:
        assert "process_memory_by_role" not in client.get(DIAGNOSTICS_PATH).json()
