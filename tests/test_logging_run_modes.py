"""The plain log of a real server process, in every way the server can be started.

Each run mode is started as an operator would start it, with stdout and stderr
redirected to one file. A probe thread (injected through ``sitecustomize``, so
the command line stays the real one) logs one record with ``extra`` details
from inside every process once the server is up.
"""

from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
STARTUP_TIMEOUT_SECONDS = 90.0
SHUTDOWN_TIMEOUT_SECONDS = 40.0
PROBE_TIMEOUT_SECONDS = 15.0
PROBE_SECRET = "hunter2-must-not-be-logged"
LOG_LINE = re.compile(
    r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}[+-]\d\d:\d\d (DEBUG|INFO|WARNING|ERROR|CRITICAL) (combined|api|ingest) \S+: "
)
PROBE_SITECUSTOMIZE = f"""
import logging, os, threading, time

def _probe():
    while not os.path.exists(os.environ["MINIMAPPR_TEST_PROBE_TRIGGER"]):
        time.sleep(0.05)
    # A library that configures logging late must not add a second copy.
    logging.basicConfig(level=logging.INFO)
    logging.getLogger("minimappr.probe").warning(
        "Probe message",
        extra={{"probe_detail": "detail-of-%d" % os.getpid(), "mqtt_password": "{PROBE_SECRET}"}},
    )

if "MINIMAPPR_TEST_PROBE_TRIGGER" in os.environ:
    threading.Thread(target=_probe, daemon=True).start()
"""


def free_port() -> int:
    with socket.socket() as port_probe:
        port_probe.bind(("127.0.0.1", 0))
        return port_probe.getsockname()[1]


def is_healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
            return response.status == 200
    except OSError:
        return False


def wait_until(condition, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.1)
    return condition()


def run_server_with_probe(tmp_path: Path, mode: str, extra_environment: dict[str, str] | None = None) -> str:
    """Start the server in ``mode``, probe it, stop it with SIGTERM; returns the redirected log."""
    port, ingest_port = free_port(), free_port()
    injected_modules = tmp_path / "injected"
    injected_modules.mkdir()
    (injected_modules / "sitecustomize.py").write_text(PROBE_SITECUSTOMIZE)
    trigger = tmp_path / "probe.trigger"
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(injected_modules), str(REPOSITORY_ROOT), os.environ.get("PYTHONPATH", "")]),
        "MINIMAPPR_TEST_PROBE_TRIGGER": str(trigger),
        "MINIMAPPR_HOST": "127.0.0.1",
        "MINIMAPPR_PORT": str(port),
        "MINIMAPPR_INGEST_HOST": "127.0.0.1",
        "MINIMAPPR_DB_PATH": str(tmp_path / "server.db"),
        "MINIMAPPR_FEDERATION_ENABLED": "false",
        "MINIMAPPR_INGEST_SIDECAR_ENABLED": "false",
        "MINIMAPPR_INGEST_BACKEND": "python",
        **(extra_environment or {}),
    }
    environment.pop("MINIMAPPR_PROCESS_ROLE", None)
    environment.pop("MINIMAPPR_INGEST_PORT", None)
    command = [sys.executable, "-m", "minimappr"]
    ready_ports, expected_processes = [port], 1
    if mode == "split":
        environment["MINIMAPPR_INGEST_PORT"] = str(ingest_port)
        command.append("serve")
        ready_ports, expected_processes = [port, ingest_port], 2
    elif mode == "combined":
        command.append("serve")
    elif mode == "api":
        environment["MINIMAPPR_INGEST_PORT"] = str(ingest_port)
        environment["MINIMAPPR_DIRECT_INGEST_ENABLED"] = "false"
        command.append("api")
    elif mode == "ingest":
        environment["MINIMAPPR_INGEST_PORT"] = str(ingest_port)
        command.append("ingest")
        ready_ports = [ingest_port]
    else:
        assert mode == "uvicorn"
        command = [sys.executable, "-m", "uvicorn", "minimappr.main:app", "--host", "127.0.0.1", "--port", str(port)]

    log_path = tmp_path / "server.log"
    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            command, cwd=tmp_path, env=environment, stdout=log_file, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        assert wait_until(
            lambda: process.poll() is not None or all(is_healthy(p) for p in ready_ports), STARTUP_TIMEOUT_SECONDS
        ), log_path.read_text()
        assert process.poll() is None, log_path.read_text()
        trigger.touch()
        assert wait_until(
            lambda: log_path.read_text().count("Probe message") >= expected_processes, PROBE_TIMEOUT_SECONDS
        ), log_path.read_text()
        time.sleep(0.5)  # a second copy, if any, is written right after the first
        # The whole group, as systemd and Ctrl+C do.
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=SHUTDOWN_TIMEOUT_SECONDS)
        # In split mode the ingest process may outlive its parent by a moment.
        wait_until(lambda: not process_group_exists(process.pid), SHUTDOWN_TIMEOUT_SECONDS)
    finally:
        if process_group_exists(process.pid):
            os.killpg(process.pid, signal.SIGKILL)
        if process.poll() is None:
            process.wait(timeout=5)
    return log_path.read_text()


def process_group_exists(group_id: int) -> bool:
    try:
        os.killpg(group_id, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX process groups")
@pytest.mark.parametrize(
    ("mode", "process_roles"),
    [
        ("combined", ["combined"]),
        ("split", ["api", "ingest"]),
        ("api", ["api"]),
        ("ingest", ["ingest"]),
        ("uvicorn", ["combined"]),
    ],
)
def test_details_appear_once_per_process_in_the_plain_log(tmp_path: Path, mode: str, process_roles: list[str]) -> None:
    log_text = run_server_with_probe(tmp_path, mode)

    probe_lines = [line for line in log_text.splitlines() if "Probe message" in line]
    assert len(probe_lines) == len(process_roles), log_text
    details = re.findall(r"probe_detail=(detail-of-\d+)", log_text)
    assert len(details) == len(set(details)) == len(process_roles), probe_lines
    assert sorted(LOG_LINE.match(line).group(2) for line in probe_lines if LOG_LINE.match(line)) == process_roles, probe_lines
    assert PROBE_SECRET not in log_text

    # uvicorn's own messages take the same format, once, including the very last
    # ones: the process dies from the re-raised SIGTERM right after them.
    for uvicorn_message in ("Application startup complete.", "Application shutdown complete.", "Finished server process"):
        uvicorn_lines = [line for line in log_text.splitlines() if uvicorn_message in line]
        assert len(uvicorn_lines) == len(process_roles), (uvicorn_message, log_text)
        assert all(LOG_LINE.match(line) for line in uvicorn_lines), uvicorn_lines
    assert "color_message" not in log_text

    # Only plain uvicorn logs requests; there they take the same format too.
    request_lines = [line for line in log_text.splitlines() if "GET /health" in line]
    assert bool(request_lines) == (mode == "uvicorn")
    assert all(LOG_LINE.match(line) for line in request_lines), request_lines


@pytest.mark.skipif(os.name == "nt", reason="uses POSIX process groups")
def test_split_processes_write_separate_rotating_files(tmp_path: Path) -> None:
    log_directory = tmp_path / "logs"
    run_server_with_probe(tmp_path, "split", {"MINIMAPPR_LOG_FILE_DIR": str(log_directory)})

    for role, other_role in (("api", "ingest"), ("ingest", "api")):
        text = (log_directory / f"minimappr-{role}.log").read_text()
        assert text.count("Probe message") == 1
        assert f" {role} " in text and f" {other_role} minimappr" not in text
        assert PROBE_SECRET not in text
