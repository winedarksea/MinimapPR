"""Stopping and starting ``minimappr serve`` in split mode, with real processes.

The API process starts the ingest process, so it must also take it down: an
ingest process left behind keeps its port, and the next server would silently
talk to that old one.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from minimappr.__main__ import _stop_python_ingest_process
from tests.server_process_support import (
    free_port,
    is_healthy,
    process_group_exists,
    server_environment,
    wait_until,
)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="uses POSIX process groups")

STARTUP_TIMEOUT_SECONDS = 90.0
SHUTDOWN_TIMEOUT_SECONDS = 40.0


class SplitServer:
    def __init__(self, work_directory: Path, name: str, port: int, ingest_port: int) -> None:
        self.port, self.ingest_port = port, ingest_port
        self.log_path = work_directory / f"{name}.log"
        with self.log_path.open("w") as log_file:
            self.process = subprocess.Popen(
                [sys.executable, "-m", "minimappr", "serve"],
                cwd=work_directory,
                env=server_environment(work_directory, port, ingest_port=ingest_port),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    @property
    def log(self) -> str:
        return self.log_path.read_text()

    def wait_until_ready(self) -> None:
        assert wait_until(
            lambda: self.process.poll() is not None or (is_healthy(self.port) and is_healthy(self.ingest_port)),
            STARTUP_TIMEOUT_SECONDS,
        ), self.log
        assert self.process.poll() is None, self.log


@contextmanager
def split_server(work_directory: Path, name: str, port: int, ingest_port: int) -> Iterator[SplitServer]:
    server = SplitServer(work_directory, name, port, ingest_port)
    try:
        yield server
    finally:
        if process_group_exists(server.process.pid):
            os.killpg(server.process.pid, signal.SIGKILL)
        server.process.wait(timeout=5)


@pytest.mark.parametrize("target", ["parent only", "whole group"])
@pytest.mark.parametrize(("stop_signal", "expected_exit"), [(signal.SIGTERM, -signal.SIGTERM), (signal.SIGINT, 0)])
def test_stopping_the_server_stops_its_ingest_process(
    tmp_path: Path, stop_signal: signal.Signals, expected_exit: int, target: str
) -> None:
    with split_server(tmp_path, "server", free_port(), free_port()) as server:
        server.wait_until_ready()
        if target == "parent only":
            os.kill(server.process.pid, stop_signal)
        else:
            os.killpg(server.process.pid, stop_signal)
        # Still "killed by SIGTERM" to a service manager, which counts that as a clean stop.
        assert server.process.wait(timeout=SHUTDOWN_TIMEOUT_SECONDS) == expected_exit, server.log
        # At once: the parent waits for the ingest process before it exits itself.
        assert not process_group_exists(server.process.pid), server.log
        # Both shut down in order rather than being cut off.
        assert server.log.count("Application shutdown complete.") == 2, server.log


def test_sigterm_while_the_ingest_process_is_starting_stops_both(tmp_path: Path) -> None:
    with split_server(tmp_path, "server", free_port(), free_port()) as server:
        assert wait_until(lambda: "Starting MinimapPR Python ingest process" in server.log, STARTUP_TIMEOUT_SECONDS)
        os.kill(server.process.pid, signal.SIGTERM)
        assert server.process.wait(timeout=SHUTDOWN_TIMEOUT_SECONDS) == -signal.SIGTERM, server.log
        assert not process_group_exists(server.process.pid), server.log
        assert "Traceback" not in server.log


def test_a_server_refuses_to_start_on_the_ingest_process_of_a_killed_one(tmp_path: Path) -> None:
    port, ingest_port = free_port(), free_port()
    with split_server(tmp_path, "killed", port, ingest_port) as killed:
        killed.wait_until_ready()
        os.kill(killed.process.pid, signal.SIGKILL)
        killed.process.wait(timeout=5)
        assert is_healthy(ingest_port)
        with split_server(tmp_path, "second", port, ingest_port) as second:
            assert second.process.wait(timeout=STARTUP_TIMEOUT_SECONDS) == 1, second.log
            assert f"Port {ingest_port}" in second.log and "MINIMAPPR_INGEST_PORT" in second.log
            assert "Starting MinimapPR Python ingest process" not in second.log
            assert "Traceback" not in second.log
        assert is_healthy(ingest_port), "the refused server must not touch the running process"


def test_a_signal_during_the_start_of_the_child_waits_until_its_handle_is_kept() -> None:
    program = """
import os, signal
from minimappr.core.sigterm_cleanup import cleanup_on_sigterm
with cleanup_on_sigterm() as sigterm:
    try:
        with sigterm.deferred():
            os.kill(os.getpid(), signal.SIGTERM)
            print("handle kept", flush=True)
        print("not reached", flush=True)
    finally:
        print("cleaned up", flush=True)
"""
    completed = subprocess.run(
        [sys.executable, "-c", program], env=server_environment(Path(), 0), capture_output=True, text=True, timeout=60
    )
    assert completed.stdout.splitlines() == ["handle kept", "cleaned up"]
    assert completed.returncode == -signal.SIGTERM, completed.stderr


def test_a_second_stop_signal_while_waiting_does_not_leave_the_ingest_process_behind() -> None:
    child = subprocess.Popen(
        [sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"],
        stdout=subprocess.PIPE,
    )
    try:
        child.stdout.readline()
        with pytest.raises(KeyboardInterrupt):
            timer = threading.Timer(0.5, os.kill, [os.getpid(), signal.SIGINT])
            timer.start()
            _stop_python_ingest_process(child)
        assert child.wait(timeout=5) == -signal.SIGKILL
    finally:
        child.kill()
        child.wait(timeout=5)
        child.stdout.close()
