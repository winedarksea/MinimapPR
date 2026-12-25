"""Start the real server commands in tests and watch their processes."""

from __future__ import annotations

import os
import socket
import time
import urllib.request
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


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


def process_group_exists(group_id: int) -> bool:
    try:
        os.killpg(group_id, 0)
    except ProcessLookupError:
        return False
    return True


def server_environment(
    work_directory: Path, port: int, *, ingest_port: int | None = None, python_path: tuple[Path, ...] = ()
) -> dict[str, str]:
    """Python ingest without a sidecar, on local ports, with all data in ``work_directory``."""
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [*map(str, python_path), str(REPOSITORY_ROOT), os.environ.get("PYTHONPATH", "")]
        ),
        "MINIMAPPR_HOST": "127.0.0.1",
        "MINIMAPPR_PORT": str(port),
        "MINIMAPPR_INGEST_HOST": "127.0.0.1",
        "MINIMAPPR_DB_PATH": str(work_directory / "server.db"),
        "MINIMAPPR_FEDERATION_ENABLED": "false",
        "MINIMAPPR_INGEST_SIDECAR_ENABLED": "false",
        "MINIMAPPR_INGEST_BACKEND": "python",
    }
    environment.pop("MINIMAPPR_PROCESS_ROLE", None)
    environment.pop("MINIMAPPR_INGEST_PORT", None)
    if ingest_port is not None:
        environment["MINIMAPPR_INGEST_PORT"] = str(ingest_port)
    return environment
