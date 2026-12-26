"""Dead client connections must be closed, live slow ones kept, and both counted."""

from __future__ import annotations

import json
import logging
import os
import pickle
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from uvicorn.protocols.http.auto import AutoHTTPProtocol
from uvicorn.protocols.http.h11_impl import H11Protocol

import minimappr.__main__ as minimappr_cli
from minimappr.config import Settings
from minimappr.core import tcp_keepalive
from minimappr.core.tcp_keepalive import (
    KeepaliveConnectionMixin,
    KeepaliveHttpProtocol,
    TcpKeepaliveOptions,
    enable_tcp_keepalive,
    open_connection_count,
    uvicorn_http_protocol,
)
from tests.uvicorn_thread_server import UvicornThreadServer, wait_until

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FAST_OPTIONS = TcpKeepaliveOptions(idle_seconds=1, probe_interval_seconds=1, probe_count=2)
linux_only = pytest.mark.skipif(sys.platform != "linux", reason="reads Linux socket options")


class KeepaliveH11Protocol(KeepaliveConnectionMixin, H11Protocol):
    pass


def _keepalive_state(accepted_socket) -> tuple[int, int, int, int]:
    return (
        accepted_socket.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE),
        accepted_socket.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE),
        accepted_socket.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL),
        accepted_socket.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT),
    )


def _uvicorn_kwargs_for_run_mode(monkeypatch: pytest.MonkeyPatch, run_mode: str) -> dict[str, object]:
    """The arguments ``python -m minimappr`` hands to uvicorn.run in this mode."""
    captured: dict[str, object] = {}
    monkeypatch.setattr(minimappr_cli.uvicorn, "run", lambda _app, **kwargs: captured.update(kwargs))
    # main() writes these straight to os.environ; registering them makes monkeypatch restore them.
    for name in (
        "MINIMAPPR_PROCESS_ROLE",
        "MINIMAPPR_INGEST_BACKEND",
        "MINIMAPPR_DIRECT_INGEST_ENABLED",
        "MINIMAPPR_INGEST_SIDECAR_ENABLED",
        "MINIMAPPR_INGEST_PORT",
    ):
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    if run_mode == "supervised":
        monkeypatch.setenv("MINIMAPPR_INGEST_PORT", "8081")
        monkeypatch.setenv("MINIMAPPR_INGEST_BACKEND", "python")
        monkeypatch.setattr(minimappr_cli, "_start_python_ingest_process", lambda _settings: None)
        monkeypatch.setattr(minimappr_cli, "_wait_for_python_ingest_ready", lambda _process, *, settings: None)
        monkeypatch.setattr(minimappr_cli, "_stop_python_ingest_process", lambda _process: None)
    minimappr_cli.main([] if run_mode in {"combined", "supervised"} else [run_mode])
    assert captured, "uvicorn.run was not called"
    return captured


@linux_only
@pytest.mark.parametrize("event_loop", ["asyncio", "uvloop"])
@pytest.mark.parametrize("run_mode", ["combined", "supervised", "api", "ingest"])
def test_accepted_sockets_use_the_configured_keepalive(monkeypatch, run_mode: str, event_loop: str) -> None:
    if event_loop == "uvloop":
        pytest.importorskip("uvloop")
    monkeypatch.setenv("MINIMAPPR_TCP_KEEPALIVE_IDLE_SECONDS", "31")
    monkeypatch.setenv("MINIMAPPR_TCP_KEEPALIVE_PROBE_INTERVAL_SECONDS", "11")
    monkeypatch.setenv("MINIMAPPR_TCP_KEEPALIVE_PROBE_COUNT", "4")
    uvicorn_kwargs = _uvicorn_kwargs_for_run_mode(monkeypatch, run_mode)

    with UvicornThreadServer(**{**uvicorn_kwargs, "loop": event_loop}) as server, server.connect():
        assert wait_until(lambda: len(server.accepted_sockets()) == 1)
        assert _keepalive_state(server.accepted_sockets()[0]) == (1, 31, 11, 4)


@pytest.mark.parametrize("run_mode", ["combined", "supervised", "api", "ingest"])
def test_no_server_cancels_requests_at_shutdown_but_each_gives_up_stalled_uploads(monkeypatch, run_mode: str) -> None:
    """uvicorn's own limit would also cancel a write half way."""
    monkeypatch.setenv("MINIMAPPR_SHUTDOWN_UPLOAD_WAIT_SECONDS", "3")
    arguments = _uvicorn_kwargs_for_run_mode(monkeypatch, run_mode)
    assert arguments.get("timeout_graceful_shutdown") is None
    assert arguments["http"].keywords["stalled_upload_wait_seconds"] == 3


def test_default_settings_close_a_dead_peer_within_about_a_minute() -> None:
    assert TcpKeepaliveOptions.from_settings(Settings()).dead_peer_timeout_seconds == 60


@pytest.mark.parametrize(
    "setting",
    ["tcp_keepalive_idle_seconds", "tcp_keepalive_probe_interval_seconds", "tcp_keepalive_probe_count"],
)
def test_settings_reject_values_the_kernel_would_refuse(setting: str) -> None:
    for refused_value in (0, 100_000):
        with pytest.raises(ValueError, match=setting.upper()):
            Settings(**{setting: refused_value})


def test_the_http_implementation_uvicorn_picks_is_kept() -> None:
    assert issubclass(KeepaliveHttpProtocol, AutoHTTPProtocol)


def test_protocol_factory_can_be_sent_to_a_uvicorn_worker_process() -> None:
    factory = pickle.loads(pickle.dumps(uvicorn_http_protocol(FAST_OPTIONS)))
    assert factory.func is KeepaliveHttpProtocol
    assert factory.keywords == {"tcp_keepalive_options": FAST_OPTIONS, "stalled_upload_wait_seconds": 8.0}


class _RefusingSocket:
    def __init__(self) -> None:
        self.attempted_options: list[tuple[int, int]] = []

    def setsockopt(self, level: int, option: int, _value: int) -> None:
        self.attempted_options.append((level, option))
        raise OSError("not supported")


def test_refused_options_are_all_tried_and_reported_once(monkeypatch, caplog) -> None:
    monkeypatch.setattr(tcp_keepalive, "_reported_option_failures", set())
    refusing_socket = _RefusingSocket()
    with caplog.at_level(logging.WARNING, logger=tcp_keepalive.__name__):
        enable_tcp_keepalive(refusing_socket, FAST_OPTIONS)
        first_pass_warning_count = len(caplog.records)
        enable_tcp_keepalive(refusing_socket, FAST_OPTIONS)
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE) in refusing_socket.attempted_options
    assert first_pass_warning_count == len(refusing_socket.attempted_options) / 2
    assert len(caplog.records) == first_pass_warning_count


def test_a_refused_option_does_not_drop_the_connection(monkeypatch) -> None:
    refusing_socket = _RefusingSocket()
    real_enable = tcp_keepalive.enable_tcp_keepalive
    monkeypatch.setattr(
        tcp_keepalive, "enable_tcp_keepalive", lambda _socket, options: real_enable(refusing_socket, options)
    )
    with UvicornThreadServer(http=uvicorn_http_protocol(FAST_OPTIONS)) as server:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/", data=b"abc", timeout=5) as response:
            assert response.read() == b"3"
    assert refusing_socket.attempted_options


@pytest.mark.parametrize("protocol_class", [KeepaliveHttpProtocol, KeepaliveH11Protocol])
def test_slow_but_live_client_is_not_dropped(protocol_class) -> None:
    quiet_seconds = FAST_OPTIONS.dead_peer_timeout_seconds + 1.5
    with UvicornThreadServer(http=uvicorn_http_protocol(FAST_OPTIONS, protocol_class)) as server:
        with server.connect() as slow_client:
            time.sleep(quiet_seconds)  # connected, no request yet
            slow_client.sendall(b"POST / HTTP/1.1\r\nHost: node\r\nContent-Length: 4\r\n\r\nab")
            time.sleep(quiet_seconds)  # stalled in the middle of the body
            slow_client.sendall(b"cd")
            response = slow_client.recv(4096)
    assert response.startswith(b"HTTP/1.1 200")
    assert response.endswith(b"4")


@linux_only
@pytest.mark.parametrize("scenario", ["forgets", "unreachable"])
def test_vanished_peer_is_closed(scenario: str) -> None:
    namespace_command = ["unshare", "--map-root-user", "--net"]
    if shutil.which("ip") is None or shutil.which("unshare") is None:
        pytest.skip("needs the ip and unshare tools")
    if subprocess.run([*namespace_command, "true"], capture_output=True).returncode != 0:
        pytest.skip("this machine does not allow unprivileged network namespaces")
    completed = subprocess.run(
        [*namespace_command, sys.executable, "-m", "tests.vanished_peer_keepalive_scenario", scenario],
        cwd=REPOSITORY_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0 and "scenario passed" in completed.stdout, completed.stderr


@pytest.mark.parametrize("protocol_class", [KeepaliveHttpProtocol, KeepaliveH11Protocol])
def test_open_connection_count_follows_http_and_websocket_connections(protocol_class) -> None:
    websocket_client = pytest.importorskip("websockets.sync.client")
    with UvicornThreadServer(http=uvicorn_http_protocol(FAST_OPTIONS, protocol_class)) as server:
        clients = [server.connect() for _ in range(3)]
        assert wait_until(lambda: open_connection_count() == 3)
        clients.pop().close()
        assert wait_until(lambda: open_connection_count() == 2)

        # An upgrade moves the connection to another protocol object, which must
        # neither lose it from the count nor leave it there after it closes.
        with websocket_client.connect(f"ws://127.0.0.1:{server.port}/") as websocket:
            websocket.send("hello")
            assert websocket.recv() == "hello"
            assert open_connection_count() == 3
        assert wait_until(lambda: open_connection_count() == 2)

        for client in clients:
            client.close()
        assert wait_until(lambda: open_connection_count() == 0)


def test_ingest_process_reports_its_open_connections(tmp_path: Path) -> None:
    with socket.socket() as port_probe:
        port_probe.bind(("127.0.0.1", 0))
        port = port_probe.getsockname()[1]
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(REPOSITORY_ROOT), os.environ.get("PYTHONPATH", "")]),
        "MINIMAPPR_INGEST_HOST": "127.0.0.1",
        "MINIMAPPR_INGEST_PORT": str(port),
        "MINIMAPPR_DB_PATH": str(tmp_path / "ingest.db"),
        "MINIMAPPR_FEDERATION_ENABLED": "false",
    }
    log_path = tmp_path / "ingest.log"
    with log_path.open("w") as log_file:
        process = subprocess.Popen(
            [sys.executable, "-m", "minimappr", "ingest"],
            cwd=tmp_path,
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )

    def reported_open_connections() -> int | None:
        url = f"http://127.0.0.1:{port}/api/v1/system/diagnostics"
        with urllib.request.urlopen(url, timeout=10) as response:
            return json.load(response)["http_server"]["open_connections"]

    def is_ready() -> bool:
        assert process.poll() is None, log_path.read_text()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as response:
                return response.status == 200
        except OSError:
            return False

    try:
        assert wait_until(is_ready, 90.0), log_path.read_text()
        # Each reading includes the connection that asks for it.
        assert wait_until(lambda: reported_open_connections() == 1)
        with socket.create_connection(("127.0.0.1", port)):
            assert wait_until(lambda: reported_open_connections() == 2)
        assert wait_until(lambda: reported_open_connections() == 1)
    finally:
        process.terminate()
        process.wait(timeout=30)
