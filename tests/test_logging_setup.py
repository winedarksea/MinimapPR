"""Behaviour of the process log setup that does not need a whole server."""

from __future__ import annotations

import io
import logging
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.core import log_line_writer
from minimappr.core.log_line_format import MAX_DETAIL_VALUE_CHARACTERS, ProcessLogFormatter
from minimappr.core.logging_setup import LoggingOptions, application_logging, configure_process_logging
from minimappr.core.secret_masking import mask_secrets

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OPTIONS = LoggingOptions(
    process_role="ingest",
    level="INFO",
    file_directory=None,
    file_max_bytes=2_000,
    file_backup_count=2,
    queue_capacity_lines=100,
)
probe_logger = logging.getLogger("minimappr.logging_setup_test")


class CapturedConsole:
    """Everything written to stderr so far (``capsys`` hands out each piece once)."""

    def __init__(self, capsys) -> None:
        self._capsys = capsys
        self._text = ""

    def getvalue(self) -> str:
        self._text += self._capsys.readouterr().err
        return self._text


@pytest.fixture
def console(capsys) -> CapturedConsole:
    return CapturedConsole(capsys)


class BlockableConsole(io.StringIO):
    """A stderr whose disk can stall."""

    def __init__(self) -> None:
        super().__init__()
        self.disk_is_free = threading.Event()
        self.disk_is_free.set()

    def write(self, text: str) -> int:
        self.disk_is_free.wait(timeout=30)
        return super().write(text)


def format_record(message: str = "Message", exc_info=None, **details) -> str:
    record = logging.LogRecord("minimappr.x", logging.WARNING, "x.py", 1, message, None, exc_info)
    record.__dict__.update(details)
    return ProcessLogFormatter("api").format(record)


def test_details_never_contain_credentials() -> None:
    line = format_record(
        hass_mqtt_password="pw-one",
        federation_auth_token="pw-two",
        broker="mqtt://minimappr:pw-three@broker.lan:1883",
        request={"headers": {"Authorization": "Bearer pw-four"}, "url": "http://peer/x?token=pw-five&node=a"},
        node_id="node-a",
    )
    assert "pw-" not in line
    assert "node_id=node-a" in line and "broker.lan:1883" in line and "node=a" in line


def test_a_record_stays_on_one_line_and_bounded_and_the_traceback_follows_the_details() -> None:
    line = format_record(note="two\nlines", buffer_snapshot=[{"sensor_id": "s", "end_time_ns": 1}] * 500)
    assert "\n" not in line
    assert len(line) < 2 * MAX_DETAIL_VALUE_CHARACTERS
    try:
        raise ValueError("boom")
    except ValueError:
        with_traceback = format_record(exc_info=sys.exc_info(), node_id="a").splitlines()
    assert with_traceback[0].endswith("| node_id=a")
    assert with_traceback[-1] == "    ValueError: boom"


@pytest.mark.parametrize(
    "text",
    [
        "rtsp://bob:S3CRET@cam/x",
        "rtsp://bob:pa@S3CRET@cam/x",
        "rtsp://bob:pa/S3CRET@cam/x",
        "rtsp://bob:12'S3CRET@cam/x",
        "http://S3CRET@host/x",
        "rtsp://a:S3CRET@one/x and rtsp://b:S3CRET@two/x",
        "password='S3CRET'",
        "password=S3CRET",
        "Client(password='S3 CRET', node='a')",
        '{"password": "S3CRET"}',
        "{'hass_mqtt_password':'S3CRET'}",
        '{\\"password\\": \\"S3CRET\\"}',
        "password: S3CRET",
        "api_key=S3CRET",
        "access_token: S3CRET",
        "GET /x?token=S3CRET&node=a",
        "Authorization: Bearer S3CRET",
        "Cookie: a=1; session=S3CRET",
    ],
)
def test_credentials_are_masked_in_messages_details_and_tracebacks(text: str) -> None:
    try:
        raise ConnectionError(text)
    except ConnectionError:
        line = format_record(f"Cannot connect to {text}", exc_info=sys.exc_info(), problem=text)
    assert "CRET" not in line and "[redacted]" in line


@pytest.mark.parametrize(
    "text",
    [
        "HTTP GET http://127.0.0.1:8081/api/v1/x?mail=a@b.c failed",
        "Listening on http://[::1]:8080/ and tcp://0.0.0.0:80",
        "Mail a@b.c about 10:30, ratio 3:4",
        "Unexpected token: }",
        "max_tokens=5 token_count=3 tokens: 7",
        "password=None passwords match, password accepted",
        "Secretary bird detected with confidence=0.8 at node:ch0",
    ],
)
def test_ordinary_text_is_not_masked(text: str) -> None:
    assert format_record(text).endswith(text)


def test_masking_long_text_is_cheap() -> None:
    for text in ("password" * 20_000, "://a:" * 20_000, "x" * 200_000, "a://b:" + "c/@" * 60_000, "token='" + "\\" * 100_000):
        started = time.perf_counter()
        mask_secrets(text)
        assert time.perf_counter() - started < 1.0, text[:20]


def test_text_from_a_node_cannot_forge_a_log_line() -> None:
    forged = "2026-12-25T00:00:00.000-06:00 ERROR api x: forged"
    try:
        raise ValueError(f"bad id a\n{forged}")
    except ValueError:
        lines = format_record(
            f"Node a\r\n{forged}\u2028{forged}\x1b[2J joined", exc_info=sys.exc_info(), node_id=f"a\x85{forged}"
        ).splitlines()
    assert "\\r\\n2026" in lines[0] and "\\u2028" in lines[0] and "\\x1b[2J" in lines[0] and "\\x85" in lines[0]
    assert all(line.startswith("    ") for line in lines[1:])
    assert lines[1] == "    Traceback (most recent call last):"


def test_uvicorn_colour_copy_is_not_a_detail() -> None:
    assert "|" not in format_record(color_message="\x1b[36mMessage")


def test_a_basic_config_before_or_after_does_not_add_a_second_copy(console) -> None:
    root = logging.getLogger()
    earlier = logging.StreamHandler()  # what basicConfig installs
    root.addHandler(earlier)
    try:
        configure_process_logging(OPTIONS)
        logging.basicConfig(level=logging.DEBUG)
        probe_logger.warning("once", extra={"detail": 1})
    finally:
        root.removeHandler(earlier)
    assert console.getvalue().count("once | detail=1") == 1
    assert console.getvalue().count("once") == 1
    assert root.level == logging.INFO


def test_repeated_app_lifespans_do_not_stack_handlers_or_threads(console) -> None:
    settings = Settings()
    root = logging.getLogger()
    handlers_before = len(root.handlers)
    for _ in range(3):
        with application_logging(settings):
            assert sum(thread.name == "log-writer" for thread in threading.enumerate()) == 1
            probe_logger.info("during")
        assert len(root.handlers) == handlers_before + 1
    assert not any(thread.name == "log-writer" for thread in threading.enumerate())
    assert console.getvalue().count("during") == 3


def test_caplog_still_sees_records_and_details(caplog, console) -> None:
    with application_logging(Settings()):
        probe_logger.info("captured", extra={"detail": 1})
    assert [record.detail for record in caplog.records if record.message == "captured"] == [1]


def test_log_level_is_configurable(console) -> None:
    configure_process_logging(replace(OPTIONS, level="WARNING"))
    probe_logger.info("hidden")
    configure_process_logging(replace(OPTIONS, level="DEBUG"))
    probe_logger.debug("shown")
    assert "hidden" not in console.getvalue() and "shown" in console.getvalue()
    with pytest.raises(ValueError, match="LOG_LEVEL"):
        Settings(log_level="loud")


def test_a_blocked_disk_does_not_block_the_caller_and_losses_are_counted(monkeypatch) -> None:
    console = BlockableConsole()
    monkeypatch.setattr(sys, "stderr", console)
    handler = configure_process_logging(OPTIONS)
    with handler.background_writing():
        console.disk_is_free.clear()
        started = time.perf_counter()
        for index in range(500):
            probe_logger.info("line %03d", index)
        elapsed_seconds = time.perf_counter() - started
        console.disk_is_free.set()
    assert elapsed_seconds < 1.0
    lines = console.getvalue().splitlines()
    written = [line.rsplit(" ", 1)[1] for line in lines if ": line " in line]
    assert written == sorted(written) and OPTIONS.queue_capacity_lines <= len(written) < 500
    # One notice per stalled batch; which batches stall depends on when the writer wakes.
    reported_losses = re.findall(r"could not be written fast enough: (\d+) line", console.getvalue())
    assert sum(map(int, reported_losses)) == 500 - len(written)


def test_shutdown_gives_up_on_a_disk_that_stays_blocked(monkeypatch) -> None:
    console = BlockableConsole()
    monkeypatch.setattr(sys, "stderr", console)
    monkeypatch.setattr(log_line_writer, "FLUSH_TIMEOUT_SECONDS", 0.2)
    handler = configure_process_logging(OPTIONS)
    started = time.perf_counter()
    try:
        with handler.background_writing():
            console.disk_is_free.clear()
            probe_logger.info("stuck")
        assert time.perf_counter() - started < 2.0
    finally:
        console.disk_is_free.set()


def test_the_rotating_file_stays_within_its_limit(tmp_path: Path, console) -> None:
    configure_process_logging(replace(OPTIONS, file_directory=tmp_path))
    for index in range(200):
        probe_logger.info("line %03d", index)
    files = sorted(tmp_path.glob("minimappr-ingest.log*"))
    assert [file.name for file in files if file.suffix != ".lock"] == [
        "minimappr-ingest.log", "minimappr-ingest.log.1", "minimappr-ingest.log.2",
    ]
    assert sum(file.stat().st_size for file in files) <= OPTIONS.file_max_bytes * 3
    assert "line 199" in (tmp_path / "minimappr-ingest.log").read_text()


def test_a_second_process_with_the_same_role_gets_its_own_file(tmp_path: Path, console) -> None:
    configure_process_logging(replace(OPTIONS, file_directory=tmp_path))
    probe_logger.info("from the first")
    run_python(
        f"""
import logging
from pathlib import Path
from minimappr.core.logging_setup import LoggingOptions, configure_process_logging
configure_process_logging(LoggingOptions("ingest", "INFO", Path({str(tmp_path)!r}), 2000, 2, 100))
logging.getLogger("x").info("from the second")
"""
    )
    assert "second" not in (tmp_path / "minimappr-ingest.log").read_text()
    assert "from the second" in (tmp_path / "minimappr-ingest-2.log").read_text()


def test_an_unusable_log_directory_is_reported_and_the_plain_log_continues(tmp_path: Path, console) -> None:
    not_a_directory = tmp_path / "file"
    not_a_directory.write_text("")
    configure_process_logging(replace(OPTIONS, file_directory=not_a_directory))
    probe_logger.info("still logged")
    assert "No log file for this process" in console.getvalue() and "still logged" in console.getvalue()


def test_a_crash_right_after_a_log_line_keeps_the_line(tmp_path: Path) -> None:
    completed = run_python(
        f"""
import logging
from pathlib import Path
from minimappr.core.logging_setup import LoggingOptions, configure_process_logging
handler = configure_process_logging(LoggingOptions("ingest", "INFO", Path({str(tmp_path)!r}), 200_000, 2, 10_000))
handler.background_writing().__enter__()
for index in range(2000):
    logging.getLogger("x").info("line %d.", index)
raise RuntimeError("crash")
""",
        expected_exit_code=1,
    )
    for text in (completed.stderr, (tmp_path / "minimappr-ingest.log").read_text()):
        assert text.count(" x: line ") == 2000 and "line 1999." in text
    assert "RuntimeError: crash" in completed.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX only")
def test_a_forked_child_logs_to_the_console_and_leaves_the_file_to_its_parent(tmp_path: Path) -> None:
    # Classifier workers are forked while the writer thread runs; the thread is gone in the child.
    completed = run_python(
        f"""
import logging, os
from pathlib import Path
from minimappr.core.logging_setup import LoggingOptions, configure_process_logging
handler = configure_process_logging(LoggingOptions("ingest", "INFO", Path({str(tmp_path)!r}), 200_000, 2, 100))
log = logging.getLogger("x")
with handler.background_writing():
    log.info("before the fork")
    child = os.fork()
    if child == 0:
        log.info("from the child")
        os._exit(0)
    assert os.waitpid(child, 0)[1] == 0
    log.info("from the parent")
"""
    )
    assert all(completed.stderr.count(text) == 1 for text in ("before the fork", "from the child", "from the parent"))
    file_text = (tmp_path / "minimappr-ingest.log").read_text()
    assert "from the parent" in file_text and "from the child" not in file_text


FORK_UNDER_LOAD = """
import logging, os, signal, sys, threading, time
from pathlib import Path
from minimappr.core.logging_ring import install_global
from minimappr.core.logging_setup import LoggingOptions, configure_process_logging
handler = configure_process_logging(LoggingOptions("ingest", "INFO", Path(sys.argv[1]), 200_000, 2, 1000))
install_global()
log = logging.getLogger("x")
running = True
def log_constantly():
    while running:
        log.info("y" * 3000)
        time.sleep(0)
hung = 0
with handler.background_writing():
    threads = [threading.Thread(target=log_constantly, daemon=True) for _ in range(2)]
    [thread.start() for thread in threads]
    time.sleep(0.2)
    for _ in range(300):
        child = os.fork()
        if child == 0:
            signal.alarm(10)
            log.info("from the child")
            configure_process_logging(LoggingOptions("ingest", "INFO", None, 200_000, 2, 1000))
            log.info("from the reconfigured child")
            logging.shutdown()
            os._exit(0)
        hung += os.waitpid(child, 0)[1] != 0
    running = False
    [thread.join() for thread in threads]
print("hung", hung)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX only")
def test_children_forked_while_lines_are_being_written_never_hang(tmp_path: Path) -> None:
    completed = run_python(FORK_UNDER_LOAD, str(tmp_path))
    assert completed.stdout.strip() == "hung 0"
    assert completed.stderr.count("from the child") == completed.stderr.count("from the reconfigured child") == 300


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX only")
def test_a_full_non_blocking_pipe_gets_whole_lines(monkeypatch) -> None:
    read_end, write_end = os.pipe()
    os.set_blocking(write_end, False)
    received = bytearray()

    def read_slowly() -> None:
        while chunk := os.read(read_end, 5_000):
            received.extend(chunk)
            time.sleep(0.001)

    reader = threading.Thread(target=read_slowly)
    reader.start()
    with os.fdopen(write_end, "w") as pipe:
        monkeypatch.setattr(sys, "stderr", pipe)
        configure_process_logging(OPTIONS)
        for index in range(10):
            probe_logger.info("%d%s", index, "z" * 50_000)
    reader.join()
    os.close(read_end)
    lines = received.decode().splitlines()
    assert len(lines) == 10 and all(line.endswith("z" * 50_000) for line in lines)


def test_the_file_accepts_text_that_is_not_valid_unicode(tmp_path: Path, console) -> None:
    configure_process_logging(replace(OPTIONS, file_directory=tmp_path))
    probe_logger.info("node %s", "caf\u00e9\ud800")
    assert "node caf\u00e9\\ud800" in (tmp_path / "minimappr-ingest.log").read_text(encoding="utf-8")


def run_python(code: str, *arguments: str, expected_exit_code: int = 0) -> subprocess.CompletedProcess:
    completed = subprocess.run(
        [sys.executable, "-c", code, *arguments],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(REPOSITORY_ROOT), os.environ.get("PYTHONPATH", "")])},
        capture_output=True, text=True, timeout=120,
    )
    assert completed.returncode == expected_exit_code, completed.stderr
    return completed
