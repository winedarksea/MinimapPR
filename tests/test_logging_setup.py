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
    assert with_traceback[-1] == "ValueError: boom"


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


def run_python(code: str, *, expected_exit_code: int = 0) -> subprocess.CompletedProcess:
    completed = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(REPOSITORY_ROOT), os.environ.get("PYTHONPATH", "")])},
        capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == expected_exit_code, completed.stderr
    return completed
