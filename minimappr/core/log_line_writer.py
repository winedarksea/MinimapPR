"""The handler that writes log lines without making the caller wait for the disk.

Outside ``background_writing`` it writes at once, so nothing is lost when the
process ends right after a line. Inside (while the server runs) a thread writes,
because one slow disk write on the event loop would stall audio intake. The
queue is bounded: if the disk stays blocked, lines are dropped and counted.
"""

from __future__ import annotations

import contextlib
import logging
import logging.handlers
import os
import select
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Iterator, TextIO

from minimappr.training.shared_file_lock import try_lock_exclusive

FLUSH_TIMEOUT_SECONDS = 5.0
# A second server with the same role and directory gets the next number.
MAX_FILES_PER_PROCESS_ROLE = 8
# How long one line may wait for a full non-blocking pipe or terminal.
CONSOLE_WRITE_TIMEOUT_SECONDS = 1.0


class _UnbufferedLogStream:
    """The part of a text stream RotatingFileHandler uses, without Python's buffer.

    A buffered stream has a lock that a forked child inherits locked when the fork
    happens mid-write; the child then hangs when it closes or flushes the stream.
    """

    def __init__(self, path: str) -> None:
        self._raw = open(path, "ab", buffering=0)

    def write(self, text: str) -> None:
        remaining = memoryview(text.encode("utf-8", errors="backslashreplace"))
        while remaining:
            remaining = remaining[self._raw.write(remaining) :]

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        return self._raw.seek(offset, whence)

    def tell(self) -> int:
        return self._raw.tell()

    def flush(self) -> None:
        """Nothing is buffered."""

    def close(self) -> None:
        self._raw.close()


class RotatingRoleLogFile(logging.handlers.RotatingFileHandler):
    """A rotating file that one process owns for as long as it runs.

    Two writers would each rename the file under the other, so ownership is an
    OS lock on ``<name>.lock``, which also ends when the process crashes.
    """

    def __init__(self, directory: Path, process_role: str, *, max_bytes: int, backup_count: int) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        path, self._ownership_lock_fd = _claim_log_file(directory, process_role)
        try:
            super().__init__(path, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8")
        except BaseException:
            os.close(self._ownership_lock_fd)
            raise
        self.setFormatter(logging.Formatter("%(message)s"))
        self._failure: str | None = None

    def _open(self) -> _UnbufferedLogStream:
        return _UnbufferedLogStream(self.baseFilename)

    def write_line(self, line: str) -> str | None:
        """Write one line; returns a problem to report, once per run of failures."""
        previous_failure, self._failure = self._failure, None
        self.handle(logging.makeLogRecord({"msg": line}))
        return self._failure if previous_failure is None else None

    def handleError(self, record: logging.LogRecord) -> None:  # noqa: N802 - logging API
        # The standard one prints a traceback per line, which on a full disk floods the plain log.
        self._failure = f"{type(sys.exc_info()[1]).__name__}: {sys.exc_info()[1]}"

    def close_and_disown(self) -> None:
        self.close()
        self.disown_in_forked_child()

    def disown_in_forked_child(self) -> None:
        """Drop the inherited descriptor only: the parent keeps the file and its lock."""
        with contextlib.suppress(OSError):
            os.close(self._ownership_lock_fd)


def _claim_log_file(directory: Path, process_role: str) -> tuple[Path, int]:
    for number in range(1, MAX_FILES_PER_PROCESS_ROLE + 1):
        suffix = "" if number == 1 else f"-{number}"
        path = directory / f"minimappr-{process_role}{suffix}.log"
        lock_fd = os.open(f"{path}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            try_lock_exclusive(lock_fd)
        except BlockingIOError:
            os.close(lock_fd)
            continue
        except BaseException:
            os.close(lock_fd)
            raise
        return path, lock_fd
    raise OSError(f"{MAX_FILES_PER_PROCESS_ROLE} other {process_role} processes already log to {directory}")


def _write_console_line(line: str) -> None:
    # Looked up per line: test runners and daemonizers replace sys.stderr.
    stream = sys.stderr
    if stream is None:
        return
    with contextlib.suppress(OSError, ValueError):  # closed or full: nowhere left to report it
        descriptor = _console_descriptor(stream)
        if descriptor is None:
            stream.write(line + "\n")
            stream.flush()
        else:
            _write_to_descriptor(descriptor, (line + "\n").encode("utf-8", errors="backslashreplace"))


def _console_descriptor(stream: TextIO) -> int | None:
    """Where fork exists, write past the stream: its buffer lock is not fork-safe (see above)."""
    if not hasattr(os, "fork"):
        return None  # a Windows console needs the stream's own encoding
    try:
        return stream.fileno()
    except (AttributeError, OSError, ValueError):  # replaced by an in-memory stream
        return None


def _write_to_descriptor(descriptor: int, data: bytes) -> None:
    deadline = time.monotonic() + CONSOLE_WRITE_TIMEOUT_SECONDS
    remaining = memoryview(data)
    while remaining:
        try:
            remaining = remaining[os.write(descriptor, remaining) :]
        except BlockingIOError:  # someone made the shared pipe or terminal non-blocking
            wait_seconds = deadline - time.monotonic()
            if wait_seconds <= 0:
                raise
            poller = select.poll()
            poller.register(descriptor, select.POLLOUT)
            poller.poll(wait_seconds * 1_000)


class ProcessLogHandler(logging.Handler):
    def __init__(self, *, log_file: RotatingRoleLogFile | None, queue_capacity_lines: int) -> None:
        super().__init__()
        self._log_file = log_file
        self._queue_capacity_lines = queue_capacity_lines
        self._background_users = 0
        self._reset_threading_state()

    def _reset_threading_state(self) -> None:
        self._waiting_lines: deque[str] = deque()
        self._lines_dropped = 0
        # Guards the queue only and is never held during a write, so a caller never waits for the disk on it.
        self._state = threading.Condition()
        self._output_lock = threading.RLock()
        # While this thread exists every line goes through the queue, which keeps the order.
        self._writer_thread: threading.Thread | None = None
        self._writer_busy = False

    def emit(self, record: logging.LogRecord) -> None:
        # Formatted here, not in the writer: the details may be mutable objects still in use.
        try:
            line = self.format(record)
        except Exception:  # noqa: BLE001 - a bad log call must not break its caller
            self.handleError(record)
            return
        with self._state:
            if self._writer_thread is not None:
                if len(self._waiting_lines) >= self._queue_capacity_lines:
                    self._lines_dropped += 1
                else:
                    self._waiting_lines.append(line)
                    self._state.notify_all()
                return
        self._write_lines([line])

    @contextlib.contextmanager
    def background_writing(self) -> Iterator[None]:
        with self._state:
            self._background_users += 1
            if self._writer_thread is None:
                self._writer_thread = threading.Thread(target=self._writer_loop, name="log-writer", daemon=True)
                self._writer_thread.start()
        try:
            yield
        finally:
            with self._state:
                self._background_users = max(0, self._background_users - 1)
                self._state.notify_all()
            self.flush()

    def _writer_loop(self) -> None:
        while True:
            with self._state:
                self._writer_busy = False
                self._state.notify_all()
                self._state.wait_for(lambda: self._waiting_lines or self._background_users == 0)
                if not self._waiting_lines:
                    self._writer_thread = None
                    self._state.notify_all()
                    return
                lines = list(self._waiting_lines)
                self._waiting_lines.clear()
                dropped, self._lines_dropped = self._lines_dropped, 0
                self._writer_busy = True
            self._write_lines(lines)
            if dropped:
                self._write_notice(f"The log could not be written fast enough: {dropped} line(s) are missing here")

    def _write_lines(self, lines: list[str]) -> None:
        with self._output_lock:
            for line in lines:
                _write_console_line(line)
                if self._log_file is not None:
                    problem = self._log_file.write_line(line)
                    if problem is not None:
                        self._write_notice(f"Cannot write the log file {self._log_file.baseFilename}: {problem}")

    def _write_notice(self, message: str) -> None:
        record = logging.LogRecord(__name__, logging.WARNING, __file__, 0, message, None, None)
        line = self.format(record)
        _write_console_line(line)
        if self._log_file is not None:
            self._log_file.write_line(line)

    def flush(self) -> None:
        """Wait until every queued line is written, but not forever on a blocked disk."""

        def everything_is_written() -> bool:
            if self._background_users == 0:
                return self._writer_thread is None
            return not self._waiting_lines and not self._writer_busy

        with self._state:
            self._state.wait_for(everything_is_written, timeout=FLUSH_TIMEOUT_SECONDS)

    def close(self) -> None:
        """Also called by ``logging.shutdown`` at exit, after an uncaught exception too."""
        with self._state:
            self._background_users = 0
            self._state.notify_all()
        self.flush()
        log_file, self._log_file = self._log_file, None
        if log_file is not None:
            log_file.close_and_disown()
        super().close()

    def continue_in_forked_child(self) -> None:
        """The writer thread did not survive the fork, and the file belongs to the parent."""
        self._background_users = 0
        self._reset_threading_state()
        log_file, self._log_file = self._log_file, None
        if log_file is not None:
            log_file.disown_in_forked_child()
