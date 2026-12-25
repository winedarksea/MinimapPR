"""The process-wide log setup: who formats and writes every log line.

Without this the setup is whatever a library installs first. ``onvif/client.py``
(python-onvif-zeep-async, imported by the effector registry) calls
``logging.basicConfig(level=INFO)`` on import, which prints neither the time nor
the ``extra`` details, and uvicorn prints its own lines in a third format.

``python -m minimappr`` configures this before uvicorn starts. The app's lifespan
does it again (a no-op when unchanged), so plain ``uvicorn minimappr.main:app``
gets the same log. Nothing here runs on import: scripts and tests that import the
app keep their own logging.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

from minimappr.core.log_line_format import ProcessLogFormatter
from minimappr.core.log_line_writer import ProcessLogHandler, RotatingRoleLogFile

if TYPE_CHECKING:
    from minimappr.config import Settings

logger = logging.getLogger(__name__)

_UVICORN_LOGGER_NAMES = ("uvicorn", "uvicorn.error", "uvicorn.asgi")
_UVICORN_ACCESS_LOGGER_NAME = "uvicorn.access"
# One INFO line per outgoing request, with the full URL: in split mode that is a
# line for every page poll the API process forwards.
_REQUEST_LOGGING_LOGGER_NAMES = ("httpx",)


@dataclass(frozen=True, slots=True)
class LoggingOptions:
    process_role: str
    level: str
    file_directory: Path | None
    file_max_bytes: int
    file_backup_count: int
    queue_capacity_lines: int

    @classmethod
    def from_settings(cls, settings: Settings, *, process_role: str | None = None) -> LoggingOptions:
        return cls(
            process_role=process_role or settings.process_role,
            level=settings.log_level,
            file_directory=Path(settings.log_file_dir) if settings.log_file_dir else None,
            file_max_bytes=settings.log_file_max_bytes,
            file_backup_count=settings.log_file_backup_count,
            queue_capacity_lines=settings.log_queue_capacity_lines,
        )


@dataclass(slots=True)
class _InstalledLogging:
    options: LoggingOptions
    handler: ProcessLogHandler
    # Logger name -> (level, propagate) before the first install, for uninstalling.
    previous_logger_state: dict[str, tuple[int, bool]]


_installed: _InstalledLogging | None = None


def configure_process_logging(options: LoggingOptions) -> ProcessLogHandler:
    """Make this the only console log of the process; safe to call repeatedly."""
    global _installed
    file_problem: OSError | None = None
    if _installed is not None and _installed.options == options:
        handler = _installed.handler
    else:
        if _installed is None:
            previous_logger_state = _logger_state()
        else:
            previous_logger_state = _installed.previous_logger_state
            _detach(_installed.handler)
        log_file = None
        if options.file_directory is not None:
            try:
                log_file = RotatingRoleLogFile(
                    options.file_directory,
                    options.process_role,
                    max_bytes=options.file_max_bytes,
                    backup_count=options.file_backup_count,
                )
            except OSError as exc:
                file_problem = exc  # the plain log still works; a server must not stay down over this
        handler = ProcessLogHandler(log_file=log_file, queue_capacity_lines=options.queue_capacity_lines)
        handler.setFormatter(ProcessLogFormatter(options.process_role))
        _installed = _InstalledLogging(options, handler, previous_logger_state)

    root = logging.getLogger()
    _remove_console_handlers(root)
    if handler not in root.handlers:
        # Also what makes any later basicConfig() a no-op.
        root.addHandler(handler)
    root.setLevel(options.level)
    _adopt_uvicorn_loggers(handler)
    for name in _REQUEST_LOGGING_LOGGER_NAMES:
        logging.getLogger(name).setLevel(logging.NOTSET if root.level <= logging.DEBUG else logging.WARNING)
    if file_problem is not None:
        logger.error("No log file for this process: cannot use %s (%s)", options.file_directory, file_problem)
    return handler


@contextlib.contextmanager
def application_logging(settings: Settings) -> Iterator[None]:
    """Log setup for the app's lifetime; lines are written by a thread meanwhile."""
    with configure_process_logging(LoggingOptions.from_settings(settings)).background_writing():
        yield


def uninstall_process_logging() -> None:
    """Undo :func:`configure_process_logging` (tests share one process)."""
    global _installed
    if _installed is None:
        return
    installed, _installed = _installed, None
    _detach(installed.handler)
    for name, (level, propagate) in installed.previous_logger_state.items():
        previous_logger = logging.getLogger(name or None)
        previous_logger.setLevel(level)
        previous_logger.propagate = propagate


def _detach(handler: ProcessLogHandler) -> None:
    logging.getLogger().removeHandler(handler)
    logging.getLogger(_UVICORN_ACCESS_LOGGER_NAME).removeHandler(handler)
    handler.close()


def _logger_state() -> dict[str, tuple[int, bool]]:
    names = ("", *_UVICORN_LOGGER_NAMES, *_REQUEST_LOGGING_LOGGER_NAMES)
    loggers = {name: logging.getLogger(name or None) for name in names}
    return {name: (named_logger.level, named_logger.propagate) for name, named_logger in loggers.items()}


def _remove_console_handlers(target: logging.Logger) -> bool:
    """Drop what basicConfig or uvicorn installed; files and pytest's handlers stay."""
    console_streams = (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__)
    console_handlers = [
        handler
        for handler in target.handlers
        # The exact type: subclasses (FileHandler, pytest's caplog) are someone's deliberate choice.
        if type(handler) is logging.StreamHandler and handler.stream in console_streams
    ]
    for handler in console_handlers:
        target.removeHandler(handler)
    return bool(console_handlers)


def _adopt_uvicorn_loggers(handler: ProcessLogHandler) -> None:
    for name in _UVICORN_LOGGER_NAMES:
        if _remove_console_handlers(logging.getLogger(name)):
            logging.getLogger(name).propagate = True
    # Attached directly, still not propagating: a line per request at the root would
    # push the pipeline's own records out of the ring behind /api/v1/system/logs.
    # No handler there means access_log=False, which stays off.
    access_logger = logging.getLogger(_UVICORN_ACCESS_LOGGER_NAME)
    if _remove_console_handlers(access_logger):
        access_logger.addHandler(handler)


def _continue_in_forked_child() -> None:
    if _installed is not None:
        _installed.handler.continue_in_forked_child()
        # A later configure call in the child must not think it owns the parent's file.
        _installed.options = replace(_installed.options, file_directory=None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_continue_in_forked_child)
