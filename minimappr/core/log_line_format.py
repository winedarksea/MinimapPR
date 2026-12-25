"""One log line: local time with offset, level, process role, logger, message, details.

``2026-12-25T03:00:00.123-06:00 WARNING ingest minimappr.core.ingest: Detected gap | node_id=a missed_frames=3``

The details are the caller's ``extra=`` fields, which the standard formatter
drops. They come from many call sites, so anything that looks like a credential
is masked here rather than trusted to every caller.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime
from typing import Any

from minimappr.core.logging_ring import caller_supplied_details

# A detail can be a whole buffer snapshot; past this it no longer helps in a text log
# (the in-memory ring behind /api/v1/system/logs keeps it in full).
MAX_DETAIL_VALUE_CHARACTERS = 500
REDACTED_VALUE = "[redacted]"

_SECRET_WORDS = r"token|passw|pwd|secret|api_?key|private_?key|credential|authorization|cookie"
_SECRET_DETAIL_NAME = re.compile(_SECRET_WORDS, re.IGNORECASE)
_URL_USER_INFO = re.compile(r"(?<=://)[^/\s@\"']+@")
_SECRET_ASSIGNMENT = re.compile(rf"((?:{_SECRET_WORDS})\w*\s*=\s*)[^&\s\"',;]+", re.IGNORECASE)
_NEEDS_QUOTES = re.compile(r"[\s\"|=]|^$")


def _without_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            name: REDACTED_VALUE if _SECRET_DETAIL_NAME.search(str(name)) else _without_secrets(item)
            for name, item in value.items()
        }
    if isinstance(value, list):
        return [_without_secrets(item) for item in value]
    if isinstance(value, str):
        return _SECRET_ASSIGNMENT.sub(rf"\1{REDACTED_VALUE}", _URL_USER_INFO.sub(f"{REDACTED_VALUE}@", value))
    return value


def _detail_text(value: Any) -> str:
    if isinstance(value, str) and not _NEEDS_QUOTES.search(value):
        text = value
    else:
        # JSON also escapes newlines, so a detail never splits the line.
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= MAX_DETAIL_VALUE_CHARACTERS:
        return text
    return f"{text[:MAX_DETAIL_VALUE_CHARACTERS]}...({len(text)} characters)"


def format_details(record: logging.LogRecord) -> str:
    """``name=value`` pairs of the record's ``extra`` fields, or an empty string."""
    details = _without_secrets(caller_supplied_details(record))
    return " ".join(f"{name}={_detail_text(value)}" for name, value in details.items())


class ProcessLogFormatter(logging.Formatter):
    def __init__(self, process_role: str) -> None:
        super().__init__()
        self._process_role = process_role

    def formatMessage(self, record: logging.LogRecord) -> str:  # noqa: N802 - logging API
        # Not format(): the standard one appends the traceback after this line.
        # With the offset, lines stay comparable with GPS time and other devices' logs.
        moment = datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="milliseconds")
        line = f"{moment} {record.levelname} {self._process_role} {record.name}: {record.message}"
        details = format_details(record)
        return f"{line} | {details}" if details else line
