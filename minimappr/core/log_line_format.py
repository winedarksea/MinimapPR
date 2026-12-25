"""One log line: local time with offset, level, process role, logger, message, details.

``2026-12-25T03:00:00.123-06:00 WARNING ingest minimappr.core.ingest: Detected gap | node_id=a missed_frames=3``

The details are the caller's ``extra=`` fields, which the standard formatter drops.
A record is always one line, plus indented lines for a traceback: messages and
details can hold text a node sent, which must not be able to forge a line.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, tzinfo
from typing import Any

from minimappr.core.logging_ring import caller_supplied_details
from minimappr.core.secret_masking import REDACTED_VALUE, mask_secrets

# A detail can be a whole buffer snapshot; past this it no longer helps in a text log
# (the in-memory ring behind /api/v1/system/logs keeps it in full).
MAX_DETAIL_VALUE_CHARACTERS = 500
TRACEBACK_INDENT = "    "

_SECRET_DETAIL_NAME = re.compile(
    r"token|passw|passphrase|pwd|secret|api_?key|private_?key|credential|authorization|cookie", re.IGNORECASE
)
_NEEDS_QUOTES = re.compile(r"[\s\"|=]|^$")
# Everything a terminal or a line-splitting reader acts on, except tab.
_CONTROL_CHARACTER = re.compile("[\x00-\x08\x0a-\x1f\x7f-\x9f\u2028\u2029]")
# UTC offsets only change on a quarter hour.
_UTC_OFFSET_VALID_SECONDS = 900


def _escape_control_characters(text: str) -> str:
    return _CONTROL_CHARACTER.sub(lambda match: match.group().encode("unicode_escape").decode("ascii"), text)


def _without_secrets(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            name: REDACTED_VALUE if _SECRET_DETAIL_NAME.search(str(name)) else _without_secrets(item)
            for name, item in value.items()
        }
    if isinstance(value, list):
        return [_without_secrets(item) for item in value]
    return mask_secrets(value) if isinstance(value, str) else value


def _detail_text(value: Any) -> str:
    if isinstance(value, str) and not _NEEDS_QUOTES.search(value):
        text = value
    else:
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
        self._utc_offset: tuple[int, tzinfo | None] = (-1, None)

    def format(self, record: logging.LogRecord) -> str:
        line = f"{self._timestamp(record.created)} {record.levelname} {self._process_role} {record.name}: "
        line += mask_secrets(record.getMessage())
        details = format_details(record)
        if details:
            line = f"{line} | {details}"
        output_lines = [_escape_control_characters(line)]
        if record.exc_info:
            output_lines += self._indented(self.formatException(record.exc_info))
        if record.stack_info:
            output_lines += self._indented(self.formatStack(record.stack_info))
        return "\n".join(output_lines)

    def _timestamp(self, created_seconds: float) -> str:
        # With the offset, lines stay comparable with GPS time and other devices' logs.
        # Cached because the C library's time zone lock is not fork-safe: a child forked
        # while another thread converts a time would hang on its first log line.
        quarter_hour = int(created_seconds // _UTC_OFFSET_VALID_SECONDS)
        cached_quarter_hour, time_zone = self._utc_offset
        if cached_quarter_hour != quarter_hour:
            time_zone = datetime.fromtimestamp(created_seconds).astimezone().tzinfo
            self._utc_offset = (quarter_hour, time_zone)
        return datetime.fromtimestamp(created_seconds, time_zone).isoformat(timespec="milliseconds")

    @staticmethod
    def _indented(text: str) -> list[str]:
        # An exception's text can hold a line that looks like a log line; the indent tells them apart.
        return [TRACEBACK_INDENT + _escape_control_characters(line) for line in mask_secrets(text).split("\n")]
