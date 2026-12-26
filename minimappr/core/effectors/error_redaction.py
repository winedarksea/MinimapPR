"""Keep camera credentials out of logs and API responses.

Camera requests carry secrets in places that error text repeats verbatim: the
Reolink token is a query parameter, ONVIF snapshot URIs and RTSP URLs may embed
the login, and ``httpx`` logs every request URL at INFO.

Contract: logs use ``describe_error_safely``; API responses use only
``short_failure_reason``.
"""

from __future__ import annotations

import logging
import re
from typing import Iterable
from urllib.parse import quote, quote_plus

_URL_PATTERN = re.compile(r"\b[a-z][a-z0-9+.\-]*://\S+", re.IGNORECASE)
_SECRET_PARAMETER_PATTERN = re.compile(r"\b(token|password|passwd|pwd)(\s*[=:]\s*)\S+", re.IGNORECASE)


def redact_text(text: str, *, secrets: Iterable[str] = ()) -> str:
    redacted = _URL_PATTERN.sub("<url>", text)
    for secret in secrets:
        if not secret:
            continue
        for form in {secret, quote(secret, safe=""), quote_plus(secret)}:
            redacted = redacted.replace(form, "<redacted>")
    return _SECRET_PARAMETER_PATTERN.sub(r"\1\2<redacted>", redacted)


def describe_error_safely(exc: BaseException, *, secrets: Iterable[str] = ()) -> str:
    """Log-line description of an exception with URLs and secrets removed."""
    message = redact_text(str(exc), secrets=secrets)
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def short_failure_reason(exc: BaseException) -> str:
    """Machine-readable reason for API responses; never the exception's text."""
    if isinstance(exc, TimeoutError):
        return "timeout"
    return getattr(exc, "reason", None) or type(exc).__name__


class _RequestUrlQueryFilter(logging.Filter):
    """Reduce URLs in ``httpx`` request log lines to scheme, host and path."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                f"{argument.scheme}://{argument.host}{argument.path}"
                if hasattr(argument, "scheme") and hasattr(argument, "path")
                else argument
                for argument in record.args
            )
        return True


_REQUEST_URL_QUERY_FILTER = _RequestUrlQueryFilter()


def strip_url_queries_from_httpx_logs() -> None:
    """Idempotent: ``addFilter`` ignores a filter that is already attached."""
    logging.getLogger("httpx").addFilter(_REQUEST_URL_QUERY_FILTER)
