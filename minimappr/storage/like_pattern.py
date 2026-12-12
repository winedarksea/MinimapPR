"""Literal-match ``LIKE`` patterns.

``%`` and ``_`` inside a user-supplied value are wildcards to ``LIKE``: an
unescaped session id of ``%`` matched (and deleted) every session's rows.
"""

from __future__ import annotations

import json

LIKE_ESCAPE_CHARACTER = "\\"


def escape_like_literal(value: str) -> str:
    """Escape ``value`` so ``LIKE ... ESCAPE '\\'`` matches it literally."""
    return (
        value.replace(LIKE_ESCAPE_CHARACTER, LIKE_ESCAPE_CHARACTER * 2)
        .replace("%", LIKE_ESCAPE_CHARACTER + "%")
        .replace("_", LIKE_ESCAPE_CHARACTER + "_")
    )


def json_string_member_like_patterns(key: str, value: str) -> tuple[str, str]:
    """Patterns matching ``"key":"value"`` in compact and spaced JSON encodings.

    The value is JSON-encoded first so a quote or backslash in it matches the
    way it was stored.
    """
    encoded_key = escape_like_literal(json.dumps(key))
    encoded_value = escape_like_literal(json.dumps(value))
    return (
        f"%{encoded_key}:{encoded_value}%",
        f"%{encoded_key}: {encoded_value}%",
    )
