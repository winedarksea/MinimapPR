"""Masks credentials in log text: messages, detail values and tracebacks.

Best effort on free text. Every pattern is anchored on ``://`` or a credential
word, so ordinary lines cost one linear scan and stay as they are.
"""

from __future__ import annotations

import re

REDACTED_VALUE = "[redacted]"

# Up to the last @ before whitespace, a double quote or another URL, because cameras
# are configured with unescaped passwords that contain @ or /. A port followed by a
# path ("//host:80/a@b") is not a password.
_URL_USER_AND_PASSWORD = re.compile(
    r"(?<=://)[^\s:/@\"'<>\[\]]*:(?!\d{1,5}(?:[/?#\"]|$))(?:(?!://)[^\s\"<>])*@"
)
_URL_USER_ONLY = re.compile(r"(?<=://)[^\s:/@\"'<>\[\]]+@")

_ALWAYS_SECRET = r"passw(?:or)?d|passphrase|pwd|secret|api[_-]?key|private[_-]?key|(?<=[_-])token"
_QUOTE = r"\\?[\"']"
_UNSET_VALUE = r"(?:None|null|True|False)\b"
_VALUE = r"\\?\"(?:[^\"\\]|\\[^\"])*\\?\"|\\?'(?:[^'\\]|\\[^'])*\\?'|(?:b(?=['\"]))?[^\s&\"']+"
# name=value, name: value, 'name': 'value'
_ASSIGNED_SECRET = re.compile(
    rf"((?:{_ALWAYS_SECRET})(?:{_QUOTE})?\s*[:=]\s*)(?!{_UNSET_VALUE})(?:{_VALUE})", re.IGNORECASE
)
# "token" is also an ordinary word ("Unexpected token: }"), so it needs a = or a quoted name.
_ASSIGNED_TOKEN = re.compile(
    rf"((?:token|credentials?)(?:=|{_QUOTE}\s*:\s*))(?!{_UNSET_VALUE})(?:{_VALUE})", re.IGNORECASE
)
# Header values have several parts ("Bearer ...", "a=1; b=2").
_SECRET_HEADER = re.compile(rf"((?:authorization|cookie)(?:{_QUOTE})?\s*[:=]\s*(?:{_QUOTE})?)[^\"'\r\n]+", re.IGNORECASE)


def mask_secrets(text: str) -> str:
    if "://" in text:
        text = _URL_USER_AND_PASSWORD.sub(f"{REDACTED_VALUE}@", text)
        text = _URL_USER_ONLY.sub(f"{REDACTED_VALUE}@", text)
    if ":" in text or "=" in text:
        for pattern in (_SECRET_HEADER, _ASSIGNED_SECRET, _ASSIGNED_TOKEN):
            text = pattern.sub(rf"\1{REDACTED_VALUE}", text)
    return text
