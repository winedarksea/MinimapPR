"""Parse the ``SESSION_ENTRY {json}`` dumpsys line (plan appendix "Scripts").

The phone side (phase I1) owns the exact shape; this is the script's
documented expectation. Keys are looked up snake_case or camelCase and every
field except the line itself is optional, so a richer phone payload parses
unchanged. A *missing line* is an error, never a default: a relay run
without it cannot learn the join code, and an old APK would otherwise look
like a hung relay.

Expected keys (host on the relay shown; joiners carry the same keys with
``join_code`` null)::

    SESSION_ENTRY {"transport": "relay",            # "lan" | "relay" (SessionTransportKind.wireName)
                   "state": "hosting_cellular",     # snake_case SessionEntryState: idle | preparing |
                                                    #   hosting_wifi | hosting_cellular | joined | failed
                   "join_code": "ABCD-123456",      # host on the relay, else null
                   "join_code_expires_at_unix_ms": 1795790867000,
                   "member_count": 3,               # phones in the session, host included
                   "failed_attempts": 1,            # wrong codes typed against this join code
                   "maximum_failed_attempts": 5,
                   "relay_connected": true,
                   "failure_reason": null}
"""

from __future__ import annotations

from dataclasses import dataclass

from session_picture_parsing import SESSION_ENTRY_PREFIX, extract_status_lines, lookup

TRANSPORT_LAN = "lan"
TRANSPORT_RELAY = "relay"
SESSION_ENTRY_TRANSPORTS = (TRANSPORT_LAN, TRANSPORT_RELAY)
ENTRY_STATE_HOSTING_CELLULAR = "hosting_cellular"
ENTRY_STATE_HOSTING_WIFI = "hosting_wifi"
ENTRY_STATE_JOINED = "joined"
ENTRY_STATE_FAILED = "failed"
# Mirrors minimappr-transport join_code.rs: "LLLL-DDDDDD" (4 lookup symbols,
# 6 secret digits). Only the digits are changed for a wrong code, so the
# relay still resolves the lookup half and the host sees (and counts) the
# failed key exchange.
JOIN_CODE_LOOKUP_LENGTH = 4
JOIN_CODE_SECRET_DIGIT_COUNT = 6
JOIN_CODE_SEPARATOR = "-"
DECIMAL_DIGIT_BASE = 10


class SessionEntryLineMissing(RuntimeError):
    """dumpsys had no ``SESSION_ENTRY`` line (APK predates phase I1, or the service is not running)."""


@dataclass(frozen=True)
class SessionEntryStatus:
    transport: str | None
    state: str | None
    join_code: str | None
    join_code_expires_at_unix_ms: int | None
    member_count: int | None
    failed_attempts: int | None
    maximum_failed_attempts: int | None
    relay_connected: bool | None
    failure_reason: str | None
    raw: dict


def _optional_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return None if value is None else int(value)
    except (TypeError, ValueError):
        return None


def _optional_text(value) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _normalised_state(value) -> str | None:
    """``HostingCellular`` / ``hosting-cellular`` / ``HOSTING_CELLULAR`` → ``hosting_cellular``."""
    text = _optional_text(value)
    if text is None:
        return None
    is_camel_case = any(symbol.islower() for symbol in text) and any(symbol.isupper() for symbol in text)
    if is_camel_case:
        text = "".join(f"_{symbol}" if symbol.isupper() else symbol for symbol in text).lstrip("_")
    return text.replace("-", "_").lower()


def parse_session_entry(payload: dict) -> SessionEntryStatus:
    relay_connected = lookup(payload, "relay_connected")
    return SessionEntryStatus(
        transport=_optional_text(lookup(payload, "transport", "transport_kind")),
        state=_normalised_state(lookup(payload, "state", "entry_state")),
        join_code=_optional_text(lookup(payload, "join_code", "join_code_display_text")),
        join_code_expires_at_unix_ms=_optional_int(lookup(payload, "join_code_expires_at_unix_ms", "expires_at_unix_ms")),
        member_count=_optional_int(lookup(payload, "member_count")),
        failed_attempts=_optional_int(lookup(payload, "failed_attempts")),
        maximum_failed_attempts=_optional_int(lookup(payload, "maximum_failed_attempts")),
        relay_connected=relay_connected if isinstance(relay_connected, bool) else None,
        failure_reason=_optional_text(lookup(payload, "failure_reason", "reason")),
        raw=payload,
    )


def session_entry_from_dumpsys(dumpsys_output: str) -> SessionEntryStatus:
    """Raises SessionEntryLineMissing when the line is absent or not JSON."""
    payload = extract_status_lines(dumpsys_output).get(SESSION_ENTRY_PREFIX)
    if payload is None:
        has_service_line = "FIELD_SERVICE" in dumpsys_output
        hint = "service is running but prints no SESSION_ENTRY (APK built before phase I1?)" if has_service_line else "no FIELD_SERVICE line either (service not running?)"
        raise SessionEntryLineMissing(f"dumpsys has no SESSION_ENTRY line: {hint}")
    return parse_session_entry(payload)


def session_entry_from_pull_record(record: dict) -> SessionEntryStatus | None:
    payload = record.get("session_entry")
    return parse_session_entry(payload) if isinstance(payload, dict) else None


def split_join_code(join_code: str) -> tuple[str, str]:
    """(lookup, secret digits) of a display or typed code; spaces and the dash are ignored."""
    compact = "".join(symbol for symbol in join_code if not symbol.isspace() and symbol != JOIN_CODE_SEPARATOR)
    lookup_part, secret_part = compact[:JOIN_CODE_LOOKUP_LENGTH], compact[JOIN_CODE_LOOKUP_LENGTH:]
    if len(compact) != JOIN_CODE_LOOKUP_LENGTH + JOIN_CODE_SECRET_DIGIT_COUNT or not secret_part.isdigit():
        raise ValueError(f"join code {join_code!r} is not {JOIN_CODE_LOOKUP_LENGTH} symbols + {JOIN_CODE_SECRET_DIGIT_COUNT} digits")
    return lookup_part, secret_part


def wrong_join_code_with_same_lookup(join_code: str) -> str:
    """Same lookup half, every secret digit changed: resolves at the relay but
    fails the key exchange, so it must raise the host's failed-attempt count."""
    lookup_part, secret_part = split_join_code(join_code)
    wrong_secret = "".join(str((int(digit) + 1) % DECIMAL_DIGIT_BASE) for digit in secret_part)
    return f"{lookup_part}{JOIN_CODE_SEPARATOR}{wrong_secret}"
