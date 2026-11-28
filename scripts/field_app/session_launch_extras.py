"""Launch-intent extras for ``mode session`` runs (mirror of FieldLaunchExtras
in field-app/androidApp/.../FieldLaunchRequest.kt).

The existing keys keep their meaning. The plan-appendix additions are
additive and only sent when set, so an older APK ignores them and a run that
does not ask for the relay sends exactly the historic extras:

- ``transport``  ``lan`` | ``relay`` (absent = lan)
- ``relay_url``  e.g. ``http://192.168.1.20:8787`` (run_local_relay.sh prints it)
- ``join_code``  the host's code, typed by a relay joiner
- ``models``     comma-separated classifier chain member ids to enable
"""

from __future__ import annotations

from dataclasses import dataclass

from session_device_roles import ROLE_HOST
from session_entry_status import SESSION_ENTRY_TRANSPORTS, TRANSPORT_LAN, TRANSPORT_RELAY

EXTRA_MODE = "mode"
EXTRA_SESSION_ROLE = "session_role"
EXTRA_HOST_ADDRESS = "host_address"
EXTRA_RUN_ID = "run_id"
EXTRA_TEMPERATURE_C = "temperature_c"
EXTRA_PERIODIC_MS = "periodic_ms"
EXTRA_LEAD_MS = "lead_ms"
EXTRA_SHADOW_WAV = "shadow_wav"
EXTRA_TRANSPORT = "transport"
EXTRA_RELAY_URL = "relay_url"
EXTRA_JOIN_CODE = "join_code"
EXTRA_MODELS = "models"
MODE_SESSION = "session"
# SessionLaunchRole wire names: every joiner role (join, join2, ...) launches as "join".
LAUNCH_ROLE_HOST = "host"
LAUNCH_ROLE_JOIN = "join"


@dataclass(frozen=True)
class SessionEntryOptions:
    """How a phone enters the session; ``transport=None`` sends no transport extra (LAN, historic)."""

    transport: str | None = None
    relay_url: str | None = None
    models: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.transport is not None and self.transport not in SESSION_ENTRY_TRANSPORTS:
            raise ValueError(f"transport must be one of {SESSION_ENTRY_TRANSPORTS}, got {self.transport!r}")
        if self.transport == TRANSPORT_RELAY and not self.relay_url:
            raise ValueError("the relay transport needs relay_url (see run_local_relay.sh)")


def session_launch_extras(
    common_extras: dict[str, object],
    role: str,
    entry: SessionEntryOptions = SessionEntryOptions(),
    host_address: str | None = None,
    join_code: str | None = None,
) -> dict[str, object]:
    """Extras for one phone. ``role`` is a session_device_roles name (host,
    join, join2, ...). None values are dropped by start_activity."""
    is_host = role == ROLE_HOST
    if is_host and (host_address or join_code):
        raise ValueError("the host takes neither host_address nor join_code")
    if entry.transport == TRANSPORT_RELAY and not is_host and not join_code:
        raise ValueError(f"relay joiner {role} needs the host's join code")
    extras: dict[str, object] = {
        **common_extras,
        EXTRA_MODE: MODE_SESSION,
        EXTRA_SESSION_ROLE: LAUNCH_ROLE_HOST if is_host else LAUNCH_ROLE_JOIN,
        EXTRA_HOST_ADDRESS: None if is_host else host_address,
    }
    if entry.transport is not None:
        extras[EXTRA_TRANSPORT] = entry.transport
    if entry.transport == TRANSPORT_RELAY:
        extras[EXTRA_RELAY_URL] = entry.relay_url
    if join_code:
        extras[EXTRA_JOIN_CODE] = join_code
    if entry.models:
        extras[EXTRA_MODELS] = ",".join(entry.models)
    return extras


def parse_models_argument(text: str | None) -> tuple[str, ...]:
    if not text:
        return ()
    return tuple(member.strip() for member in text.split(",") if member.strip())


__all__ = ["SessionEntryOptions", "session_launch_extras", "parse_models_argument", "TRANSPORT_LAN", "TRANSPORT_RELAY"]
