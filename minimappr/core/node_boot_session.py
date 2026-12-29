"""The server's name for one run of a node's firmware between reboots."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

_BOOT_COUNT_PREFIX = "boot-"


def boot_session_from_node_metadata(metadata: Mapping[str, Any]) -> str:
    """``boot-<count>`` for a counted boot, a node's own label as sent, ``""`` when it reports none."""
    boot_count = metadata.get("boot_count")
    if isinstance(boot_count, bool):
        return ""
    if isinstance(boot_count, int):
        return f"{_BOOT_COUNT_PREFIX}{boot_count}"
    if isinstance(boot_count, str) and boot_count.strip():
        return boot_count.strip()
    return ""


def boot_count_from_boot_session(boot_session: str | None) -> int | None:
    """The firmware counter behind a boot session (a replayed binary upload needs it); None for a label."""
    if boot_session is None or not boot_session.startswith(_BOOT_COUNT_PREFIX):
        return None
    count = boot_session.removeprefix(_BOOT_COUNT_PREFIX)
    return int(count) if count.isdecimal() else None
