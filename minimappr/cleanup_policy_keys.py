"""The keys of the retention policy file: known ones, remarks, and ones that are ignored but named."""

from __future__ import annotations

from typing import Any


class CleanupPolicyError(ValueError):
    """What the policy file protects is unknown: it cannot be read, is invalid, or has unknown keys."""


# For remarks, as JSON has no comments of its own.
_REMARK_KEYS = frozenset({"comment", "description", "note"})


def ignored_policy_keys(payload: dict[str, Any], *, known_keys: frozenset[str], where: str) -> tuple[str, ...]:
    """Each unknown key with its place. A known key without a value is an error: its rule would silently say nothing."""
    ignored: list[str] = []
    for key, value in payload.items():
        if key in _REMARK_KEYS or key.startswith("_"):
            continue
        if key not in known_keys:
            ignored.append(f"{key!r} in {where}")
        elif value is None:
            raise ValueError(f"{key!r} in {where} has no value")
    return tuple(ignored)


def object_without_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    decoded: dict[str, Any] = {}
    for key, value in pairs:
        if key in decoded:
            raise ValueError(f"key {key!r} is there twice")
        decoded[key] = value
    return decoded
