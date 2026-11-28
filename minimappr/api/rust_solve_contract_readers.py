"""Strict scalar readers for the solve contract parse
(``rust_localization_solve_contract.py``): every malformed value raises
``SolveContractError`` with the field's path, never a silent default.
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any


class SolveContractError(ValueError):
    """A manifest's solve provenance or pair TDOAs break the wire contract."""


def _require_mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SolveContractError(f"{context} must be an object")
    return value


def _require_key(mapping: dict[str, Any], key: str, context: str = "solve_provenance") -> Any:
    if key not in mapping:
        raise SolveContractError(f"{context}.{key} is missing")
    return mapping[key]


def _require_list(mapping: dict[str, Any], key: str, context: str = "solve_provenance") -> list[Any]:
    value = _require_key(mapping, key, context)
    if not isinstance(value, list):
        raise SolveContractError(f"{context}.{key} must be a list")
    return value


def _is_json_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int(mapping: dict[str, Any], key: str, context: str = "solve_provenance") -> int:
    value = _require_key(mapping, key, context)
    if not _is_json_integer(value):
        raise SolveContractError(f"{context}.{key} must be an integer")
    return value


def _optional_int(
    mapping: dict[str, Any], key: str, context: str = "solve_provenance", *, require_key: bool = True
) -> int | None:
    value = _require_key(mapping, key, context) if require_key else mapping.get(key)
    if value is None:
        return None
    if not _is_json_integer(value):
        raise SolveContractError(f"{context}.{key} must be an integer or null")
    return value


def _require_sensor_index(value: Any, sensor_count: int, context: str) -> int:
    if not _is_json_integer(value) or not 0 <= value < sensor_count:
        raise SolveContractError(f"{context} = {value!r} does not index this solve's {sensor_count} sensors")
    return value


def _require_finite_float(mapping: dict[str, Any], key: str, context: str = "solve_provenance") -> float:
    value = _require_key(mapping, key, context)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SolveContractError(f"{context}.{key} must be a finite number")
    return float(value)


def _optional_finite_float(
    mapping: dict[str, Any], key: str, context: str, *, require_key: bool = False
) -> float | None:
    value = _require_key(mapping, key, context) if require_key else mapping.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SolveContractError(f"{context}.{key} must be a finite number or null")
    return float(value)


def _require_nonempty_string(mapping: dict[str, Any], key: str, context: str = "solve_provenance") -> str:
    value = _require_key(mapping, key, context)
    if not isinstance(value, str) or not value:
        raise SolveContractError(f"{context}.{key} must be a non-empty string")
    return value


def _optional_string(mapping: dict[str, Any], key: str, context: str = "solve_provenance") -> str | None:
    value = _require_key(mapping, key, context)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise SolveContractError(f"{context}.{key} must be a non-empty string or null")
    return value


def _require_enum(mapping: dict[str, Any], key: str, enum_type: type[StrEnum], context: str = "solve_provenance"):
    value = _require_key(mapping, key, context)
    try:
        return enum_type(value)
    except ValueError as exc:
        allowed = sorted(member.value for member in enum_type)
        raise SolveContractError(f"{context}.{key} = {value!r} is not one of {allowed}") from exc


def _require_vec3(mapping: dict[str, Any], key: str, context: str) -> tuple[float, float, float]:
    value = _require_key(mapping, key, context)
    if not isinstance(value, list) or len(value) != 3:
        raise SolveContractError(f"{context}.{key} must be [x, y, z]")
    components = []
    for component in value:
        if isinstance(component, bool) or not isinstance(component, (int, float)) or not math.isfinite(component):
            raise SolveContractError(f"{context}.{key} must hold finite numbers")
        components.append(float(component))
    return (components[0], components[1], components[2])
