"""Declarative description of one flat Settings key owned by a sub-config module.

Recording / trajectory / speech contracts declare their keys as ``SettingSpec``
tuples so env loading (``MINIMAPPR_<KEY>``), the flat ``GET /api/v1/config``
projection and the PATCH allowlist are generated from one place instead of
being hand-copied into ``config.py`` / ``main.py`` / ``settings_store.py``.
The ``Settings`` dataclass still declares each field (it is ``slots=True``);
``tests/test_recording_objects_contracts.py`` pins the field default to the spec
default so the two cannot drift.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SETTING_ENVIRONMENT_VARIABLE_PREFIX = "MINIMAPPR_"
_TRUE_ENVIRONMENT_STRINGS = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True, slots=True)
class SettingSpec:
    key: str
    # bool | int | float | str | Path. Path values project to str in the flat config.
    value_type: type
    default: Any
    # True: PATCH /api/v1/config may change it (and it persists to config.yml).
    patchable: bool
    description: str

    @property
    def environment_variable_name(self) -> str:
        return f"{SETTING_ENVIRONMENT_VARIABLE_PREFIX}{self.key.upper()}"

    @property
    def patch_coercion_type(self) -> type:
        """``patch_config`` coerces to bool/int/float/str; paths travel as str."""
        return str if self.value_type is Path else self.value_type


def parse_setting_environment_value(spec: SettingSpec, raw: str) -> Any:
    if spec.value_type is bool:
        return raw.strip().lower() in _TRUE_ENVIRONMENT_STRINGS
    if spec.value_type is int:
        return int(raw)
    if spec.value_type is float:
        return float(raw)
    if spec.value_type is Path:
        return Path(raw)
    return raw


def settings_values_from_environment(specs: tuple[SettingSpec, ...]) -> dict[str, Any]:
    """Every spec's value: the env var when set, else the spec default."""
    values: dict[str, Any] = {}
    for spec in specs:
        raw = os.getenv(spec.environment_variable_name)
        values[spec.key] = spec.default if raw is None else parse_setting_environment_value(spec, raw)
    return values


def flat_config_value(value: Any) -> Any:
    return str(value) if isinstance(value, Path) else value


def parse_comma_separated_names(raw: object, *, lowercase: bool = True) -> tuple[str, ...]:
    """``"a, b,,c"`` -> ``("a", "b", "c")`` (order kept, duplicates dropped).

    Vocabulary keys (formats, engines) are lower-cased; identifiers such as zone
    ids pass ``lowercase=False`` because they are case-sensitive.
    """
    names: list[str] = []
    for part in str(raw or "").split(","):
        name = part.strip().lower() if lowercase else part.strip()
        if name and name not in names:
            names.append(name)
    return tuple(names)


__all__ = [
    "SETTING_ENVIRONMENT_VARIABLE_PREFIX",
    "SettingSpec",
    "flat_config_value",
    "parse_comma_separated_names",
    "parse_setting_environment_value",
    "settings_values_from_environment",
]
