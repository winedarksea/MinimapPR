"""Settings defaults must not drift between the three places that state them.

``Settings()`` (dataclass defaults, used by tests and partial constructions),
``Settings.from_env()`` (the shipped defaults) and the sidecar's clap
``default_value_t`` literals (a standalone sidecar run) once disagreed on
``trigger_rms`` (0.015 vs 0.001) and ``localization_strategy``; tests built on
``Settings()`` then exercised a configuration nobody deployed.
"""

from __future__ import annotations

import dataclasses
import os
import re
from pathlib import Path

import pytest

from minimappr.config import Settings

pytestmark = pytest.mark.parity

SIDECAR_SOURCE_DIRECTORY = Path(__file__).resolve().parents[1] / "minimappr-ingest-sidecar" / "src"

# Sidecar env vars whose name is not ``MINIMAPPR_<SETTINGS_KEY_UPPER>``.
SIDECAR_ENV_VAR_TO_SETTINGS_KEY = {
    "MINIMAPPR_DSP_LOCALIZATION_RMS_GATE": "trigger_rms",
}

_CLAP_SCALAR_DEFAULT_PATTERN = re.compile(
    r'env\s*=\s*"(MINIMAPPR_[A-Z0-9_]+)"\s*,\s*default_value(?:_t)?\s*=\s*("[^"]*"|[A-Za-z0-9_.+-]+)\s*[,)\n]'
)


def test_dataclass_defaults_equal_from_env_defaults(monkeypatch, tmp_path) -> None:
    for environment_variable in list(os.environ):
        if environment_variable.startswith("MINIMAPPR_"):
            monkeypatch.delenv(environment_variable)
    # from_env reads repo-relative files (e.g. data/federation_peers.json).
    monkeypatch.chdir(tmp_path)
    dataclass_settings = Settings()
    shipped_settings = Settings.from_env()
    drifted = {
        field.name: (getattr(dataclass_settings, field.name), getattr(shipped_settings, field.name))
        for field in dataclasses.fields(Settings)
        if getattr(dataclass_settings, field.name) != getattr(shipped_settings, field.name)
    }
    assert drifted == {}, f"Settings() vs from_env() default drift (dataclass, from_env): {drifted}"


def _clap_scalar_defaults() -> list[tuple[str, str, str]]:
    found = []
    for source_path in sorted(SIDECAR_SOURCE_DIRECTORY.rglob("*.rs")):
        for match in _CLAP_SCALAR_DEFAULT_PATTERN.finditer(source_path.read_text()):
            found.append((source_path.name, match.group(1), match.group(2)))
    return found


def _settings_key_for(environment_variable: str) -> str:
    return SIDECAR_ENV_VAR_TO_SETTINGS_KEY.get(
        environment_variable, environment_variable.removeprefix("MINIMAPPR_").lower()
    )


def test_sidecar_clap_scalar_defaults_equal_python_defaults() -> None:
    settings_field_names = {field.name for field in dataclasses.fields(Settings)}
    defaults = Settings()
    checked = 0
    mismatches = []
    for source_name, environment_variable, rust_literal in _clap_scalar_defaults():
        settings_key = _settings_key_for(environment_variable)
        if settings_key not in settings_field_names:
            continue  # sidecar-only knob (journal budgets, DSP queue sizes, ...)
        python_default = getattr(defaults, settings_key)
        literal = rust_literal.strip('"')
        if isinstance(python_default, bool):
            equal = literal == str(python_default).lower()
        elif isinstance(python_default, (int, float)):
            try:
                equal = float(literal.replace("_", "")) == pytest.approx(float(python_default))
            except ValueError:
                continue  # a named Rust constant; covered by the key's own parity test
        elif isinstance(python_default, str):
            equal = literal == python_default
        else:
            continue  # JSON-valued keys have dedicated round-trip tests
        checked += 1
        if not equal:
            mismatches.append((source_name, environment_variable, rust_literal, python_default))
    assert mismatches == [], f"sidecar clap default != Python Settings default: {mismatches}"
    # Guard the regex: dozens of forwarded keys exist; a silent zero means it broke.
    assert checked >= 50, checked
