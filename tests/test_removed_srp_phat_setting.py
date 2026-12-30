"""A removed solver name stops startup, and the message says where the value may be saved."""

from __future__ import annotations

from pathlib import Path

import pytest

from minimappr.api.config_patch_field_rules import LOCALIZATION_ALGORITHMS
from minimappr.config import Settings
from minimappr.settings_store import save_overrides

SETTING = "localization_algorithm"
VARIABLE = "MINIMAPPR_LOCALIZATION_ALGORITHM"


@pytest.fixture
def overrides_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    path = tmp_path / "config.yml"
    monkeypatch.setenv("MINIMAPPR_CONFIG_PATH", str(path))
    monkeypatch.delenv(VARIABLE, raising=False)
    return path


def _startup_failure() -> str:
    with pytest.raises(ValueError) as failure:
        Settings.from_env()
    return str(failure.value)


@pytest.mark.parametrize("saved", ["srp_phat", " SRP_PHAT "])
def test_a_saved_srp_phat_stops_startup_although_the_variable_is_valid(
    monkeypatch: pytest.MonkeyPatch, overrides_path: Path, saved: str
) -> None:
    save_overrides(overrides_path, {SETTING: saved})
    monkeypatch.setenv(VARIABLE, "gcc_phat")

    message = _startup_failure()

    assert SETTING in message and "srp_phat" in message
    assert str(overrides_path) in message


def test_srp_phat_from_the_variable_alone_stops_startup(monkeypatch: pytest.MonkeyPatch, overrides_path: Path) -> None:
    monkeypatch.setenv(VARIABLE, "srp_phat")

    message = _startup_failure()

    assert VARIABLE in message and str(overrides_path) in message


@pytest.mark.parametrize("name", sorted(LOCALIZATION_ALGORITHMS))
def test_every_name_the_api_accepts_starts(overrides_path: Path, name: str) -> None:
    save_overrides(overrides_path, {SETTING: name})

    assert Settings.from_env().localization_algorithm == name


def test_the_api_no_longer_accepts_srp_phat() -> None:
    assert "srp_phat" not in LOCALIZATION_ALGORITHMS
