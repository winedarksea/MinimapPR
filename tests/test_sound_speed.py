"""Shared sound-speed model: Python half of the tests/fixtures/sound_speed_cases.json parity pair."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.core.environment import LiveEnvironmentProvider, StaticEnvironmentProvider
from minimappr.core.sound_speed import (
    DEFAULT_AIR_TEMPERATURE_C,
    DEFAULT_HUMIDITY_FRACTION,
    LEGACY_FIXED_SOUND_SPEED_MPS,
    default_environment_sound_speed_mps,
    no_environment_sound_speed_mps,
    speed_of_sound_mps,
)

pytestmark = pytest.mark.parity

_FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "sound_speed_cases.json").read_text())
_TOLERANCE_MPS = float(_FIXTURE["tolerance_mps"])


@pytest.mark.parametrize("case", _FIXTURE["model_cases"], ids=lambda case: case["name"])
def test_model_matches_shared_fixture(case: dict) -> None:
    actual = speed_of_sound_mps(case["temperature_c"], case["humidity_fraction"])
    assert actual == pytest.approx(case["expected_sound_speed_mps"], abs=_TOLERANCE_MPS)


@pytest.mark.parametrize("case", _FIXTURE["no_environment_cases"], ids=lambda case: case["name"])
def test_no_environment_resolution_matches_shared_fixture(case: dict) -> None:
    actual = no_environment_sound_speed_mps(
        shared_sound_speed_enabled=case["shared_sound_speed_enabled"],
        default_temperature_c=case["default_temperature_c"],
        default_humidity_fraction=case["default_humidity_fraction"],
    )
    assert actual == pytest.approx(case["expected_sound_speed_mps"], abs=_TOLERANCE_MPS)


def test_constants_match_fixture_and_settings_defaults() -> None:
    defaults = _FIXTURE["default_environment"]
    assert defaults["temperature_c"] == DEFAULT_AIR_TEMPERATURE_C
    assert defaults["humidity_fraction"] == DEFAULT_HUMIDITY_FRACTION
    assert defaults["legacy_fixed_sound_speed_mps"] == LEGACY_FIXED_SOUND_SPEED_MPS
    assert default_environment_sound_speed_mps() == pytest.approx(defaults["expected_sound_speed_mps"])
    # The sidecar receives these Settings as its no-environment defaults; they must
    # agree with the model constants or the two ingest paths diverge again.
    settings_field_defaults = Settings.__dataclass_fields__
    assert settings_field_defaults["default_temperature_c"].default == DEFAULT_AIR_TEMPERATURE_C
    assert settings_field_defaults["default_humidity"].default == DEFAULT_HUMIDITY_FRACTION


def test_shipped_shared_flag_default_matches_fixture() -> None:
    # Rust sound_speed_tests.rs asserts the same keys against its constant.
    assert Settings.__dataclass_fields__["shared_sound_speed_enabled"].default is _FIXTURE[
        "default_shared_sound_speed_enabled"
    ]
    shipped = no_environment_sound_speed_mps(
        shared_sound_speed_enabled=_FIXTURE["default_shared_sound_speed_enabled"],
        default_temperature_c=DEFAULT_AIR_TEMPERATURE_C,
        default_humidity_fraction=DEFAULT_HUMIDITY_FRACTION,
    )
    assert shipped == pytest.approx(_FIXTURE["shipped_no_environment_sound_speed_mps"], abs=_TOLERANCE_MPS)


def test_environment_providers_use_the_shared_model() -> None:
    static = StaticEnvironmentProvider(temperature_c=35.0, humidity_fraction=0.9)
    assert static.get_speed_of_sound() == speed_of_sound_mps(35.0, 0.9)
    live = LiveEnvironmentProvider(
        fallback_temperature_c=DEFAULT_AIR_TEMPERATURE_C,
        fallback_humidity_fraction=DEFAULT_HUMIDITY_FRACTION,
    )
    # Python direct ingest with no readings already lands on the shared default,
    # which is what the sidecar matches once shared_sound_speed_enabled is on.
    assert live.get_speed_of_sound() == pytest.approx(
        no_environment_sound_speed_mps(
            shared_sound_speed_enabled=True,
            default_temperature_c=DEFAULT_AIR_TEMPERATURE_C,
            default_humidity_fraction=DEFAULT_HUMIDITY_FRACTION,
        )
    )
