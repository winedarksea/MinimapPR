"""Onset clustering Settings -> sidecar forwarding (use-case plan 1C).

``tests/fixtures/onset_clustering_forwarding_cases.json`` holds the exact dict
Python forwards for the defaults and for a Settings object with every forwarded
field changed. The sidecar's ``onset_clustering_launch_config_tests.rs`` parses
the same dicts and checks every value lands unchanged in
``OnsetClusteringLaunchConfig``; both sides replay the invalid / boundary cases
through their validators.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from pathlib import Path

import pytest

from minimappr.config import Settings
from minimappr.core.onset_clustering_sidecar_config_validation import (
    ONSET_CLUSTERING_FORWARDED_FIELD_RULES,
    onset_clustering_forwarded_config_errors,
    validate_onset_clustering_forwarded_config,
)
from minimappr.core.onset_clustering_sidecar_forwarding import (
    ONSET_CLUSTERING_CONFIG_ENVIRONMENT_VARIABLE,
    onset_clustering_sidecar_config,
    onset_clustering_sidecar_environment,
)

pytestmark = pytest.mark.parity

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "onset_clustering_forwarding_cases.json").read_text())
CASES = FIXTURE["cases"]


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_forwarded_dict_matches_fixture(case: dict) -> None:
    assert onset_clustering_sidecar_config(Settings(**case["settings_overrides"])) == case["forwarded"]


def test_perturbed_case_changes_every_forwarded_field() -> None:
    defaults, perturbed = (case["forwarded"] for case in CASES)
    assert set(defaults) == set(perturbed)
    assert [key for key in defaults if defaults[key] == perturbed[key]] == []


def test_every_forwarded_field_has_exactly_one_rule() -> None:
    forwarded_keys = {field.name for field in dataclasses.fields(Settings().onset_srp_clustering_config())}
    forwarded_keys.add("buffer_wait_total_cap_seconds")
    forwarded_keys.add("promote_band_distinct_tentative")
    assert set(ONSET_CLUSTERING_FORWARDED_FIELD_RULES) == forwarded_keys


def test_environment_round_trips_through_json() -> None:
    settings = Settings(**CASES[1]["settings_overrides"])
    environment = onset_clustering_sidecar_environment(settings)
    assert json.loads(environment[ONSET_CLUSTERING_CONFIG_ENVIRONMENT_VARIABLE]) == CASES[1]["forwarded"]


def test_settings_double_without_onset_config_forwards_nothing() -> None:
    assert onset_clustering_sidecar_environment(object()) == {}


def _with_field(field: str, value: object, *, enabled: bool = True) -> dict:
    """The default forwarded dict with one field replaced. Values are only
    validated while clustering is enabled, so the invalid / boundary cases
    run with it on."""
    config = copy.deepcopy(CASES[0]["forwarded"])
    config["enabled"] = enabled
    config[field] = value
    return config


@pytest.mark.parametrize(
    "case", FIXTURE["invalid_cases"], ids=[f"{c['field']}={c['value']!r}" for c in FIXTURE["invalid_cases"]]
)
def test_invalid_values_are_rejected(case: dict) -> None:
    with pytest.raises(ValueError):
        validate_onset_clustering_forwarded_config(_with_field(case["field"], case["value"]))


@pytest.mark.parametrize(
    "case",
    FIXTURE["valid_boundary_cases"],
    ids=[f"{c['field']}={c['value']!r}" for c in FIXTURE["valid_boundary_cases"]],
)
def test_boundary_values_are_accepted(case: dict) -> None:
    assert onset_clustering_forwarded_config_errors(_with_field(case["field"], case["value"])) == []


@pytest.mark.parametrize(
    "case",
    FIXTURE["disabled_accepted_cases"],
    ids=[f"{c['field']}={c['value']!r}" for c in FIXTURE["disabled_accepted_cases"]],
)
def test_values_are_not_checked_while_clustering_is_off(case: dict) -> None:
    disabled = _with_field(case["field"], case["value"], enabled=False)
    assert onset_clustering_forwarded_config_errors(disabled) == []
    assert onset_clustering_forwarded_config_errors(_with_field(case["field"], case["value"])) != []


def test_settings_accepted_value_fails_launch_only_with_clustering_on() -> None:
    # Settings leaves the margin unchecked; the forwarding table needs >= 0.
    disabled = Settings(onset_level_consistency_margin_db=-1.0, localization_onset_clustering_enabled=False)
    assert onset_clustering_sidecar_config(disabled)["level_consistency_margin_db"] == -1.0
    enabled = Settings(onset_level_consistency_margin_db=-1.0, localization_onset_clustering_enabled=True)
    with pytest.raises(ValueError, match="level_consistency_margin_db"):
        onset_clustering_sidecar_config(enabled)


def test_key_drift_and_enabled_type_are_checked_while_clustering_is_off() -> None:
    config = copy.deepcopy(CASES[0]["forwarded"])
    del config["frame_seconds"]
    config["unknown_key"] = 1.0
    errors = onset_clustering_forwarded_config_errors(config)
    assert any("missing" in error for error in errors) and any("unknown" in error for error in errors)
    assert onset_clustering_forwarded_config_errors(_with_field("enabled", 1, enabled=False)) != []


def test_invalid_cases_cover_every_field() -> None:
    covered = {case["field"] for case in FIXTURE["invalid_cases"]}
    assert set(ONSET_CLUSTERING_FORWARDED_FIELD_RULES) <= covered


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_numbers_are_rejected(value: float) -> None:
    # Strict JSON cannot carry these, so they are not in the shared fixture.
    with pytest.raises(ValueError, match="finite"):
        validate_onset_clustering_forwarded_config(_with_field("active_band_snr_db", value))


def test_missing_key_is_rejected() -> None:
    config = _with_field("enabled", True)
    del config["frame_seconds"]
    with pytest.raises(ValueError, match="missing"):
        validate_onset_clustering_forwarded_config(config)


def test_total_cap_mirrors_the_python_stage_cap() -> None:
    settings = Settings(onset_buffer_wait_max_seconds=20.0, classifier_stage_timeout_seconds=30.0)
    assert onset_clustering_sidecar_config(settings)["buffer_wait_total_cap_seconds"] == 20.0
    settings = Settings(onset_buffer_wait_max_seconds=1.0, classifier_stage_timeout_seconds=30.0)
    assert onset_clustering_sidecar_config(settings)["buffer_wait_total_cap_seconds"] == 15.0


def test_band_distinct_promotion_follows_both_attribution_flags() -> None:
    assert onset_clustering_sidecar_config(Settings())["promote_band_distinct_tentative"] is False
    attribution_on = Settings(onset_attribution_enabled=True)
    assert onset_clustering_sidecar_config(attribution_on)["promote_band_distinct_tentative"] is True
    promotion_off = Settings(onset_attribution_enabled=True, onset_attribution_promote_band_distinct_tentative=False)
    assert onset_clustering_sidecar_config(promotion_off)["promote_band_distinct_tentative"] is False
