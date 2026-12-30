"""Detector family policy resolution: Python vs the shared fixture and the
live Rust implementation (``detector-family-oracle``)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from minimappr.classifiers.score_pooling_mode import ClassifierScorePooling
from minimappr.core.detector_family_config import (
    DetectorFamily,
    DetectorFamilyEnables,
    DetectorFamilyPolicyError,
    default_detector_family_policy_set,
    resolve_detector_family_policies,
)
from tests.rust_sidecar_binary import build_rust_sidecar_binary, cargo_is_available

pytestmark = pytest.mark.parity

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "detector_family_policy_cases.json"
POLICY_CASES = json.loads(FIXTURE_PATH.read_text())["cases"]


def _resolve_case(case: dict) -> dict:
    return resolve_detector_family_policies(case["policies"], DetectorFamilyEnables(**case["family_enables"])).to_wire()


def _assert_case_outcome(case: dict, resolved: dict | None, error: str | None) -> None:
    if "expect_error_contains" in case:
        assert error is not None and case["expect_error_contains"] in error, (case["name"], error)
        return
    assert error is None, (case["name"], error)
    if "expect_policies" in case:
        assert resolved == case["expect_policies"], case["name"]
    for family, fields in case.get("expect_fields", {}).items():
        for field_name, value in fields.items():
            assert resolved[family][field_name] == value, (case["name"], family, field_name)


@pytest.mark.parametrize("case", POLICY_CASES, ids=[case["name"] for case in POLICY_CASES])
def test_python_resolution_matches_the_shared_fixture(case: dict) -> None:
    try:
        resolved, error = _resolve_case(case), None
    except DetectorFamilyPolicyError as exc:
        resolved, error = None, str(exc)
    _assert_case_outcome(case, resolved, error)


def test_default_set_is_todays_behaviour() -> None:
    defaults = default_detector_family_policy_set()
    broadband = defaults.policy(DetectorFamily.BROADBAND)
    assert broadband.enabled
    assert broadband.effective_solve_window_seconds(0.08) == 0.08
    assert broadband.effective_cooldown_seconds(0.8) == 0.8
    assert broadband.effective_classifier_score_pooling(ClassifierScorePooling.MEAN) is ClassifierScorePooling.MEAN
    assert not any(
        defaults.is_enabled(family) for family in DetectorFamily if family is not DetectorFamily.BROADBAND
    )


@pytest.mark.skipif(not cargo_is_available(), reason="cargo is required to build the Rust sidecar oracle")
def test_rust_oracle_resolves_every_fixture_case_like_python() -> None:
    oracle_cases = [
        {"kind": "resolve_policies", "policies": case["policies"], "family_enables": case["family_enables"]}
        for case in POLICY_CASES
    ]
    completed = subprocess.run(
        [str(build_rust_sidecar_binary()), "detector-family-oracle"],
        input=json.dumps({"cases": oracle_cases}),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    results = json.loads(completed.stdout)["results"]
    assert len(results) == len(POLICY_CASES)
    for case, result in zip(POLICY_CASES, results):
        _assert_case_outcome(case, result.get("policies"), result.get("error"))
        if "error" not in result:
            assert result["policies"] == _resolve_case(case), case["name"]
