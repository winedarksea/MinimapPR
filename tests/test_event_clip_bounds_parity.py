"""Event classifier clip bounds parity with the sidecar (plan 1E/1G).

Shared fixture: tests/fixtures/event_classifier_clip_bounds_cases.json, also read
by minimappr-ingest-sidecar `dsp_event_classifier_clip_bounds_parity_tests.rs`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from minimappr.core.detector_family_config import (
    DetectorFamily,
    DetectorFamilyPolicySet,
    builtin_detector_family_policy,
    default_detector_family_policy_set,
)
from minimappr.core.onset_cluster_classifier_clip import ClassifierClipKind, onset_cluster_classifier_clip_plan

pytestmark = pytest.mark.parity

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "event_classifier_clip_bounds_cases.json"
CASES = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["cases"]
# An event clip never runs into the survey cap: the span end is irrelevant to it.
ANALYSIS_SPAN_END_NS_UNUSED = 0


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_event_clip_bounds_match_shared_fixture(case) -> None:
    family = DetectorFamily(case["family"])
    policy = dataclasses.replace(
        builtin_detector_family_policy(family),
        classifier_clip_seconds=case["family_classifier_clip_seconds"],
        classifier_clip_pre_onset_seconds=case["family_classifier_clip_pre_onset_seconds"],
    )
    policies = dict(default_detector_family_policy_set().policies)
    policies[family] = policy
    plan = onset_cluster_classifier_clip_plan(
        event_clip_enabled=True,
        family_policy_set=DetectorFamilyPolicySet(policies),
        family=family,
        global_event_clip_seconds=case["global_clip_seconds"],
        global_event_clip_pre_onset_seconds=case["global_pre_onset_seconds"],
        survey_window_seconds=30.0,
        survey_pre_roll_seconds=0.0,
    )
    assert plan.kind is ClassifierClipKind.EVENT
    assert plan.clip_seconds == pytest.approx(case["expected_clip_seconds"])
    assert plan.window_bounds_ns(case["onset_ns"], ANALYSIS_SPAN_END_NS_UNUSED) == (
        case["expected_clip_start_ns"],
        case["expected_clip_end_ns"],
    )
