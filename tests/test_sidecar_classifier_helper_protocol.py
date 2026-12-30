"""Classifier helper protocol v1/v2 against the shared fixture
(Rust twin: ``classifier_helper_protocol_tests.rs``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from minimappr.sidecar_classifier_helper_protocol import (
    ClassifierHelperProtocolError,
    ClassifierSegmentRow,
    classifier_helper_response,
    negotiate_classifier_helper_response,
    parse_classifier_helper_request,
)

pytestmark = pytest.mark.parity

FIXTURE = json.loads(
    (Path(__file__).resolve().parent / "fixtures" / "classifier_helper_protocol_cases.json").read_text()
)
BASE_REQUEST = FIXTURE["base_request"]


def _parsed_fields(request) -> dict:
    return {
        "protocol_version": request.protocol_version,
        "score_pooling": request.score_pooling.value,
        "include_segment_rows": request.include_segment_rows,
        "clip_kind": None if request.clip_kind is None else request.clip_kind.value,
        "detector_family": None if request.detector_family is None else request.detector_family.value,
        "clip_start_ns": request.clip_start_ns,
    }


@pytest.mark.parametrize("case", FIXTURE["request_cases"], ids=lambda case: case["name"])
def test_helper_parses_every_sidecar_request_shape(case: dict) -> None:
    request_payload = {**BASE_REQUEST, **(case["expect_options_json"] or {})}
    request = parse_classifier_helper_request(request_payload)
    assert _parsed_fields(request) == case["expect_parsed"]
    assert request.pcm16le_b64 == BASE_REQUEST["pcm16le_b64"]


@pytest.mark.parametrize("case", FIXTURE["helper_only_request_cases"], ids=lambda case: case["name"])
def test_helper_request_edge_cases(case: dict) -> None:
    payload = {**BASE_REQUEST, **case["request_extra"]}
    if "expect_error_contains" in case:
        with pytest.raises(ClassifierHelperProtocolError, match=case["expect_error_contains"]):
            parse_classifier_helper_request(payload)
        return
    assert _parsed_fields(parse_classifier_helper_request(payload)) == case["expect_parsed"]


@pytest.mark.parametrize("case", FIXTURE["response_cases"], ids=lambda case: case["name"])
def test_response_negotiation_matches_the_fixture(case: dict) -> None:
    if "expect_error_contains" in case:
        with pytest.raises(ClassifierHelperProtocolError, match=case["expect_error_contains"].replace("[", r"\[")):
            negotiate_classifier_helper_response(case["requested_protocol_version"], case["response"])
        return
    output = negotiate_classifier_helper_response(case["requested_protocol_version"], case["response"])
    expected = case["expect"]
    assert output.protocol_version == expected["protocol_version"]
    assert output.score_pooling_applied.value == expected["score_pooling_applied"]
    assert [row.to_wire() for row in output.segment_rows] == expected["segment_rows"]


@pytest.mark.parametrize("case", FIXTURE["helper_build_cases"], ids=lambda case: case["name"])
def test_helper_builds_the_pinned_response(case: dict) -> None:
    request = parse_classifier_helper_request({**BASE_REQUEST, **case["request_extra"]})
    classification = case["classification"]
    response = classifier_helper_response(
        request,
        label=classification["label"],
        confidence=classification["confidence"],
        scores=classification["scores"],
        features=classification["features"],
        score_pooling_applied=classification["score_pooling_applied"],
        segment_rows=tuple(ClassifierSegmentRow(**row) for row in classification["segment_rows"]),
    )
    assert response == case["expect_response"]
    negotiate_classifier_helper_response(request.protocol_version, response)
