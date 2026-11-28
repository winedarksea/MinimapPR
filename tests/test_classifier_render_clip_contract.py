"""``classifier_render.{clip_kind, detector_family, clip_start_ns}`` parse."""

from __future__ import annotations

import pytest

from minimappr.api.classifier_render_clip_contract import (
    ClassifierClipKind,
    parse_classifier_render_clip_fields,
)
from minimappr.core.detector_family_config import DetectorFamily


def test_a_render_without_clip_fields_is_a_broadband_survey_render() -> None:
    fields = parse_classifier_render_clip_fields({"render_kind": "birdnet_band_split", "render_start_ns": 5})
    assert fields.clip_kind is ClassifierClipKind.SURVEY
    assert fields.detector_family is DetectorFamily.BROADBAND
    assert fields.clip_start_ns is None


def test_event_clip_fields_parse() -> None:
    fields = parse_classifier_render_clip_fields(
        {"clip_kind": "event", "detector_family": "impulse", "clip_start_ns": 1764000000412000000}
    )
    assert fields.clip_kind is ClassifierClipKind.EVENT
    assert fields.detector_family is DetectorFamily.IMPULSE
    assert fields.clip_start_ns == 1764000000412000000


@pytest.mark.parametrize(
    "payload",
    [{"clip_kind": "teaser"}, {"detector_family": "gunshot"}, {"clip_start_ns": 1.5e18}, {"clip_start_ns": True}],
)
def test_unknown_clip_values_are_rejected(payload: dict) -> None:
    with pytest.raises(ValueError):
        parse_classifier_render_clip_fields(payload)
