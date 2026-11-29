"""S3 capture policy: deny/allow zone lists, unzoned action, retention decision."""

from __future__ import annotations

import pytest

from minimappr.core.speech_capture_policy import ZoneListSpeechCapturePolicy, decide_speech_audio_retention
from minimappr.core.speech_config import SpeechCapturePolicyConfig
from minimappr.core.speech_contracts import CapturePolicyAction
from tests.speech_pipeline_test_helpers import make_node_only_attribution


def _policy(policy="deny_listed_zones", deny=(), allow=(), unzoned="capture") -> ZoneListSpeechCapturePolicy:
    return ZoneListSpeechCapturePolicy(
        SpeechCapturePolicyConfig(
            policy=policy, deny_zone_ids=frozenset(deny), allow_zone_ids=frozenset(allow), unzoned_action=unzoned
        )
    )


@pytest.mark.parametrize(
    ("policy_kwargs", "zone_ids", "expected_action"),
    [
        ({"deny": ("restroom",)}, ("restroom", "aisle-3"), CapturePolicyAction.SKIP_DENY_ZONE),
        ({"deny": ("restroom",)}, ("aisle-3",), CapturePolicyAction.CAPTURE),
        ({"deny": ("restroom",)}, (), CapturePolicyAction.CAPTURE),
        ({"deny": ("restroom",), "unzoned": "skip"}, (), CapturePolicyAction.SKIP_UNZONED),
        ({"policy": "allow_listed_zones_only", "allow": ("checkout",)}, ("checkout",), CapturePolicyAction.CAPTURE),
        (
            {"policy": "allow_listed_zones_only", "allow": ("checkout",)},
            ("aisle-3",),
            CapturePolicyAction.SKIP_NOT_IN_ALLOW_ZONE,
        ),
        # Deny wins even when the zone is also allow-listed under the allow policy.
        (
            {"policy": "allow_listed_zones_only", "allow": ("checkout",), "deny": ("checkout",)},
            ("checkout",),
            CapturePolicyAction.SKIP_DENY_ZONE,
        ),
        ({"policy": "allow_listed_zones_only", "allow": ("checkout",), "unzoned": "skip"}, (), CapturePolicyAction.SKIP_UNZONED),
    ],
)
def test_zone_policy_decisions(policy_kwargs, zone_ids, expected_action) -> None:
    decision = _policy(**policy_kwargs).decide(make_node_only_attribution(zone_ids))
    assert decision.action is expected_action
    assert decision.capture is (expected_action is CapturePolicyAction.CAPTURE)
    assert "node_only" in decision.reason


def test_deny_decision_names_matched_zones() -> None:
    decision = _policy(deny=("restroom", "office")).decide(make_node_only_attribution(("aisle", "office")))
    assert decision.matched_zone_ids == ("office",)


def test_zone_ids_are_case_sensitive() -> None:
    assert _policy(deny=("Office",)).decide(make_node_only_attribution(("office",))).capture


def test_unknown_policy_vocabulary_raises() -> None:
    with pytest.raises(ValueError):
        _policy(policy="everything")
    with pytest.raises(ValueError):
        _policy(unzoned="maybe")


def test_audio_retention_decision() -> None:
    assert decide_speech_audio_retention(audio_retention_enabled=True).keep_audio is True
    assert decide_speech_audio_retention(audio_retention_enabled=False).keep_audio is False
