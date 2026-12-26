"""EffectorRuleActionHandler: what it queues, what it refuses, and which rules can be saved."""

from __future__ import annotations

import pytest

from minimappr.core.effector_rules import EffectorRuleActionHandler, effector_action_errors
from minimappr.core.effectors.automatic_aim import AutomaticAimConfig, CameraRequest, CameraRequestKind
from minimappr.core.rules import RuleDef, default_rules
from minimappr.interfaces import ActionDescriptor
from tests.effector_test_helpers import heard_detection, heard_track


class _QueueOnlyManager:
    """Has no way to move a camera, so a handler that tried would fail."""

    automatic_aim_config = AutomaticAimConfig()

    def __init__(self, refusal: str | None = None) -> None:
        self.requests: list[CameraRequest] = []
        self._refusal = refusal

    def camera_position_m(self, node_id: str):
        return (0.0, 0.0, 2.0)

    async def queue_request(self, request: CameraRequest) -> str | None:
        self.requests.append(request)
        return self._refusal


async def _handle(manager: _QueueOnlyManager, action_type: str, *, payload: dict | None = None, **event) -> dict:
    async def _node_position(node_id: str):
        return None

    handler = EffectorRuleActionHandler(manager, node_position=_node_position)  # type: ignore[arg-type]
    payload = {"node_id": "cam-1"} if payload is None else payload
    descriptor = ActionDescriptor(action_type=action_type, destination="effector", payload=payload)
    return await handler.handle(descriptor, alert_id="alr-1", rule_id="look", **event)


@pytest.mark.asyncio
@pytest.mark.parametrize("action_type", ["cue", "cue_and_capture"])
@pytest.mark.parametrize("payload", [{"node_id": "cam-1"}, {"effector_id": "cam-1"}])
async def test_aiming_actions_are_queued_with_target_and_links(action_type: str, payload: dict) -> None:
    manager, detection = _QueueOnlyManager(), heard_detection()

    result = await _handle(manager, action_type, payload=payload, detection=detection, track=heard_track())

    # Neither "status" nor "delivered": the worker writes those, perhaps before this is stored.
    assert result == {"handler": "effector", "queued": True}
    assert manager.requests == [
        CameraRequest(
            node_id="cam-1",
            kind=CameraRequestKind(action_type),
            alert_id="alr-1",
            detection_id="det-1",
            track_id="trk-1",
            target_position_m=(3.0, 4.0, 0.0),
            heard_ns=detection.timestamp_ns,
        )
    ]


@pytest.mark.asyncio
async def test_a_still_needs_no_position() -> None:
    manager = _QueueOnlyManager()
    assert (await _handle(manager, "capture"))["queued"] is True
    await _handle(manager, "capture", detection=heard_detection(reporting_modality="omni"))
    assert [request.aims for request in manager.requests] == [False, False]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action_type", "payload", "event", "reason"),
    [
        ("cue", {}, {"detection": heard_detection()}, "missing_node_id"),
        ("cue", None, {}, "no_target_position"),
        ("cue_and_capture", None, {"detection": heard_detection(reporting_modality="omni")}, "placed_at_node"),
        ("alert", None, {"detection": heard_detection()}, "unknown_action_type"),
    ],
)
async def test_what_cannot_be_aimed_at_is_never_queued(action_type, payload, event, reason) -> None:
    manager = _QueueOnlyManager()
    result = await _handle(manager, action_type, payload=payload, **event)
    assert (result["delivered"], result["status"], result["failure_class"]) == (False, "REJECTED", reason)
    assert manager.requests == []


@pytest.mark.asyncio
async def test_a_refusal_to_queue_reaches_the_alert() -> None:
    result = await _handle(_QueueOnlyManager("not_found"), "cue", detection=heard_detection())
    assert (result["delivered"], result["failure_class"]) == (False, "not_found")


def _rule(rule_id: str, action_type: str, payload: dict) -> RuleDef:
    action = {"type": action_type, "destination": "effector", "payload": payload}
    rule = RuleDef.from_dict({"id": rule_id, "actions": [action]})
    assert rule is not None
    return rule


def test_camera_actions_that_cannot_run_are_not_saved_unless_they_already_were() -> None:
    good = [_rule(kind, kind, {"node_id": "cam-1"}) for kind in ("cue", "capture", "cue_and_capture")]
    bad = [_rule("typo", "que", {"node_id": "cam-1"}), _rule("nameless", "cue", {})]
    assert effector_action_errors(good, saved_rules=[]) == []
    errors = effector_action_errors(good + bad, saved_rules=[])
    assert len(errors) == 2
    assert "rules[3] (typo)" in errors[0] and "cue_and_capture" in errors[0]
    assert "rules[4] (nameless)" in errors[1] and "node_id" in errors[1]
    assert effector_action_errors(good + bad, saved_rules=[rule.to_dict() for rule in bad]) == []


def test_no_default_rule_moves_a_camera() -> None:
    assert not [rule.rule_id for rule in default_rules() for action in rule.actions if action.destination == "effector"]
