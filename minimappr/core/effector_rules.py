"""Rule actions for cameras (``destination: "effector"``).

``FusionNode._dispatch_rule_action`` awaits handlers in the detection pipeline,
so this one only decides whether there is something to aim at and queues the
request. The camera's worker (``effectors/automatic_aim.py``) does the rest and
writes the outcome on the alert. No default rule uses it.
"""

from __future__ import annotations

import time
from typing import Any

from minimappr.core.effector_aim_target import AimTarget, NodePositionLookup, aim_target_for
from minimappr.core.effectors.automatic_aim import ROUTINE_SKIP_REASONS, CameraRequest, CameraRequestKind
from minimappr.core.effectors.registry import EffectorManager
from minimappr.core.rules import RuleDef
from minimappr.interfaces import ActionDescriptor, RuleActionHandler
from minimappr.models import DetectionEvent, TrackState

EFFECTOR_DESTINATION = "effector"
EFFECTOR_ACTION_TYPES = tuple(kind.value for kind in CameraRequestKind)


class EffectorRuleActionHandler(RuleActionHandler):
    """``cue`` aims, ``capture`` saves a still, ``cue_and_capture`` aims and then saves one.

    ``descriptor.payload["node_id"]`` names the camera. Stored rules with the
    older ``effector_id`` are still accepted.
    """

    def __init__(self, effector_manager: EffectorManager, *, node_position: NodePositionLookup) -> None:
        self._effector_manager = effector_manager
        self._node_position = node_position

    async def handle(
        self,
        descriptor: ActionDescriptor,
        *,
        detection: DetectionEvent | None = None,
        track: TrackState | None = None,
        alert_id: str | None = None,
        rule_id: str | None = None,
    ) -> dict[str, Any]:
        node_id = _camera_node_id(descriptor)
        if not node_id:
            return _refused("missing_node_id")
        if descriptor.action_type not in EFFECTOR_ACTION_TYPES:
            return _refused("unknown_action_type")
        request = CameraRequest(
            node_id=node_id,
            kind=CameraRequestKind(descriptor.action_type),
            alert_id=alert_id,
            detection_id=detection.id if detection is not None else None,
            track_id=track.id if track is not None else None,
        )
        if request.kind is not CameraRequestKind.CAPTURE:
            # Before queueing, so a target of no use cannot replace a good one that waits.
            target = await aim_target_for(
                detection=detection,
                track=track,
                camera_position_m=self._effector_manager.camera_position_m(node_id),
                node_position=self._node_position,
                config=self._effector_manager.automatic_aim_config,
                now_ns=time.time_ns(),
            )
            if not isinstance(target, AimTarget):
                return _refused(target)
            request.target_position_m = target.position_m
            request.heard_ns = target.heard_ns
        refusal = await self._effector_manager.queue_request(request)
        if refusal is not None:
            return _refused(refusal)
        # No "status" or "delivered": the worker may already have written those.
        return {"handler": EFFECTOR_DESTINATION, "queued": True}


def _camera_node_id(action: ActionDescriptor) -> str | None:
    return action.payload.get("node_id") or action.payload.get("effector_id")


def _refused(reason: str) -> dict[str, Any]:
    return {
        "delivered": False,
        "skipped": reason in ROUTINE_SKIP_REASONS,
        "handler": EFFECTOR_DESTINATION,
        "status": "REJECTED",
        "failure_class": reason,
    }


def effector_action_errors(rules: list[RuleDef], *, saved_rules: list[dict[str, Any]]) -> list[str]:
    """Camera actions that could never run.

    Ones the saved file already holds pass: every save sends all rules, so
    refusing an old one would block edits to the others.
    """
    already_saved = [
        (action["type"], action["payload"])
        for rule in saved_rules
        for action in rule["actions"]
        if action["destination"] == EFFECTOR_DESTINATION
    ]
    errors = []
    for index, rule in enumerate(rules):
        for action in rule.actions:
            if action.destination != EFFECTOR_DESTINATION or (action.action_type, action.payload) in already_saved:
                continue
            where = f"rules[{index}] ({rule.rule_id})"
            if action.action_type not in EFFECTOR_ACTION_TYPES:
                known = ", ".join(EFFECTOR_ACTION_TYPES)
                errors.append(f"{where}: unknown effector action type {action.action_type!r}; use {known}")
            if not _camera_node_id(action):
                errors.append(f'{where}: an effector action needs the camera, payload {{"node_id": "..."}}')
    return errors
