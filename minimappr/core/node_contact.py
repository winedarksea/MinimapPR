"""When a node was last in contact.

Nodes report by heartbeat. A camera sends none: the server asks it, and its answers count instead.
Only for a node that is nothing but a camera: the answer of a camera says nothing about the
sensors beside it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from minimappr.models import NodeCapability, PtzStatus

_ONLY_A_CAMERA = {NodeCapability.PTZ_CAMERA.value}


@dataclass(frozen=True)
class NodeContact:
    # 0 for a node that never was in contact.
    last_seen_ns: int
    # From when on the lack of news counts against the node.
    silent_since_ns: int


def is_only_a_camera(node: Mapping[str, Any]) -> bool:
    return set(node.get("capabilities") or []) == _ONLY_A_CAMERA


def node_contact(
    node: Mapping[str, Any],
    camera_status: PtzStatus | None,
    *,
    camera_poll_interval_seconds: float,
) -> NodeContact:
    heartbeat_ns = int(node.get("last_seen_ns") or 0)
    answer_ns = _last_answer_ns(camera_status) if is_only_a_camera(node) else 0
    if answer_ns <= heartbeat_ns:
        return NodeContact(last_seen_ns=heartbeat_ns, silent_since_ns=heartbeat_ns)
    # Nobody asks a camera again before the next poll, however long the interval is set.
    next_poll_ns = answer_ns + int(camera_poll_interval_seconds * 1_000_000_000)
    return NodeContact(last_seen_ns=answer_ns, silent_since_ns=next_poll_ns)


def _last_answer_ns(status: PtzStatus | None) -> int:
    # A failed poll keeps the time of the answer before it, which ages. "offline" is no answer.
    if status is None or status.state == "offline":
        return 0
    return status.last_seen_ns or 0
