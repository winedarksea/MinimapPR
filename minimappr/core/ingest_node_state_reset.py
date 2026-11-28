"""When Python ingest must drop a node's trigger state (plan 2E item 4).

Mirror of the sidecar's ``observe_node_session`` (``dsp_localization_trigger.rs``):
a node's tracked noise floor and detector-family state reset when its boot
session changes (a reboot restarts its audio front end) or when it was not
heard for longer than ``dsp_stream_inactivity_evict_seconds`` (the same
setting the sidecar's stale-stream purge reads), measured on server receipt
time like the sidecar. Without this a floor learnt before a reboot or a long
outage would judge the first frames after it.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

_NANOSECONDS_PER_SECOND = 1_000_000_000
# Least-recently-heard nodes are dropped beyond this (memory bound only).
MAX_TRACKED_NODE_SESSIONS = 1024


@dataclass(slots=True)
class _NodeSession:
    boot_session: str
    last_heard_ns: int


class NodeTriggerStateResetTracker:
    def __init__(self, inactivity_reset_seconds: float) -> None:
        if not inactivity_reset_seconds > 0.0:
            raise ValueError(f"inactivity_reset_seconds must be > 0, got {inactivity_reset_seconds}")
        self._inactivity_reset_ns = int(inactivity_reset_seconds * _NANOSECONDS_PER_SECOND)
        self._sessions: OrderedDict[str, _NodeSession] = OrderedDict()

    def observe(self, node_id: str, boot_session: str, received_ns: int) -> bool:
        """Record the frame; True when the node's trigger state must reset first."""
        previous = self._sessions.get(node_id)
        self._sessions[node_id] = _NodeSession(boot_session=boot_session, last_heard_ns=int(received_ns))
        self._sessions.move_to_end(node_id)
        if len(self._sessions) > MAX_TRACKED_NODE_SESSIONS:
            self._sessions.popitem(last=False)
        if previous is None:
            return False
        return (
            previous.boot_session != boot_session
            or int(received_ns) - previous.last_heard_ns > self._inactivity_reset_ns
        )
