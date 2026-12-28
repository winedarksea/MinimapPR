"""Failure classes in words, for people."""

from __future__ import annotations

from minimappr.core.effectors.follow_endings import FOLLOW_ENDINGS_IN_WORDS

_REASONS = {
    **FOLLOW_ENDINGS_IN_WORDS,
    # Where to point
    "no_position": "This alert has no stored position. Alerts from speech text and older alerts have none.",
    "evidence_unreadable": "The stored details of this alert cannot be read.",
    "placed_at_node": "The sound was heard but not located. Its position is only the microphone's own.",
    "bearing_only_camera_far": (
        "Only the direction of the sound is known, and the camera is too far from the microphone that heard it."
    ),
    "distance_not_recorded": (
        "This alert does not say whether its distance was measured or assumed, so its position cannot be trusted."
    ),
    "bearing_origin_unknown": "Only the direction of the sound is known, and not where the microphone stood.",
    "target_time_in_future": "The sound is dated in the future, so a clock was wrong.",
    # Cameras
    "no_camera": "There is no camera.",
    "unknown_camera": "There is no such camera.",
    "camera_not_chosen": "There are several cameras. Choose one.",
    "camera_position_unknown": "The camera's own position is not set.",
    "not_found": "The server is not connected to this camera.",
    "interlock:disarmed": "The camera is disarmed.",
    "interlock:no_go_zone": "The camera may not point there: it is a no-go zone.",
    "rate_limited": "The camera moved a moment ago. Try again in a few seconds.",
    "not_calibrated": "The camera is not calibrated.",
    "held_by_follow": "The camera is following a track for someone.",
    "held_by_calibration": "The camera is being calibrated.",
    "superseded": "The camera was taken for something else.",
    "stopped": "The camera was stopped.",
    "target_above_safe_top": "The target is higher than the camera can safely turn. It went as far up as it can.",
    "near_the_top": "The camera is near the top, where it would flip over.",
    "position_unknown": "The camera did not tell in time where it points, so it was not moved up.",
    "target_out_of_range": "The camera cannot turn that far.",
    "timeout": "The camera did not finish in time.",
    "snapshot_unsupported": "This camera cannot take photos.",
    # Home Assistant
    "bridge_disabled": "Home Assistant is not set up.",
    "bridge_in_other_process": (
        "Home Assistant is connected to another server process, which cannot send alerts on request."
    ),
    "bridge_not_connected": "Home Assistant's message broker is not connected.",
    "bridge_events_off": "Sending events to Home Assistant is switched off.",
    "bridge_purged": "The Home Assistant entities were removed. Publish them again first.",
    "queue_full": "Too many messages are waiting for Home Assistant.",
    # Any
    "already_running": "The same request is still running.",
}
_REASONS_BY_PREFIX = {
    "calibration_outdated": "The camera must be calibrated again",
    "camera_moves_itself": "The camera is set to move by itself",
}


def reason_in_words(failure_class: str) -> str:
    words = _REASONS.get(failure_class)
    if words is not None:
        return words
    prefix, _, detail = failure_class.partition(":")
    if prefix in _REASONS_BY_PREFIX:
        return f"{_REASONS_BY_PREFIX[prefix]} ({detail.replace('_', ' ')})."
    return f"It did not work ({failure_class})."
