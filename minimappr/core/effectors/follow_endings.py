"""Why a camera stopped following a track, as codes and in words for people."""

from __future__ import annotations

STOPPED = "stopped"
MANUAL_MOVE = "manual_move"
CALIBRATION = "calibration"
DISARMED = "disarmed"
CAMERA_RECONNECTED = "camera_reconnected"
CAMERA_REPLACED = "camera_replaced"
CAMERA_REMOVED = "camera_removed"
SERVER_SHUTDOWN = "server_shutdown"
REPLACED_BY_FOLLOW = "replaced_by_follow"
TIME_LIMIT = "follow_time_limit"
TRACK_LOST = "track_lost"
TRACK_HEARD_ONLY = "track_heard_only"
TRACK_DIRECTION_ONLY = "track_direction_only"
TRACK_NOT_MEASURED = "track_not_measured"
NO_TRACK = "no_track"

FOLLOW_ENDINGS_IN_WORDS = {
    STOPPED: "The camera was stopped.",
    MANUAL_MOVE: "Someone asked the camera for another move.",
    CALIBRATION: "The camera was calibrated or checked.",
    DISARMED: "The camera was disarmed.",
    CAMERA_RECONNECTED: "The connection to the camera was made anew.",
    CAMERA_REPLACED: "The settings of the camera were changed.",
    CAMERA_REMOVED: "The camera was removed.",
    SERVER_SHUTDOWN: "The server was shut down.",
    REPLACED_BY_FOLLOW: "The camera was asked to follow something else.",
    TIME_LIMIT: "The time limit was reached.",
    TRACK_LOST: "The track was lost: nothing was heard from it recently.",
    TRACK_HEARD_ONLY: "The track is still heard, but not located any more.",
    TRACK_DIRECTION_ONLY: "Only the direction of the track is known, not its place.",
    TRACK_NOT_MEASURED: "The track is still heard, but its distance is not measured now, so its place is not known.",
    NO_TRACK: "This alert has no track to follow.",
}
