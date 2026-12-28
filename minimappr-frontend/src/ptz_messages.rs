//! Plain words for the short reasons the camera routes return.

pub fn describe_ptz_failure(reason: &str) -> String {
    if let Some(source) = reason.strip_prefix("camera_moves_itself:") {
        return format!("The camera moves on its own ({source}). Turn that off in the camera first.");
    }
    if let Some(changed) = reason.strip_prefix("calibration_outdated:") {
        let changed = changed.replace('_', " ");
        return format!("The {changed} changed since the camera was calibrated. Calibrate it again.");
    }
    if let Some(tag) = reason.strip_prefix("measurements_disagree:") {
        return format!("The measurements do not fit together, so nothing was saved. Check tag {tag} first.");
    }
    if let Some(tags) = reason.strip_prefix("tags_not_recorded:") {
        return format!("Record these tags again: {tags}.");
    }
    if let Some(tags) = reason.strip_prefix("tags_missed:") {
        return format!("Recorded, except tag {tags}: too low or high for the camera, or lost while centering.");
    }
    match reason {
        "position_jumped" => "The camera's motor count shifted by itself. Check the calibration against a tag, or record the tags again.",
        "calibration_shifted" => "The tag is not where the calibration says. Record the tags and calibrate again.",
        "no_known_tag_in_view" => "No calibration tag was where it should be. Put the tags back, or calibrate again.",
        "calibration_has_no_tags" => "This calibration was made without tags, so there is nothing to check it against.",
        "no_tags_seen" => "No tags found in the picture. Move closer, add light, or use larger tags.",
        "tags_out_of_reach" => "The camera cannot look that low or high. Move the tag nearer to the camera's height.",
        "tags_lost_after_centering" => "The tag was lost while centering it. Try again.",
        "camera_not_at_rest" => "The camera was still moving. Try again.",
        "mount_tilt_implausible" => "These positions would mean a strongly tilted camera, so nothing was saved. Check the heights, the distances and what they are measured from.",
        "point_too_close" => "That point is too close to the camera.",
        "zoom_changed_between_tags" => "The zoom changed between tags. Record them all at the same zoom.",
        "opencv_not_installed" => "The server lacks OpenCV, which finds the tags. Install the effector extra.",
        "picture_settings_unknown" => "The camera did not report its flip and mirror settings.",
        "interlock:disarmed" => "The camera is disarmed. Arm it first.",
        "interlock:no_go_zone" => "That point is in a no-go zone.",
        "rate_limited" => "Too soon after the last move.",
        "not_calibrated" => "The camera is not calibrated yet, so it cannot aim at a position.",
        "near_the_top" => "The camera is near the top, where it would flip over. A slower speed gets a little higher.",
        "position_unknown" => "The camera did not tell in time where it points, so it was not moved up.",
        "target_above_safe_top" => "The target is higher than the camera can safely turn. It went as far up as it can.",
        "target_out_of_range" => "The camera cannot turn that far.",
        "camera_position_unknown" => "Set the camera's position first.",
        "camera_height_unknown" => "Set the camera's height above ground first (Settings, Nodes).",
        "held_by_manual" => "Someone was moving the camera by hand, so it was left alone.",
        "placed_at_node" => "The sound could not be located, only heard at a node.",
        "bearing_only_camera_far" => "Only the direction from a node is known, and the camera is not beside that node.",
        "bearing_origin_unknown" => "Only a direction is known, and not from where.",
        "target_too_old" => "It was heard too long ago.",
        "target_time_in_future" => "The node's clock is wrong, so the age of the sound is unknown.",
        "no_target_position" => "There was nothing with a position to aim at.",
        "arrival_unconfirmed" => "The camera does not report its position, so no still was taken.",
        "camera_shut_down" => "The camera was removed or the server stopped.",
        "missing_node_id" => "The rule does not name a camera.",
        "unknown_action_type" => "The rule has an action type cameras do not know.",
        "held_by_follow" => "The camera is following a track for someone, so it was left alone.",
        "held_by_calibration" => "Calibration is using the camera.",
        "manual_control_unsupported" => "This camera has no manual controls here.",
        "stop_unsupported" => "This camera cannot be stopped from here.",
        "superseded" => "Replaced by another move.",
        "stopped" => "Stopped.",
        "manual_move" => "Someone asked the camera for another move.",
        "calibration" => "Someone calibrated or checked the camera.",
        "replaced_by_follow" => "Someone asked the camera to follow something.",
        "disarmed" => "The camera was disarmed.",
        "camera_replaced" => "The settings of the camera were changed.",
        "camera_reconnected" => "The connection to the camera was made anew.",
        "camera_removed" => "The camera was removed.",
        "server_shutdown" => "The server was shut down.",
        "hold_ended" => "The move ended. Press again to continue.",
        "stalled" => "The camera did not move.",
        "timeout" => "The camera did not answer in time.",
        "did_not_converge" | "not_settled" => "The camera did not settle on the target.",
        "unreachable" => "The camera cannot be reached on the network.",
        "login_rejected" => "The camera refused the username or password.",
        "not_found" => "The camera is not connected.",
        "no_sender" | "no_camera" => "No camera is set up on the server.",
        "command_refused" => "The camera refused the command.",
        "bad_response" => "The camera's answer could not be read.",
        "camera_busy" => "The camera was busy. Try again.",
        "driver_refused" => "The camera's driver refused it.",
        "not_connected" => "The camera is not connected.",
        "no_movement_strategy" => "The camera offers no way to move it from here.",
        "snapshot_unsupported" => "This camera cannot save stills from here.",
        "rtsp_frame_grab_failed" => "No picture came from the camera's video.",
        "onvif_package_missing" => "The server lacks the ONVIF package. Install the effector extra.",
        // Not a code but a sentence, such as the detail of a request error.
        sentence if sentence.contains(char::is_whitespace) => sentence,
        code => return format!("It did not work ({}).", code.replace('_', " ")),
    }
    .to_string()
}

/// What became of a rule's camera action, from the alert's payload. None for other alerts.
pub fn describe_camera_alert(destination: &str, payload: &serde_json::Value) -> Option<String> {
    if destination != "effector" {
        return None;
    }
    let text = |key: &str| payload.get(key).and_then(|value| value.as_str());
    let reason = text("failure_class").map(describe_ptz_failure);
    Some(match (text("status"), text("detail"), reason) {
        (None, _, _) if payload.get("queued").is_some() => "Camera: waiting or moving.".to_string(),
        (Some("COMPLETED"), Some("camera_moved_during_still"), _) => {
            "Camera: still saved, but the camera was moved while taking it.".to_string()
        }
        (Some("COMPLETED"), _, _) => "Camera: done.".to_string(),
        (_, Some("aimed_without_still"), Some(reason)) => {
            format!("Camera: aimed, but no still was saved. {reason}")
        }
        (_, _, Some(reason)) => format!("Camera: {reason}"),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_reasons_read_as_sentences_and_others_stay_visible() {
        assert!(describe_ptz_failure("interlock:disarmed").contains("Arm it"));
        assert!(describe_ptz_failure("camera_moves_itself:smart_tracking").contains("smart_tracking"));
        assert!(describe_ptz_failure("calibration_outdated:camera_position").starts_with("The camera position changed"));
        assert!(describe_ptz_failure("measurements_disagree:3").contains("tag 3"));
        assert_eq!(describe_ptz_failure("command_refused"), "The camera refused the command.");
        assert_eq!(describe_ptz_failure("some_new_reason"), "It did not work (some new reason).");
        assert_eq!(describe_ptz_failure("Node not found"), "Node not found");
    }

    #[test]
    fn camera_alerts_say_what_happened() {
        let describe = |payload| describe_camera_alert("effector", &payload).unwrap();
        assert!(describe(serde_json::json!({"queued": true})).contains("moving"));
        assert!(describe(serde_json::json!({"queued": true, "status": "COMPLETED", "detail": null})).contains("done"));
        let skipped = serde_json::json!({"status": "REJECTED", "failure_class": "placed_at_node"});
        assert!(describe(skipped.clone()).contains("could not be located"));
        let no_still = serde_json::json!({"status": "FAILED", "failure_class": "timeout", "detail": "aimed_without_still"});
        assert!(describe(no_still).contains("no still"));
        let no_camera = serde_json::json!({"delivered": false, "failure_class": "no_sender", "error": "no effector sender is set up"});
        assert_eq!(describe(no_camera), "Camera: No camera is set up on the server.");
        assert_eq!(describe_camera_alert("cop", &skipped), None);
        assert_eq!(describe_camera_alert("effector", &serde_json::json!({})), None);
    }
}
