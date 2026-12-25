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
        "no_tags_seen" => "No tags found in the picture. Move closer, add light, or use larger tags.",
        "tags_out_of_reach" => "The camera cannot look that low or high. Move the tag nearer to the camera's height.",
        "tags_lost_after_centering" => "The tag was lost while centering it. Try again.",
        "camera_not_at_rest" => "The camera was still moving. Try again.",
        "point_too_close" => "That point is too close to the camera.",
        "zoom_changed_between_tags" => "The zoom changed between tags. Record them all at the same zoom.",
        "opencv_not_installed" => "The server lacks OpenCV, which finds the tags. Install the effector extra.",
        "picture_settings_unknown" => "The camera did not report its flip and mirror settings.",
        "interlock:disarmed" => "The camera is disarmed. Arm it first.",
        "interlock:no_go_zone" => "That point is in a no-go zone.",
        "rate_limited" => "Too soon after the last move.",
        "not_calibrated" => "The camera is not calibrated yet, so it cannot aim at a position.",
        "target_out_of_range" => "The camera cannot turn that far.",
        "camera_position_unknown" => "Set the camera's position first.",
        "camera_height_unknown" => "Set the camera's height above ground first (Settings, Nodes).",
        "held_by_calibration" => "Calibration is using the camera.",
        "manual_control_unsupported" => "This camera has no manual controls here.",
        "stop_unsupported" => "This camera cannot be stopped from here.",
        "superseded" => "Replaced by another move.",
        "stopped" => "Stopped.",
        "hold_ended" => "The move ended. Press again to continue.",
        "stalled" => "The camera did not move.",
        "timeout" => "The camera did not answer in time.",
        "did_not_converge" | "not_settled" => "The camera did not settle on the target.",
        "not_found" => "The camera is not connected.",
        other => other,
    }
    .to_string()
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
        assert_eq!(describe_ptz_failure("command_refused"), "command_refused");
    }
}
