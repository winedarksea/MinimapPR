//! Plain words for the short reasons the camera routes return.

pub fn describe_ptz_failure(reason: &str) -> String {
    if let Some(source) = reason.strip_prefix("camera_moves_itself:") {
        return format!("The camera moves on its own ({source}). Turn that off in the camera first.");
    }
    match reason {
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
        assert_eq!(describe_ptz_failure("command_refused"), "command_refused");
    }
}
