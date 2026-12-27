//! What an alert itself says: its message, and what became of the rule's own action.
//! What a person did with it is in `alert_actions`, and stays apart.

use crate::ptz_messages::{describe_camera_alert, describe_ptz_failure};
use crate::state::alert_feed::alert_status;
use crate::state::Alert;
use serde_json::Value;

/// Alerts of the live map page itself carry no destination.
const DEFAULT_ALERT_DESTINATION: &str = "cop";

fn alert_destination(alert: &Alert) -> &str {
    alert.destination.as_deref().unwrap_or(DEFAULT_ALERT_DESTINATION)
}

/// The names of the rule editor's destinations, short.
pub fn alert_destination_text(alert: &Alert) -> &str {
    match alert_destination(alert) {
        "cop" => "Alerts list",
        "log" => "Server log",
        "effector" => "Camera",
        "hass" | "home_assistant" => "Home Assistant",
        other => other,
    }
}

fn payload_text<'a>(alert: &'a Alert, key: &str) -> Option<&'a str> {
    alert.payload.get(key).and_then(Value::as_str).filter(|text| !text.is_empty())
}

/// A live event has its message beside the payload, a stored alert inside it.
pub fn alert_message(alert: &Alert) -> Option<String> {
    alert.message.clone().filter(|text| !text.is_empty()).or_else(|| payload_text(alert, "message").map(str::to_string))
}

/// None when the rule only had to raise the alert, and did.
pub fn rule_outcome_text(alert: &Alert) -> Option<String> {
    let camera_outcome = describe_camera_alert(alert_destination(alert), &alert.payload);
    let error = payload_text(alert, "error");
    // The status changes when somebody handles the alert; the payload keeps what happened.
    let has_failed = alert_status(alert) == "action_failed"
        || error.is_some()
        || alert.payload.get("delivered").and_then(Value::as_bool) == Some(false);
    if !has_failed {
        return camera_outcome;
    }
    let reason = camera_outcome
        .or_else(|| error.map(str::to_string))
        .or_else(|| payload_text(alert, "detail").map(str::to_string))
        .or_else(|| payload_text(alert, "failure_class").map(describe_ptz_failure))
        .unwrap_or_else(|| "no reason was recorded".to_string());
    Some(format!("The rule's own action failed: {reason}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn alert(fields: Value) -> Alert {
        serde_json::from_value(fields).unwrap()
    }

    #[test]
    fn the_message_is_found_in_live_and_stored_alerts() {
        assert_eq!(alert_message(&alert(json!({"message": "live"}))).as_deref(), Some("live"));
        assert_eq!(alert_message(&alert(json!({"payload": {"message": "stored"}}))).as_deref(), Some("stored"));
        assert_eq!(alert_message(&alert(json!({"payload": {}}))), None);
    }

    #[test]
    fn a_failure_of_the_rule_keeps_its_reason_after_somebody_handled_the_alert() {
        let outcome = |fields| rule_outcome_text(&alert(fields));
        let failed = json!({"status": "acknowledged", "destination": "cop", "payload": {"error": "boom", "delivered": false}});
        assert_eq!(outcome(failed).as_deref(), Some("The rule's own action failed: boom"));
        let camera = json!({"status": "action_failed", "destination": "effector",
            "payload": {"status": "REJECTED", "failure_class": "interlock:disarmed"}});
        assert!(outcome(camera).unwrap().contains("Camera: The camera is disarmed"));
        let home_assistant = json!({"status": "action_failed", "destination": "hass",
            "payload": {"failure_class": "queue_full", "detail": "the outbound publish queue is full"}});
        assert!(outcome(home_assistant).unwrap().ends_with("the outbound publish queue is full"));
        assert!(outcome(json!({"status": "action_failed"})).unwrap().contains("no reason was recorded"));
        assert_eq!(outcome(json!({"status": "sent", "payload": {"message": "x"}})), None);
        // An ordinary skip of the camera is no failure.
        let skipped = json!({"status": "sent", "destination": "effector",
            "payload": {"status": "REJECTED", "failure_class": "placed_at_node"}});
        assert!(outcome(skipped).unwrap().starts_with("Camera: "));
    }
}
