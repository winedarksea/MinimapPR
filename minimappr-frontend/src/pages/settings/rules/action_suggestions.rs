//! Known action types and destinations, offered while typing, and what a camera action needs.

use crate::api::{RuleAction, RuleModel};
use leptos::prelude::*;

pub const ACTION_TYPE_LIST_ID: &str = "rule-action-types";
pub const DESTINATION_LIST_ID: &str = "rule-action-destinations";

const CAMERA_DESTINATION: &str = "effector";
const ACTION_TYPES: [(&str, &str); 4] = [
    ("alert", "Raise an alert"),
    ("cue", "Turn a camera to it"),
    ("capture", "Save a still from a camera as it stands"),
    ("cue_and_capture", "Turn a camera to it and save a still"),
];
const DESTINATIONS: [(&str, &str); 4] = [
    ("cop", "The alerts list"),
    ("log", "The server log"),
    ("hass", "Home Assistant"),
    (CAMERA_DESTINATION, "A camera"),
];

#[component]
pub fn RuleActionSuggestions() -> impl IntoView {
    let options = |known: [(&'static str, &'static str); 4]| {
        known
            .into_iter()
            .map(|(value, meaning)| view! { <option value=value>{meaning}</option> })
            .collect_view()
    };
    view! {
        <datalist id=ACTION_TYPE_LIST_ID>{options(ACTION_TYPES)}</datalist>
        <datalist id=DESTINATION_LIST_ID>{options(DESTINATIONS)}</datalist>
    }
}

#[component]
pub fn CameraActionHint(
    rules: RwSignal<Vec<RuleModel>>,
    index: usize,
    action_index: usize,
) -> impl IntoView {
    move || {
        rules
            .with(|items| {
                items
                    .get(index)
                    .and_then(|rule| rule.actions.get(action_index))
                    .and_then(camera_action_hint)
            })
            .map(|hint| view! { <p class="muted">{hint}</p> })
    }
}

fn camera_action_hint(action: &RuleAction) -> Option<&'static str> {
    if action.destination.trim().to_lowercase() != CAMERA_DESTINATION {
        return None;
    }
    let names_a_camera = ["node_id", "effector_id"]
        .iter()
        .any(|key| action.payload.get(key).and_then(|id| id.as_str()).is_some_and(|id| !id.is_empty()));
    let camera_type = ["cue", "capture", "cue_and_capture"]
        .contains(&action.action_type.trim().to_lowercase().as_str());
    if !camera_type {
        Some("For a camera, the type is cue, capture or cue_and_capture.")
    } else if !names_a_camera {
        Some("Name the camera in the payload: {\"node_id\": \"...\"}.")
    } else {
        Some("The camera moves on its own when this rule fires. Keep people clear of it.")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn action(action_type: &str, destination: &str, payload: serde_json::Value) -> RuleAction {
        RuleAction {
            action_type: action_type.to_string(),
            destination: destination.to_string(),
            payload,
            ..RuleAction::default()
        }
    }

    #[test]
    fn camera_actions_say_what_is_missing() {
        let camera = serde_json::json!({"node_id": "cam-1"});
        let hint = |action| camera_action_hint(&action);
        assert_eq!(hint(action("alert", "cop", serde_json::json!({}))), None);
        assert!(hint(action("alert", "effector", camera.clone())).unwrap().contains("cue_and_capture"));
        assert!(hint(action("cue", "effector", serde_json::json!({}))).unwrap().contains("node_id"));
        assert!(hint(action("cue_and_capture", "effector", camera)).unwrap().contains("moves on its own"));
    }
}
