//! A camera's height above the ground below it.
//!
//! A click on the map has no height. The server takes the ground there to be as
//! high as the ground under the camera, which it gets from this value.

use super::node_detail_store::{BlockError, BlockSave, NodeDetailStore};
use crate::components::draft::{number_text, values_to_send, NumberDraft};
use crate::components::number_field::NumberField;
use crate::components::number_rules::{json_number, NumberRules};
use leptos::prelude::*;

const CAMERA_CONFIG: &str = "ptz_camera";
const HEIGHT_ABOVE_GROUND: &str = "height_above_ground_m";
pub const HEIGHT_ABOVE_GROUND_LABEL: &str = "Camera height above ground (m)";
pub const HEIGHT_ABOVE_GROUND_RULES: NumberRules = NumberRules::required().at_least(0.0);

/// The node's capability settings with this height set and the rest kept:
/// saving replaces all of them.
pub fn with_height_above_ground(capability_config: &serde_json::Value, height_m: f64) -> serde_json::Value {
    let mut config = capability_config.as_object().cloned().unwrap_or_default();
    let mut camera = config
        .get(CAMERA_CONFIG)
        .and_then(serde_json::Value::as_object)
        .cloned()
        .unwrap_or_default();
    camera.insert(HEIGHT_ABOVE_GROUND.to_string(), json_number(height_m));
    config.insert(CAMERA_CONFIG.to_string(), camera.into());
    config.into()
}

fn stored_height(capability_config: &serde_json::Value) -> Option<f64> {
    capability_config.get(CAMERA_CONFIG)?.get(HEIGHT_ABOVE_GROUND)?.as_f64()
}

#[component]
pub fn CameraHeightField(node_id: String, store: NodeDetailStore) -> impl IntoView {
    let stored = store.part(|node| stored_height(&node.capability_config));
    let height = NumberDraft::of(
        HEIGHT_ABOVE_GROUND_LABEL,
        HEIGHT_ABOVE_GROUND_RULES,
        Signal::derive(move || number_text(stored.get())),
    );
    let save = BlockSave::new();
    let save_height = move |_| {
        let height_m = match values_to_send([height]) {
            Ok([Some(height_m)]) => height_m,
            Ok([None]) => return,
            Err(problem) => return save.error.set(Some(problem)),
        };
        let node_id = node_id.clone();
        let sent = height.text().get_untracked();
        let request = async move {
            let current = store
                .fetch_capability_config(&node_id)
                .await
                .map_err(|reason| format!("Not saved. The current camera settings could not be read: {reason}"))?;
            let config = with_height_above_ground(&current, height_m);
            store.save(node_id, serde_json::json!({ "capability_config": config })).await
        };
        save.run(request, move || height.text().saved(&sent));
    };

    view! {
        <div class="node-field-block">
            <div class="node-inline-field">
                <span>{HEIGHT_ABOVE_GROUND_LABEL}</span>
                <NumberField draft=height />
                <button class="btn-sm btn-primary" disabled=move || save.is_saving.get() on:click=save_height>
                    "Save height"
                </button>
            </div>
            {move || stored.get().is_none().then(|| view! {
                <p class="muted node-reported-line">"Needed to aim at a point clicked on the map."</p>
            })}
            <BlockError save=save />
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn saving_the_height_keeps_other_settings() {
        let config = json!({"ptz_camera": {"calibration": 1}, "speaker": {"gain": 2}});
        assert_eq!(
            with_height_above_ground(&config, 2.5),
            json!({"ptz_camera": {"calibration": 1, "height_above_ground_m": 2.5}, "speaker": {"gain": 2}})
        );
        assert_eq!(
            with_height_above_ground(&serde_json::Value::Null, 0.0),
            json!({"ptz_camera": {"height_above_ground_m": 0}})
        );
    }

    #[test]
    fn height_must_be_a_real_height() {
        assert_eq!(HEIGHT_ABOVE_GROUND_RULES.parse(" 2.4 "), Ok(Some(2.4)));
        for bad in ["", "-1", "tall", "NaN"] {
            assert!(HEIGHT_ABOVE_GROUND_RULES.parse(bad).is_err());
        }
    }

    #[test]
    fn a_missing_height_is_not_zero() {
        assert_eq!(stored_height(&json!({"ptz_camera": {}})), None);
        assert_eq!(stored_height(&json!({"ptz_camera": {"height_above_ground_m": 0}})), Some(0.0));
    }
}
