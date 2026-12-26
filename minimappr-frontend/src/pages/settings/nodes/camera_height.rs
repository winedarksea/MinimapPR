//! A camera's height above the ground below it.
//!
//! A click on the map has no height. The server takes the ground there to be as
//! high as the ground under the camera, which it gets from this value.

use super::detail::fetch_capability_config;
use super::patch_node;
use leptos::prelude::*;
use leptos::task::spawn_local;

const CAMERA_CONFIG: &str = "ptz_camera";
const HEIGHT_ABOVE_GROUND: &str = "height_above_ground_m";

pub fn parse_height_above_ground_m(text: &str) -> Result<f64, String> {
    text.trim()
        .parse::<f64>()
        .ok()
        .filter(|height| height.is_finite() && *height >= 0.0)
        .ok_or_else(|| "Height above ground must be a number of meters, 0 or more".to_string())
}

/// The node's capability settings with this height set and the rest kept:
/// saving replaces all of them.
pub fn with_height_above_ground(capability_config: &serde_json::Value, height_m: f64) -> serde_json::Value {
    let mut config = capability_config.as_object().cloned().unwrap_or_default();
    let mut camera = config
        .get(CAMERA_CONFIG)
        .and_then(serde_json::Value::as_object)
        .cloned()
        .unwrap_or_default();
    camera.insert(HEIGHT_ABOVE_GROUND.to_string(), height_m.into());
    config.insert(CAMERA_CONFIG.to_string(), camera.into());
    config.into()
}

#[component]
pub fn CameraHeightField(
    node_id: String,
    capability_config: serde_json::Value,
    reload: Callback<()>,
) -> impl IntoView {
    let stored = capability_config
        .get(CAMERA_CONFIG)
        .and_then(|camera| camera.get(HEIGHT_ABOVE_GROUND))
        .and_then(serde_json::Value::as_f64);
    let height = RwSignal::new(stored.map(|value| value.to_string()).unwrap_or_default());
    let error: RwSignal<Option<String>> = RwSignal::new(None);

    let save = move |_| {
        error.set(None);
        let height_m = match parse_height_above_ground_m(&height.get_untracked()) {
            Ok(height_m) => height_m,
            Err(message) => {
                error.set(Some(message));
                return;
            }
        };
        let id = node_id.clone();
        spawn_local(async move {
            let saved = match fetch_capability_config(&id).await {
                Ok(current) => {
                    let config = with_height_above_ground(&current, height_m);
                    patch_node(&id, serde_json::json!({ "capability_config": config })).await
                }
                Err(message) => Err(message),
            };
            match saved {
                Ok(()) => reload.run(()),
                Err(message) => error.set(Some(message)),
            }
        });
    };

    view! {
        <div class="node-field-block">
            <label class="node-inline-field">
                "Camera height above ground (m)"
                <input type="number" step="0.1" min="0" prop:value=move || height.get()
                    on:input=move |ev| height.set(event_target_value(&ev)) />
                <button class="btn-sm btn-primary" on:click=save>"Save height"</button>
            </label>
            {stored.is_none().then(|| view! {
                <p class="muted node-reported-line">"Needed to aim at a point clicked on the map."</p>
            })}
            {move || error.get().map(|message| view! { <p class="daily-error">{message}</p> })}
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
            json!({"ptz_camera": {"height_above_ground_m": 0.0}})
        );
    }

    #[test]
    fn height_must_be_a_real_height() {
        assert_eq!(parse_height_above_ground_m(" 2.4 "), Ok(2.4));
        for bad in ["", "-1", "tall", "NaN"] {
            assert!(parse_height_above_ground_m(bad).is_err());
        }
    }
}
