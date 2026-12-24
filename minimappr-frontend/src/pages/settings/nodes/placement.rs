//! "Placement" of a planar node: whether sound reaches it from above or below.
//!
//! A flat microphone array hears a sound and its mirror image through the
//! board alike, so the operator says where it hangs (`overrides.mount_height`).

use super::patch_node;
use leptos::prelude::*;
use leptos::task::spawn_local;

/// The only node type whose solves use the setting.
const PLANAR_NODE_TYPE: &str = "sirith_planar";
const MOUNT_HEIGHT_OVERRIDE: &str = "mount_height";
/// The select's value for "no override".
const UNSET: &str = "";

pub fn placement_applies(node_type: Option<&str>) -> bool {
    node_type == Some(PLANAR_NODE_TYPE)
}

/// The stored choice, `""` when unset.
fn selected_mount_height(overrides: &serde_json::Value) -> String {
    overrides
        .get(MOUNT_HEIGHT_OVERRIDE)
        .and_then(serde_json::Value::as_str)
        .unwrap_or(UNSET)
        .to_string()
}

fn mount_height_patch(selected: &str) -> serde_json::Value {
    if selected == UNSET {
        serde_json::json!({ "clear_overrides": [MOUNT_HEIGHT_OVERRIDE] })
    } else {
        serde_json::json!({ "overrides": { MOUNT_HEIGHT_OVERRIDE: selected } })
    }
}

#[component]
pub fn PlacementField(node_id: String, overrides: serde_json::Value, reload: Callback<()>) -> impl IntoView {
    let stored = selected_mount_height(&overrides);
    let is_set = stored != UNSET;
    let selected = RwSignal::new(stored);
    let error: RwSignal<Option<String>> = RwSignal::new(None);

    let save = move |_| {
        let id = node_id.clone();
        let body = mount_height_patch(&selected.get_untracked());
        error.set(None);
        spawn_local(async move {
            match patch_node(&id, body).await {
                Ok(_) => reload.run(()),
                Err(message) => error.set(Some(message)),
            }
        });
    };

    view! {
        <div class="node-field-block">
            <div class="node-field-head">
                <span>"Placement"</span>
                <span class=if is_set { "pin-indicator is-pinned" } else { "pin-indicator" }>
                    {if is_set { "📌 set" } else { "not set" }}
                </span>
            </div>
            <label class="node-inline-field">
                "Mounted"
                <select prop:value=move || selected.get() on:change=move |ev| selected.set(event_target_value(&ev))>
                    <option value=UNSET>"Not set (site default)"</option>
                    <option value="near_ground">"Near the ground: sound comes from above"</option>
                    <option value="elevated">"Elevated: sound comes from below"</option>
                </select>
            </label>
            <p class="muted node-reported-line">
                "Set this on every elevated board: without it the site default applies, normally sound from above. \
                 Used only when this node locates a sound by itself. The more a board is tilted, the fewer sounds it settles, \
                 and it settles none on a board mounted flat against a wall. \
                 A board mounted upside down or tilted still needs its orientation entered below."
            </p>
            <div class="node-field-actions">
                <button class="btn-sm btn-primary" on:click=save>"Save placement"</button>
            </div>
            {move || error.get().map(|message| view! { <p class="daily-error">{message}</p> })}
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_planar_nodes_offer_the_choice() {
        assert!(placement_applies(Some("sirith_planar")));
        for other in [Some("sirith_tetra"), Some("point"), Some("array"), None] {
            assert!(!placement_applies(other));
        }
    }

    #[test]
    fn choices_set_the_override_and_unset_clears_it() {
        assert_eq!(mount_height_patch("elevated"), json!({"overrides": {"mount_height": "elevated"}}));
        assert_eq!(mount_height_patch(UNSET), json!({"clear_overrides": ["mount_height"]}));
    }

    #[test]
    fn the_stored_choice_is_read_back() {
        assert_eq!(selected_mount_height(&json!({"mount_height": "near_ground"})), "near_ground");
        assert_eq!(selected_mount_height(&json!({"position_m": [0, 0, 1]})), UNSET);
        assert_eq!(selected_mount_height(&serde_json::Value::Null), UNSET);
    }
}
