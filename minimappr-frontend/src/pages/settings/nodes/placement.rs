//! "Placement" of a planar node: whether sound reaches it from above or below.
//!
//! A flat microphone array hears a sound and its mirror image through the
//! board alike, so the operator says where it hangs (`overrides.mount_height`).

use super::node_detail_store::{BlockError, BlockSave, NodeDetailStore};
use crate::components::draft::Draft;
use leptos::prelude::*;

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
pub fn PlacementField(node_id: String, store: NodeDetailStore) -> impl IntoView {
    let stored = store.part(|node| selected_mount_height(&node.overrides));
    let is_set = move || stored.with(|stored| stored != UNSET);
    let selected: Draft<String> = Draft::of(stored);
    let save = BlockSave::new();
    let save_placement = move |_| {
        let sent = selected.get_untracked();
        let request = store.save(node_id.clone(), mount_height_patch(&sent));
        save.run(request, move || selected.saved(&sent));
    };

    view! {
        <div class="node-field-block">
            <div class="node-field-head">
                <span>"Placement"</span>
                <span class=move || if is_set() { "pin-indicator is-pinned" } else { "pin-indicator" }>
                    {move || if is_set() { "📌 set" } else { "not set" }}
                </span>
            </div>
            <label class="node-inline-field">
                "Mounted"
                <select prop:value=move || selected.get() on:change=move |ev| selected.change(event_target_value(&ev))>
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
                <button class="btn-sm btn-primary" disabled=move || save.is_saving.get() on:click=save_placement>"Save placement"</button>
            </div>
            <BlockError save=save />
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
