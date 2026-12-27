//! Location & orientation of a node — per-field (position / orientation) pinning.

use super::node_detail_store::{node_url, BlockError, BlockSave, NodeDetail, NodeDetailStore, Orientation};
use super::placement::{placement_applies, PlacementField};
use crate::api::readable_refusal;
use crate::components::draft::{number_text, values_to_send, Draft, NumberDraft};
use crate::components::number_field::NumberField;
use crate::components::number_rules::{json_number, NumberRules};
use gloo_net::http::Request;
use leptos::prelude::*;
use serde_json::{json, Value};

const AUTOMATIC_FILTER: &str = "automatic";
const COORDINATE: NumberRules = NumberRules::required();
// The angles the server accepts (`NodeOrientation`).
const YAW: NumberRules = NumberRules::required().between(-360.0, 360.0);
const PITCH: NumberRules = NumberRules::required().between(-90.0, 90.0);
const ROLL: NumberRules = NumberRules::required().between(-180.0, 180.0);

/// `None` where the rules let a blank through, which those above never do.
fn position_changes(position: [Option<f64>; 3]) -> Option<Value> {
    let [Some(east), Some(north), Some(up)] = position else { return None };
    Some(json!({ "overrides": { "position_m": [json_number(east), json_number(north), json_number(up)] } }))
}

fn orientation_changes(orientation: [Option<f64>; 3]) -> Option<Value> {
    let [Some(yaw), Some(pitch), Some(roll)] = orientation else { return None };
    Some(json!({ "overrides": { "orientation": {
        "yaw_deg": json_number(yaw), "pitch_deg": json_number(pitch), "roll_deg": json_number(roll),
    } } }))
}

fn processing_changes(mobility: &str, position_filter: &str) -> Value {
    if position_filter == AUTOMATIC_FILTER {
        json!({ "overrides": { "mobility": mobility }, "clear_overrides": ["position_filter"] })
    } else {
        json!({ "overrides": { "mobility": mobility, "position_filter": position_filter } })
    }
}

fn reported_position_text(node: &NodeDetail) -> String {
    let values = node.reported_position_m.clone().unwrap_or_default();
    if values.is_empty() {
        return "—".to_string();
    }
    values.iter().map(|value| format!("{value:.2}")).collect::<Vec<_>>().join(", ")
}

fn orientation_text(orientation: Option<Orientation>) -> String {
    orientation.map_or_else(
        || "—".to_string(),
        |angles| format!("{:.1}, {:.1}, {:.1}", angles.yaw_deg, angles.pitch_deg, angles.roll_deg),
    )
}

#[component]
pub fn LocationSection(node_id: String, store: NodeDetailStore) -> impl IntoView {
    let node_type = store.part(|node| node.node_type.clone());
    let id = StoredValue::new(node_id);
    view! {
        <section class="node-section-card">
            <h3 class="node-section-title">"Location & Orientation"</h3>
            <PositionProcessingBlock node_id=id.get_value() store=store />
            <PinnedNumbersBlock
                node_id=id.get_value()
                store=store
                title="Position (x east, y north, z up, in m)"
                pin_label="Pin position"
                pinned_keys=&["position_m", "position_geo"]
                reported=store.part(reported_position_text)
                drafts=[("x (m)", 0), ("y (m)", 1), ("z (m)", 2)].map(|(label, axis)| {
                    // Blank when the node has no position: 0 would claim it stands at the site origin.
                    let stored = store.part(move |node| {
                        number_text(node.position_m.as_ref().and_then(|position| position.get(axis).copied()).map(to_whole_micrometres))
                    });
                    NumberDraft::of(label, COORDINATE, stored)
                })
                changes=position_changes
            />
            {move || placement_applies(node_type.get().as_deref()).then(|| view! {
                <PlacementField node_id=id.get_value() store=store />
            })}
            <PinnedNumbersBlock
                node_id=id.get_value()
                store=store
                title="Orientation (yaw, pitch, roll °)"
                pin_label="Pin orientation"
                pinned_keys=&["orientation"]
                reported=store.part(|node| orientation_text(node.reported_orientation))
                drafts=[
                    NumberDraft::of("Yaw (°)", YAW, store.part(|node| number_text(node.orientation.map(|o| o.yaw_deg)))),
                    NumberDraft::of("Pitch (°)", PITCH, store.part(|node| number_text(node.orientation.map(|o| o.pitch_deg)))),
                    NumberDraft::of("Roll (°)", ROLL, store.part(|node| number_text(node.orientation.map(|o| o.roll_deg)))),
                ]
                changes=orientation_changes
            />
        </section>
    }
}

/// Three numbers that are pinned together over what the node reports.
#[component]
fn PinnedNumbersBlock(
    node_id: String,
    store: NodeDetailStore,
    title: &'static str,
    pin_label: &'static str,
    pinned_keys: &'static [&'static str],
    reported: Signal<String>,
    drafts: [NumberDraft; 3],
    changes: fn([Option<f64>; 3]) -> Option<Value>,
) -> impl IntoView {
    let save = BlockSave::new();
    let is_pinned = store.part(move |node| pinned_keys.iter().any(|key| node.override_pinned(key)));
    let id = StoredValue::new(node_id);

    let pin = move |_| {
        let changes = match values_to_send(drafts) {
            Ok(values) => changes(values),
            Err(problem) => return save.error.set(Some(problem)),
        };
        let Some(changes) = changes else { return };
        let sent = drafts.map(|draft| draft.text().get_untracked());
        save.run(store.save(id.get_value(), changes), move || {
            for (draft, text) in drafts.into_iter().zip(&sent) {
                draft.text().saved(text);
            }
        });
    };
    let unpin = move |_| save.run(store.save(id.get_value(), json!({ "clear_overrides": pinned_keys })), || {});

    view! {
        <div class="node-field-block" role="group" aria-label=title>
            <div class="node-field-head">
                <span>{title}</span>
                <span class=move || if is_pinned.get() { "pin-indicator is-pinned" } else { "pin-indicator" }>
                    {move || if is_pinned.get() { "📌 pinned" } else { "reported" }}
                </span>
            </div>
            <p class="muted node-reported-line">{move || format!("Reported: {}", reported.get())}</p>
            <div class="node-xyz">
                {drafts.map(|draft| view! { <NumberField draft=draft /> }).into_iter().collect_view()}
            </div>
            <div class="node-field-actions">
                <button class="btn-sm btn-primary" disabled=move || save.is_saving.get() on:click=pin>{pin_label}</button>
                <button class="btn-sm" disabled=move || !is_pinned.get() || save.is_saving.get() on:click=unpin>"Unpin"</button>
            </div>
            <BlockError save=save />
        </div>
    }
}

#[component]
fn PositionProcessingBlock(node_id: String, store: NodeDetailStore) -> impl IntoView {
    let save = BlockSave::new();
    let id = StoredValue::new(node_id);
    let mobility =
        Draft::of(store.part(|node| node.mobility.clone().unwrap_or_else(|| "stationary".to_string())));
    let position_filter =
        Draft::of(store.part(|node| node.position_filter.clone().unwrap_or_else(|| AUTOMATIC_FILTER.to_string())));
    let is_overridden =
        store.part(|node| node.override_pinned("mobility") || node.override_pinned("position_filter"));
    let learns_position = store.part(|node| node.effective_position_filter.as_deref() == Some("kde"));
    let effective = store.part(|node| {
        let estimator = node.position_estimator.clone().unwrap_or_default();
        let filter = node.effective_position_filter.clone().or(estimator.effective_filter);
        let spread = estimator.horizontal_std_m.map(|value| format!(" · {value:.1} m σ")).unwrap_or_default();
        format!(
            "Effective: {} · {} · {} fixes{spread}",
            filter.unwrap_or_else(|| "kde".to_string()),
            estimator.status,
            estimator.sample_count,
        )
    });

    let save_processing = move |_| {
        let sent: [String; 2] = [mobility, position_filter].map(Draft::get_untracked);
        let changes = processing_changes(&sent[0], &sent[1]);
        save.run(store.save(id.get_value(), changes), move || {
            mobility.saved(&sent[0]);
            position_filter.saved(&sent[1]);
        });
    };
    let reset_learned_position = move |_| {
        let node_id = id.get_value();
        let reset = async move {
            let answer = Request::post(&format!("{}/position-estimator/reset", node_url(&node_id)))
                .send()
                .await
                .map_err(|error| format!("Not reset. {error}"))?;
            if !answer.ok() {
                let reason = answer.text().await.unwrap_or_default();
                return Err(format!("Not reset. {}", readable_refusal(&reason)));
            }
            store.show_saved(node_id).await
        };
        save.run(reset, || {});
    };

    view! {
        <div class="node-field-block">
            <div class="node-field-head">
                <span>"Position processing"</span>
                <span class=move || if is_overridden.get() { "pin-indicator is-pinned" } else { "pin-indicator" }>
                    {move || if is_overridden.get() { "📌 overridden" } else { "automatic" }}
                </span>
            </div>
            <label class="node-inline-field">
                "Mobility"
                <select prop:value=move || mobility.get() on:change=move |ev| mobility.change(event_target_value(&ev))>
                    <option value="stationary">"Stationary"</option>
                    <option value="mobile">"Mobile"</option>
                </select>
            </label>
            <label class="node-inline-field">
                "Position filter"
                <select
                    prop:value=move || position_filter.get()
                    on:change=move |ev| position_filter.change(event_target_value(&ev))
                >
                    <option value=AUTOMATIC_FILTER>"Automatic"</option>
                    <option value="raw">"Raw"</option>
                    <option value="kalman">"Kalman"</option>
                    <option value="kde">"KDE"</option>
                </select>
            </label>
            <p class="muted node-reported-line">{move || effective.get()}</p>
            <div class="node-field-actions">
                <button class="btn-sm btn-primary" disabled=move || save.is_saving.get() on:click=save_processing>
                    "Save processing"
                </button>
                {move || learns_position.get().then(|| view! {
                    <button class="btn-sm" disabled=move || save.is_saving.get() on:click=reset_learned_position>
                        "Reset learned position"
                    </button>
                })}
            </div>
            <BlockError save=save />
        </div>
    }
}

/// Computed positions carry rounding noise: -7.97e-12 m is 0.
fn to_whole_micrometres(metres: f64) -> f64 {
    const MICROMETRES_PER_METRE: f64 = 1e6;
    // Adding 0 turns -0 into 0.
    (metres * MICROMETRES_PER_METRE).round() / MICROMETRES_PER_METRE + 0.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_position_is_shown_without_rounding_noise() {
        let shown = |metres| number_text(Some(to_whole_micrometres(metres)));
        assert_eq!(shown(-0.000000000007973917605699706), "0");
        assert_eq!(shown(-12.345678), "-12.345678");
    }

    #[test]
    fn coordinates_are_sent_as_typed_and_never_filled_in() {
        assert_eq!(
            position_changes([Some(0.0), Some(-0.5), Some(41.80)]).unwrap().to_string(),
            r#"{"overrides":{"position_m":[0,-0.5,41.8]}}"#
        );
        assert_eq!(position_changes([Some(1.0), None, Some(2.0)]), None);
        assert_eq!(orientation_changes([None, Some(0.0), Some(0.0)]), None);
    }

    #[test]
    fn an_unknown_orientation_is_not_shown_as_zero() {
        assert_eq!(orientation_text(None), "—");
        assert_eq!(orientation_text(Some(Orientation::default())), "0.0, 0.0, 0.0");
        assert_eq!(reported_position_text(&NodeDetail::default()), "—");
    }

    #[test]
    fn the_automatic_filter_clears_the_override() {
        assert_eq!(processing_changes("mobile", AUTOMATIC_FILTER)["clear_overrides"], json!(["position_filter"]));
        assert_eq!(processing_changes("mobile", "raw")["overrides"]["position_filter"], "raw");
    }
}
