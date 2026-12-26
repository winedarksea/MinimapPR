//! Camera / PTZ of a node — arm/disarm, live view, mounting height and calibration.

use super::camera_calibration::CameraCalibration;
use super::camera_height::CameraHeightField;
use super::node_detail_store::{BlockSave, NodeDetailStore};
use crate::api::{arm_ptz_node, disarm_ptz_node, readable_refusal};
use crate::panels::ptz_view::PtzLiveView;
use leptos::prelude::*;

#[component]
pub fn PtzSection(node_id: String, store: NodeDetailStore) -> impl IntoView {
    let status = store.part(|node| node.ptz_status.clone().unwrap_or_default());
    let is_armed = Memo::new(move |_| status.with(|status| status.armed));
    let state_text = move || {
        status.with(|status| match &status.failure_reason {
            Some(reason) => format!("{} ({reason})", status.state),
            None => status.state.clone(),
        })
    };
    let arming = BlockSave::new();
    let id = StoredValue::new(node_id.clone());
    let toggle_arm = move |_| {
        let node_id = id.get_value();
        let was_armed = is_armed.get_untracked();
        let change = async move {
            let outcome = if was_armed { disarm_ptz_node(&node_id).await } else { arm_ptz_node(&node_id).await };
            outcome.map_err(|reason| readable_refusal(&reason))?;
            store.show_saved(node_id).await
        };
        arming.run(change, || {});
    };

    view! {
        <section class="node-section-card node-section-wide">
            <h3 class="node-section-title">"Camera / PTZ"</h3>
            <div class="node-ptz-bar">
                <span class=move || if is_armed.get() { "tone-badge ok" } else { "tone-badge neutral" }>
                    {move || if is_armed.get() { "Armed" } else { "Disarmed" }}
                </span>
                <span class="muted">{state_text}</span>
                <button class="btn-sm btn-primary" disabled=move || arming.is_saving.get() on:click=toggle_arm>
                    {move || if is_armed.get() { "Disarm" } else { "Arm" }}
                </button>
                {move || arming.error.get().map(|problem| view! { <span class="daily-error" role="alert">{problem}</span> })}
            </div>
            <div class="node-ptz-view">
                <PtzLiveView node_id=node_id.clone() track_id=None />
            </div>
            <CameraHeightField node_id=node_id.clone() store=store />
            // A saved position, orientation or height can outdate the calibration.
            <CameraCalibration node_id=node_id refetch_on=Signal::derive(move || store.track()) />
        </section>
    }
}
