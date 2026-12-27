//! Unified Nodes settings surface: a node table + Add Node wizard (`NodesView`)
//! and a capability-driven per-node detail page (`NodeDetailView`).

mod audio_override_form;
mod audio_pipeline;
pub(crate) mod camera_calibration;
mod camera_height;
mod detail;
mod location_section;
mod node_detail_store;
mod placement;
mod ptz_section;
mod safety_section;
mod wizard;

pub use detail::NodeDetailView;

use crate::node_health::NodeHealth;
use crate::components::encoded_link::EncodedLink;
use crate::panels::node_delete::NodeDeleteControl;
use crate::state::{AppState, NodeStatus, PolledFeed};
use crate::workspace::dock_section::{section_status_memo, FeedNotice};
use crate::workspace::section_status::SectionStatus;
use crate::url_encoding::encode_uri_component_pure;
use leptos::prelude::*;
use wizard::AddNodeWizard;

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Map a capability value to a `cap-chip` tone modifier (see page-nodes.css).
pub(crate) fn capability_tone(capability: &str) -> &'static str {
    match capability {
        "audio" | "array_localization" => "cap-audio",
        "ptz_camera" => "cap-camera",
        "radar_24g" | "sdr" => "cap-rf",
        "seismic" => "cap-seismic",
        "speech" => "cap-speech",
        "relay" => "cap-relay",
        "gps" | "gps_optional" => "cap-gps",
        "temperature" | "humidity" | "environment" => "cap-env",
        _ => "cap-other",
    }
}

fn capability_list(node: &NodeStatus) -> Vec<String> {
    node.capabilities.clone().unwrap_or_default()
}

fn is_pinned(node: &NodeStatus) -> bool {
    node.overrides
        .as_object()
        .map(|overrides| {
            overrides.contains_key("position_m")
                || overrides.contains_key("position_geo")
                || overrides.contains_key("orientation")
                || overrides.contains_key("capabilities")
                || overrides.contains_key("mobility")
        })
        .unwrap_or(false)
}

/// PATCH a node's operator-owned fields / overrides. Shared by the detail sections.
pub(crate) async fn patch_node(node_id: &str, body: serde_json::Value) -> Result<(), String> {
    let encoded = js_sys::encode_uri_component(node_id)
        .as_string()
        .unwrap_or_default();
    let resp = gloo_net::http::Request::patch(&format!("/api/v1/nodes/{encoded}"))
        .header("Content-Type", "application/json")
        .body(serde_json::to_string(&body).unwrap_or_default())
        .map_err(|error| error.to_string())?
        .send()
        .await
        .map_err(|error| error.to_string())?;
    if resp.ok() {
        Ok(())
    } else {
        Err(resp.text().await.unwrap_or_default())
    }
}

// ---------------------------------------------------------------------------
// NodesView
// ---------------------------------------------------------------------------

#[component]
pub fn NodesView() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let nodes = state.nodes;
    let show_wizard = RwSignal::new(false);
    let node_count = Signal::derive(move || nodes.with(Vec::len));
    let status = section_status_memo(Some(PolledFeed::Nodes), node_count);
    let count_text = move || match status.get() {
        SectionStatus::Loading => "Loading…".to_string(),
        SectionStatus::Failed { .. } => "Not loaded".to_string(),
        _ => format!("{} registered", node_count.get()),
    };

    view! {
        <div class="nodes-page">
            <div class="nodes-toolbar">
                <div>
                    <h2>"Nodes"</h2>
                    <span class="muted">{count_text}</span>
                </div>
                <button class="btn-primary" on:click=move |_| show_wizard.update(|value| *value = !*value)>
                    {move || if show_wizard.get() { "Close" } else { "+ Add Node" }}
                </button>
            </div>

            {move || show_wizard.get().then(|| view! {
                <AddNodeWizard nodes=nodes on_close=Callback::new(move |_| show_wizard.set(false)) />
            })}

            <FeedNotice feed=PolledFeed::Nodes status />

            <Show when=move || !nodes.with(Vec::is_empty) fallback=move || view! {
                <Show when=move || { status.get() == SectionStatus::Empty }>
                    <div class="node-empty">
                        <span class="material-symbols-rounded" aria-hidden="true">"sensors"</span>
                        <p>"No nodes yet."</p>
                        <p class="muted">"Add a camera, or point a sensor's firmware at this server's ingest endpoint."</p>
                    </div>
                </Show>
            }>
                <div class="node-table-wrap">
                    <table class="node-table">
                        <thead>
                            <tr>
                                <th>"ID"</th>
                                <th>"Type"</th>
                                <th>"Capabilities"</th>
                                <th>"Health"</th>
                                <th></th>
                                <th></th>
                            </tr>
                        </thead>
                        <tbody>
                            // Keyed, so that a poll does not take the focus or an open confirmation.
                            <For
                                each=move || nodes.with(|all| all.iter().map(|node| node.node_id.clone()).collect::<Vec<_>>())
                                key=|node_id| node_id.clone()
                                let:node_id
                            >
                                <NodeRow node_id=node_id nodes=nodes />
                            </For>
                        </tbody>
                    </table>
                </div>
            </Show>
        </div>
    }
}

#[component]
fn NodeRow(node_id: String, nodes: RwSignal<Vec<NodeStatus>>) -> impl IntoView {
    let detail_href = format!("/settings/nodes/{}", encode_uri_component_pure(&node_id));
    let (id_of_node, link_text) = (node_id.clone(), node_id.clone());
    let node = Memo::new(move |_| nodes.with(|all| all.iter().find(|node| node.node_id == id_of_node).cloned()));
    let node_type = move || {
        node.with(|node| node.as_ref().and_then(|node| node.node_type.clone()))
            .unwrap_or_else(|| "unknown".to_string())
    };
    let health = move || node.with(|node| node.as_ref().map_or(NodeHealth::Unknown, NodeHealth::of));
    let is_in_contact = Memo::new(move |_| matches!(health(), NodeHealth::Online | NodeHealth::Degraded));
    let pinned = move || node.with(|node| node.as_ref().is_some_and(is_pinned));
    let capabilities = move || node.with(|node| node.as_ref().map(capability_list)).unwrap_or_default();

    view! {
        <tr>
            <td>
                <EncodedLink class="node-id-link" href=detail_href.clone()>{link_text}</EncodedLink>
                {move || pinned().then(|| view! { <span class="pin-indicator is-pinned" title="Has operator overrides">"📌"</span> })}
            </td>
            <td><span class="node-type-tag">{node_type}</span></td>
            <td>
                <div class="node-cap-chips">
                    {move || capabilities().into_iter().map(|capability| {
                        let tone = capability_tone(&capability);
                        view! { <span class=format!("cap-chip {tone}")>{capability}</span> }
                    }).collect_view()}
                </div>
            </td>
            <td><span class=move || health().chip_class()>{move || health().text()}</span></td>
            <td>
                <EncodedLink class="btn-sm" href=detail_href>"Configure"</EncodedLink>
            </td>
            <td>
                // The server refuses it for a node that is in contact.
                {move || (!is_in_contact.get()).then(|| view! {
                    <NodeDeleteControl node_id=node_id.clone() button_text="Delete" />
                })}
            </td>
        </tr>
    }
}
