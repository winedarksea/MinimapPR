//! Node detail view — capability-driven sections for a single node. Fetches the
//! enriched detail (`GET /api/v1/nodes/{id}`) directly so deep links resolve even
//! before the live poll populates the shared `nodes` signal.

use super::audio_pipeline::AudioPipelineSection;
use super::camera_calibration::CalibrationDrafts;
use super::capability_tone;
use super::location_section::LocationSection;
use super::node_detail_store::NodeDetailStore;
use super::ptz_section::PtzSection;
use super::safety_section::SafetySection;
use crate::node_health::{is_camera_only, NodeHealth};
use crate::url_encoding::decode_path_part;
use leptos::prelude::*;
use leptos::task::spawn_local;
use leptos_router::hooks::use_location;

const NODE_PAGE_PATH: &str = "/settings/nodes/";

fn node_id_in_path(path: &str) -> Option<String> {
    // A "/" in an id is written "%2F".
    decode_path_part(path.strip_prefix(NODE_PAGE_PATH)?.trim_end_matches('/'))
}

#[component]
pub fn NodeDetailView() -> impl IntoView {
    let path = use_location().pathname;
    // Empty when the address names no node.
    let node_id = Memo::new(move |_| path.with(|path| node_id_in_path(path)).unwrap_or_default());
    provide_context(CalibrationDrafts::new());
    let store = NodeDetailStore::new(node_id);
    let loaded_id = store.loaded_id();

    Effect::new(move |_| {
        let id = node_id.get();
        store.clear();
        if id.is_empty() {
            return;
        }
        spawn_local(async move {
            // Shown on the page by the store.
            let _ = store.reload(id).await;
        });
    });

    view! {
        <div class="nodes-page node-detail">
            <a class="node-detail-back" href="/settings/nodes">"← All nodes"</a>
            {move || store.load_error().map(|problem| view! { <p class="daily-error" role="alert">{problem}</p> })}
            {move || match loaded_id.get() {
                Some(id) => view! { <DetailBody node_id=id store=store /> }.into_any(),
                None if node_id.with(String::is_empty) => view! {
                    <p class="daily-error" role="alert">"This address names no node."</p>
                }.into_any(),
                None => store.load_error().is_none().then(|| view! {
                    <div class="node-empty"><p class="muted">"Loading…"</p></div>
                }).into_any(),
            }}
        </div>
    }
}

#[component]
fn DetailBody(node_id: String, store: NodeDetailStore) -> impl IntoView {
    let health = store.part(|node| {
        NodeHealth::with_camera(
            node.health.as_deref().unwrap_or_default(),
            is_camera_only(&node.capabilities),
            node.ptz_status.as_ref().map(|camera| camera.state.as_str()),
        )
    });
    let node_type = store.part(|node| node.node_type.clone().unwrap_or_else(|| "unknown".to_string()));
    let capabilities = store.part(|node| node.capabilities.clone());
    let firmware = store.part(|node| node.firmware_version.clone());
    let bit_codes = store.part(|node| node.bit_failure_codes.clone().unwrap_or_default().join(", "));
    let permissions = store.part(|node| node.permissions.clone());
    let is_audio = store.part(|node| node.has_capability("audio") || node.capabilities.is_empty());
    let is_ptz = store.part(|node| node.has_capability("ptz_camera"));
    let id = StoredValue::new(node_id.clone());

    view! {
        <header class="node-detail-header">
            <h2>{node_id.clone()}</h2>
            <span class=move || health.get().chip_class()>{move || health.get().text()}</span>
            <span class="node-type-tag">{move || node_type.get()}</span>
        </header>

        <div class="node-detail-grid">
            <section class="node-section-card">
                <h3 class="node-section-title">"Info"</h3>
                <div class="node-cap-chips">
                    {move || capabilities.get().into_iter().map(|capability| {
                        let tone = capability_tone(&capability);
                        view! { <span class=format!("cap-chip {tone}")>{capability}</span> }
                    }).collect_view()}
                </div>
                <dl class="node-kv">
                    {move || firmware.get().map(|version| view! { <div><dt>"Firmware"</dt><dd>{version}</dd></div> })}
                    {move || Some(bit_codes.get()).filter(|codes| !codes.is_empty()).map(|codes| view! {
                        <div><dt>"Failed self-tests"</dt><dd class="node-bit-fail">{codes}</dd></div>
                    })}
                </dl>
            </section>

            <LocationSection node_id=node_id store=store />

            {move || is_audio.get().then(|| view! {
                <section class="node-section-card node-section-wide">
                    <h3 class="node-section-title">"Audio Pipeline"</h3>
                    <AudioPipelineSection node_id=id.get_value() />
                </section>
            })}

            {move || is_ptz.get().then(|| view! {
                <PtzSection node_id=id.get_value() store=store />
                <SafetySection node_id=id.get_value() />
            })}

            // Permissions (placeholder)
            <section class="node-section-card">
                <h3 class="node-section-title">"Permissions"</h3>
                {move || permission_rows(&permissions.get())}
            </section>
        </div>
    }
}

fn permission_rows(permissions: &serde_json::Value) -> impl IntoView {
    match permissions.as_object() {
        Some(map) if !map.is_empty() => view! {
            <dl class="node-kv">
                {map.iter().map(|(key, value)| {
                    let key = key.clone();
                    let value = value.to_string();
                    view! { <div><dt>{key}</dt><dd>{value}</dd></div> }
                }).collect_view()}
            </dl>
        }
        .into_any(),
        _ => view! { <p class="muted">"No permissions configured for this node."</p> }.into_any(),
    }
}
