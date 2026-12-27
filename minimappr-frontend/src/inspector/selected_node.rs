//! A selected node.

use super::parts::{or_not_recorded, words_of, ActionRow, NameAndFacts, TechnicalDetails};
use crate::components::encoded_link::EncodedLink;
use crate::event_text::age_text;
use crate::node_health::NodeHealth;
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::CenterOnMapButton;
use crate::panels::node_status::{
    audio_status_label, local_position_text, node_position_text, time_quality_label_and_color,
};
use crate::state::NodeStatus;
use crate::url_encoding::encode_uri_component_pure;
use leptos::prelude::*;

fn technical_rows(node: &NodeStatus) -> Vec<(&'static str, String)> {
    let audio = node.audio_debug.as_ref();
    let mut rows = vec![
        ("Type", or_not_recorded(node.node_type.clone())),
        ("Mobility", or_not_recorded(node.mobility.clone())),
        ("Capabilities", or_not_recorded(node.capabilities.as_ref().map(|names| names.join(", ")))),
        ("Local position", or_not_recorded(local_position_text(node.position_m.as_ref()))),
        ("Audio RMS", or_not_recorded(audio.and_then(|audio| audio.rms).map(|rms| format!("{rms:.5}")))),
        ("Firmware", or_not_recorded(node.firmware_version.clone())),
    ];
    if let Some(camera) = node.ptz_status.as_ref().filter(|_| node.has_capability("ptz_camera")) {
        rows.push(("Camera", words_of(&camera.state)));
        rows.push(("Camera armed", if camera.armed { "Yes" } else { "No" }.to_string()));
    }
    rows
}

#[component]
pub fn SelectedNode(node: Memo<NodeStatus>) -> impl IntoView {
    let now_ms = ticking_now_ms();
    let node_id = node.with_untracked(|node| node.node_id.clone());
    let settings_href = format!("/settings/nodes/{}", encode_uri_component_pure(&node_id));
    let health = move || node.with(NodeHealth::of);
    let map_anchor =
        Memo::new(move |_| node.with(|node| node.position_geo.as_ref().map(|geo| (geo.lat, geo.lon))));
    let clock = move || {
        let label = node.with(|node| node.latest_time_quality.as_deref().map(|quality| time_quality_label_and_color(quality).0));
        format!("Clock: {}", label.unwrap_or("not reported"))
    };

    view! {
        <NameAndFacts name=node_id>
            <span>{move || format!("Last contact {}", age_text(node.with(NodeStatus::last_contact_ns), now_ms.get()))}</span>
            <span class=move || health().chip_class()>{move || health().text()}</span>
            <span>{move || node.with(audio_status_label).unwrap_or("Audio not reported")}</span>
            <span>{clock}</span>
        </NameAndFacts>
        <p class="selected-item-message">
            {move || match node.with(|node| node.position_geo.as_ref().and_then(node_position_text)) {
                Some(position) => format!("Node position {position}"),
                None => "Node position not recorded".to_string(),
            }}
        </p>
        <ActionRow>
            <EncodedLink class="btn-sm" href=settings_href>"Configure"</EncodedLink>
            <CenterOnMapButton map_anchor title="Center the map on this node" />
        </ActionRow>
        <TechnicalDetails rows=Signal::derive(move || node.with(technical_rows)) />
    }
}
