//! The node cards of the live map page. Cards stay in place while polls renew their
//! node, so that open details and the keyboard focus survive.

mod facts;
pub mod health_summary;
mod timing_text;

pub use facts::{audio_status_label, local_position_text, node_position_text};
pub use timing_text::time_quality_label_and_color;

use super::node_delete::NodeDeleteControl;
use crate::audio::shared_player::{use_shared_player, SharedPlayer};
use crate::components::encoded_link::EncodedLink;
use crate::node_health::NodeHealth;
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::row_record_memo;
use crate::state::{AppState, NodeStatus};
use crate::url_encoding::encode_uri_component_pure;
use facts::{channel_count, node_card_facts, node_details_view};
use leptos::prelude::*;
use std::collections::HashSet;

const SPARKLINE_WIDTH: f64 = 180.0;
const SPARKLINE_HEIGHT: f64 = 24.0;
/// Keeps silence from being drawn as full scale.
const SPARKLINE_SMALLEST_FULL_SCALE_RMS: f64 = 1e-6;
const RECENT_AUDIO_SECONDS: u32 = 10;

fn sparkline_path(rms_history: &[f64]) -> Option<String> {
    let full_scale = rms_history.iter().copied().fold(SPARKLINE_SMALLEST_FULL_SCALE_RMS, f64::max);
    let steps = rms_history.len().saturating_sub(1).max(1) as f64;
    let points: Vec<String> = rms_history
        .iter()
        .enumerate()
        .map(|(index, rms)| {
            let x = index as f64 / steps * SPARKLINE_WIDTH;
            let y = SPARKLINE_HEIGHT - (rms / full_scale) * SPARKLINE_HEIGHT;
            format!("{x:.1},{y:.1}")
        })
        .collect();
    (!points.is_empty()).then(|| format!("M {}", points.join(" L ")))
}

fn play_node_audio(player: SharedPlayer, node_id: &str, channel: Option<u32>) {
    let heard = channel.map(|channel| format!("channel {}", channel + 1)).unwrap_or_else(|| "all channels".to_string());
    let name = format!("{node_id}, {heard}, last {RECENT_AUDIO_SECONDS} s");
    let node_id = encode_uri_component_pure(node_id);
    let channel = channel.map(|channel| format!("&channel={channel}")).unwrap_or_default();
    player.play(format!("/api/v1/nodes/{node_id}/audio/recent?seconds={RECENT_AUDIO_SECONDS}{channel}"), name);
}

/// Ids of the nodes whose details are open.
type NodesWithOpenDetails = RwSignal<HashSet<String>>;

/// `is_shown`: nobody sees closed cards, so they are not built.
#[component]
pub fn NodeStatusPanel(#[prop(into)] is_shown: Signal<bool>) -> impl IntoView {
    let nodes = use_context::<AppState>().expect("AppState").nodes;
    // Here, not in the cards: closing the section and opening it again keeps it.
    let open_details: NodesWithOpenDetails = RwSignal::new(HashSet::new());
    let has_nodes = Memo::new(move |_| nodes.with(|nodes| !nodes.is_empty()));

    view! {
        <Show when=move || is_shown.get()>
            <div class="tab-pane">
                <Show
                    when=move || has_nodes.get()
                    fallback=|| view! { <div class="empty-state">"No nodes reported yet"</div> }
                >
                    <For
                        each=move || nodes.get()
                        key=|node| node.node_id.clone()
                        children=move |node| view! { <NodeCard node open_details /> }
                    />
                </Show>
            </div>
        </Show>
    }
}

#[component]
fn NodeCard(node: NodeStatus, open_details: NodesWithOpenDetails) -> impl IntoView {
    let nodes = use_context::<AppState>().expect("AppState").nodes;
    let now_ms = ticking_now_ms();
    let node_id = node.node_id.clone();
    let record = {
        let node_id = node_id.clone();
        row_record_memo(node, move || {
            nodes.with(|nodes| nodes.iter().find(|node| node.node_id == node_id).cloned())
        })
    };
    let health = Memo::new(move |_| record.with(NodeHealth::of));
    let channels = Memo::new(move |_| record.with(channel_count));
    let sparkline = Memo::new(move |_| record.with(|node| sparkline_path(node.rms_history.as_deref().unwrap_or_default())));
    let capabilities = Memo::new(move |_| record.with(|node| node.capabilities.clone().unwrap_or_default()));

    let has_open_details = {
        let node_id = node_id.clone();
        Memo::new(move |_| open_details.with(|open| open.contains(&node_id)))
    };
    let toggle_details = {
        let node_id = node_id.clone();
        move |event: web_sys::MouseEvent| {
            // `open_details` opens and closes them, not the browser.
            event.prevent_default();
            open_details.update(|open| {
                if !open.remove(&node_id) {
                    open.insert(node_id.clone());
                }
            });
        }
    };
    let player = use_shared_player();
    let (mix_id, channel_id, delete_id) = (node_id.clone(), node_id.clone(), node_id.clone());

    view! {
        <div class="node-card">
            <div class="node-card-header">
                <span class="node-id">{node_id.clone()}</span>
                <span class=move || health.get().chip_class()>{move || health.get().text()}</span>
                {move || record.with(audio_status_label).map(|label| view! {
                    <span class="node-audio-status-label muted">{label}</span>
                })}
            </div>
            <div class="node-meta">
                {move || record
                    .with(|node| node_card_facts(node, now_ms.get()))
                    .into_iter()
                    .map(|fact| view! { <span>{fact}</span> })
                    .collect_view()}
            </div>
            <div class="node-meta">
                {move || capabilities.get().into_iter().map(|capability| view! {
                    <span class="tone-badge tone-blue">{capability}</span>
                }).collect_view()}
            </div>
            {move || sparkline.get().map(|path| view! {
                <div class="sparkline-wrap">
                    <svg viewBox=format!("0 0 {SPARKLINE_WIDTH} {SPARKLINE_HEIGHT}") preserveAspectRatio="none">
                        <path class="sparkline-line" d=path />
                    </svg>
                </div>
            })}
            <div class="node-actions">
                <button class="btn-sm" on:click=move |_| play_node_audio(player, &mix_id, None)>"▶ Mix"</button>
                <span class="node-action-hint">
                    {move || match channels.get() {
                        0 => "No channel telemetry".to_string(),
                        count => format!("{count} channels (expand for list)"),
                    }}
                </span>
                <EncodedLink class="btn-sm" href=format!("/settings/nodes/{}", encode_uri_component_pure(&node_id))>
                    "Configure"
                </EncodedLink>
            </div>
            <details class="node-details" open=move || has_open_details.get()>
                <summary on:click=toggle_details>"Show details"</summary>
                <div class="node-details-grid">
                    {move || record.with(node_details_view)}
                    <div class="node-detail-label">"Listen channels"</div>
                    <div class="node-channel-list">
                        {move || (0..channels.get()).map(|channel| {
                            let node_id = channel_id.clone();
                            view! {
                                <button class="btn-sm" on:click=move |_| play_node_audio(player, &node_id, Some(channel))>
                                    {format!("Ch {}", channel + 1)}
                                </button>
                            }
                        }).collect_view()}
                    </div>
                </div>
            </details>
            // Only for an offline node: an active one would come back with the next poll,
            // and the server refuses to delete it.
            {move || (health.get() == NodeHealth::Offline).then(|| view! {
                <NodeDeleteControl node_id=delete_id.clone() button_text="Delete stale node" />
            })}
        </div>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sparkline_needs_samples_and_draws_silence_at_the_bottom() {
        assert_eq!(sparkline_path(&[]), None);
        assert_eq!(sparkline_path(&[0.0, 0.0]).as_deref(), Some("M 0.0,24.0 L 180.0,24.0"));
        assert_eq!(sparkline_path(&[0.5, 1.0]).as_deref(), Some("M 0.0,12.0 L 180.0,0.0"));
    }
}
