//! The nodes by health, and the short summary that names those with a problem.

use crate::event_text::age_text;
use crate::map::bindings::pan_to;
use crate::node_health::NodeHealth;
use crate::panels::live_clock::ticking_now_ms;
use crate::state::{AppState, CopItemKind, NodeStatus};
use crate::ui::cop_sidebar_element_id;
use crate::workspace::dock_section::{HeadingTone, SectionHeading};
use leptos::prelude::*;

/// Only the kinds of health that occur, worst first.
pub fn nodes_by_health(nodes: &[NodeStatus]) -> Vec<(NodeHealth, Vec<&NodeStatus>)> {
    NodeHealth::BY_URGENCY
        .into_iter()
        .map(|health| (health, nodes.iter().filter(|node| NodeHealth::of(node) == health).collect::<Vec<_>>()))
        .filter(|(_, nodes)| !nodes.is_empty())
        .collect()
}

/// "1 offline", or "3 online" when nothing is wrong.
pub fn node_health_heading(nodes: &[NodeStatus]) -> SectionHeading {
    let groups = nodes_by_health(nodes);
    let has_offline = groups.iter().any(|(health, _)| *health == NodeHealth::Offline);
    let problems: Vec<String> = groups
        .iter()
        .filter(|(health, _)| *health != NodeHealth::Online)
        .map(|(health, nodes)| format!("{} {}", nodes.len(), health.text()))
        .collect();
    let online = nodes.iter().filter(|node| NodeHealth::of(node) == NodeHealth::Online).count();
    let text = match problems.len() {
        0 => format!("{online} online"),
        1 | 2 => problems.join(" · "),
        // More kinds do not fit beside the title; the list below names each.
        _ => format!("{} of {} not online", nodes.len() - online, nodes.len()),
    };
    let tone = match (problems.is_empty(), has_offline) {
        (true, _) => HeadingTone::Neutral,
        (false, true) => HeadingTone::Danger,
        (false, false) => HeadingTone::Warning,
    };
    SectionHeading { text, tone, starts_closed: false }
}

#[derive(Clone, Debug, PartialEq)]
struct NodeName {
    node_id: String,
    last_seen_ns: Option<i64>,
    map_anchor: Option<(f64, f64)>,
}

/// One line per node with a problem, one line for all that are online.
#[component]
pub fn NodeHealthSummary() -> impl IntoView {
    let nodes = use_context::<AppState>().expect("AppState").nodes;
    let now_ms = ticking_now_ms();
    // Without the online nodes' last contact, which changes on every poll and is not
    // shown: the buttons then stay, and with them the focus.
    let groups = Memo::new(move |_| {
        nodes.with(|nodes| {
            nodes_by_health(nodes)
                .into_iter()
                .map(|(health, nodes)| {
                    let names = nodes.into_iter().map(|node| NodeName {
                        node_id: node.node_id.clone(),
                        last_seen_ns: node.last_contact_ns().filter(|_| health != NodeHealth::Online),
                        map_anchor: node.position_geo.as_ref().map(|geo| (geo.lat, geo.lon)),
                    });
                    (health, names.collect::<Vec<_>>())
                })
                .collect::<Vec<_>>()
        })
    });

    move || {
        groups
            .get()
            .into_iter()
            .map(|(health, names)| {
                let is_online = health == NodeHealth::Online;
                view! {
                    <div class="node-health-group">
                        <span class=health.chip_class()>{health.text()}</span>
                        <ul class="node-health-names" class:node-health-names-inline=is_online>
                            {names.into_iter().map(|name| view! {
                                <li>
                                    <SelectNodeButton node_id=name.node_id map_anchor=name.map_anchor />
                                    {(!is_online).then(|| view! {
                                        <span class="node-health-last-seen">
                                            {move || format!("last contact {}", age_text(name.last_seen_ns, now_ms.get()))}
                                        </span>
                                    })}
                                </li>
                            }).collect_view()}
                        </ul>
                    </div>
                }
            })
            .collect_view()
    }
}

#[component]
fn SelectNodeButton(node_id: String, map_anchor: Option<(f64, f64)>) -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let selected_id = node_id.clone();
    let element_id = cop_sidebar_element_id(CopItemKind::Node, &node_id);
    let select = move |_| {
        state.select_cop_item(CopItemKind::Node, selected_id.clone());
        if let Some((lat, lon)) = map_anchor {
            pan_to(lat, lon);
        }
    };
    view! {
        <button type="button" id=element_id class="node-health-name" title="Show this node" on:click=select>
            {node_id}
        </button>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nodes(healths: &[&str]) -> Vec<NodeStatus> {
        healths
            .iter()
            .enumerate()
            .map(|(index, health)| {
                serde_json::from_value(serde_json::json!({"id": format!("node-{index}"), "health_status": health})).unwrap()
            })
            .collect()
    }

    #[test]
    fn problems_come_first_and_an_unknown_health_is_not_online() {
        let nodes = nodes(&["online", "asleep", "offline", "online"]);
        let counts: Vec<_> = nodes_by_health(&nodes).into_iter().map(|(health, nodes)| (health, nodes.len())).collect();
        assert_eq!(counts, [(NodeHealth::Offline, 1), (NodeHealth::Unknown, 1), (NodeHealth::Online, 2)]);
    }

    #[test]
    fn the_heading_counts_the_problems_else_the_online_nodes() {
        let heading = |healths: &[&str]| node_health_heading(&nodes(healths));
        assert_eq!(heading(&["online", "offline", "degraded"]).text, "1 offline · 1 degraded");
        assert_eq!(heading(&["online", "offline", "degraded", "bit_fail"]).text, "3 of 4 not online");
        assert_eq!(heading(&["online", "offline"]).tone, HeadingTone::Danger);
        assert_eq!(heading(&["online", "degraded"]).tone, HeadingTone::Warning);
        assert_eq!((heading(&["online"; 2]).text.as_str(), heading(&["online"]).tone), ("2 online", HeadingTone::Neutral));
    }
}
