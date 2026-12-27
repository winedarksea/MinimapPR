//! Without Field Mode birds (no "Heard nearby" tray): a chip beside each node that
//! recently heard something it could not place. Never an area around the node, which
//! would read as an estimated position with its uncertainty.

use crate::event_text::location_evidence_text;
use crate::map::bindings::{remove_node_heard_only_chip, set_node_heard_only_chip};
use crate::state::{AppState, LocationEvidence};
use leptos::prelude::*;
use std::collections::HashSet;

pub fn mount(state: &AppState) {
    let (nodes, summaries) = (state.nodes, state.omni_detection_summaries);
    let (map_layers, bird_entities_enabled) = (state.map_layers, state.bird_entities_enabled);

    Effect::new(move |previous_node_ids: Option<HashSet<String>>| {
        let is_shown = map_layers.with(|layers| layers.omni) && !bird_entities_enabled.get();
        let mut node_ids = HashSet::new();
        if is_shown {
            nodes.with(|nodes| summaries.with(|summaries| {
                for summary in summaries.iter().filter(|summary| summary.active_count > 0) {
                    let node = nodes.iter().find(|node| node.node_id == summary.node_id);
                    let Some(geo) = node.and_then(|node| node.position_geo.as_ref()) else {
                        continue;
                    };
                    let evidence_text = location_evidence_text(LocationEvidence::HeardOnly);
                    let call_count = summary.active_count as u32;
                    set_node_heard_only_chip(&summary.node_id, geo.lat, geo.lon, evidence_text, call_count);
                    node_ids.insert(summary.node_id.clone());
                }
            }));
        }
        for node_id in previous_node_ids.iter().flatten().filter(|id| !node_ids.contains(*id)) {
            remove_node_heard_only_chip(node_id);
        }
        node_ids
    });
}
