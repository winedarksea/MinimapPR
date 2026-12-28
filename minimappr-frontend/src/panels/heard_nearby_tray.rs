//! Field Mode "Heard nearby" tray: the birds the map cannot place, listed (never
//! pinned on the map). When a later bout gives a bearing or fix, the entity leaves
//! the tray and appears on the map as the same entity, still selected.

use crate::components::location_cue::LocationCue;
use crate::event_text::{age_text, location_evidence_text, percent_text};
use crate::layers::birds_on_map::{bird_can_be_drawn, birds_on_map};
use crate::map::bindings::pan_to;
use crate::panels::live_clock::ticking_now_ms;
use crate::panels::live_row::{end_cop_hover_with_the_row, row_record_memo};
use crate::panels::row_focus::keep_focus_while_rows_move;
use crate::state::entities::BirdEntity;
use crate::state::feed_health::FeedAvailability;
use crate::state::{AppState, CopItemKind, PolledFeed};
use crate::workspace::dock_section::{section_status_memo, FeedNotice, UnreadableRecordsNotice};
use crate::workspace::section_status::SectionStatus;
use crate::ui::{cop_sidebar_element_id, is_cop_item_selected};
use leptos::prelude::*;

/// "3 on map", and how many a hidden layer keeps off it.
fn on_map_text(drawn_count: usize, drawable_count: usize) -> String {
    match drawable_count.saturating_sub(drawn_count) {
        0 => format!("{drawn_count} on map"),
        hidden_count => format!("{hidden_count} hidden: source layer is off"),
    }
}

#[component]
fn TrayRow(bird: BirdEntity, now_ms: ReadSignal<f64>) -> impl IntoView {
    const KIND: CopItemKind = CopItemKind::Bird;
    let state = use_context::<AppState>().expect("AppState");
    let (birds, nodes, selected_cop_item) = (state.bird_entities, state.nodes, state.selected_cop_item);
    let id = bird.id.clone();
    end_cop_hover_with_the_row(&state, KIND, &id);
    let element_id = cop_sidebar_element_id(KIND, &id);
    let bird = {
        let id = id.clone();
        row_record_memo(bird, move || birds.with(|birds| birds.iter().find(|bird| bird.id == id).cloned()))
    };
    let is_selected = {
        let id = id.clone();
        Memo::new(move |_| selected_cop_item.with(|selection| is_cop_item_selected(selection, KIND, &id)))
    };
    // These own what they use: a bird that gets a place takes its row away, and the
    // focused row then sends its blur event after the row's own signals are gone.
    let begin_hover = {
        let (state, id) = (state.clone(), id.clone());
        move || state.begin_cop_hover(KIND, id.clone())
    };
    let end_hover = {
        let (state, id) = (state.clone(), id.clone());
        move || state.end_cop_hover(KIND, id.clone())
    };
    let begin_focus = {
        let (state, id) = (state.clone(), id.clone());
        move || state.begin_cop_focus(KIND, id.clone())
    };
    let end_focus = {
        let (state, id) = (state.clone(), id.clone());
        move || state.end_cop_focus(KIND, id.clone())
    };
    let entity_id = id.clone();
    let toggle_selection = move |_| {
        if is_selected.get_untracked() {
            state.clear_cop_selection();
            return;
        }
        state.select_cop_item(KIND, id.clone());
        // The map rings the node that heard it.
        let node_id = bird.with_untracked(|bird| bird.reporting_node_id.clone());
        let heard_at = nodes.with_untracked(|nodes| {
            nodes.iter().find(|node| Some(&node.node_id) == node_id.as_ref())?.position_geo.clone()
        });
        if let Some(geo) = heard_at {
            pan_to(geo.lat, geo.lon);
        }
    };
    let place_text = move || {
        bird.with(|bird| {
            let evidence_text = location_evidence_text(bird.location_evidence());
            match bird.reporting_node_id.as_deref() {
                Some(node_id) => format!("{evidence_text} · {node_id}"),
                None => evidence_text.to_string(),
            }
        })
    };
    let heard_text = move || {
        bird.with(|bird| {
            let heard_count = bird.detection_count + bird.absorbed_detection_count;
            let last_heard = age_text(Some(bird.last_heard_ns), now_ms.get());
            let first_heard = age_text(Some(bird.first_heard_ns), now_ms.get());
            format!("{heard_count}× · last {last_heard} · first {first_heard}")
        })
    };

    view! {
        <li>
            <button
                type="button"
                id=element_id
                class="heard-nearby-row"
                class:cop-row-selected=move || is_selected.get()
                data-entity-id=entity_id
                aria-pressed=move || is_selected.get().to_string()
                on:click=toggle_selection
                on:mouseenter=move |_| begin_hover()
                on:mouseleave=move |_| end_hover()
                on:focus=move |_| begin_focus()
                on:blur=move |_| end_focus()
            >
                {move || view! { <LocationCue evidence=bird.with(BirdEntity::location_evidence) /> }}
                <span class="heard-nearby-text">
                    <span class="heard-nearby-species">
                        <span>{move || bird.with(|bird| bird.species_top_label.clone())}</span>
                        <span class="heard-nearby-probability">
                            {move || bird.with(|bird| percent_text(bird.species_top_probability))}
                        </span>
                    </span>
                    <span class="heard-nearby-meta">{place_text}</span>
                    <span class="heard-nearby-meta">{heard_text}</span>
                </span>
            </button>
        </li>
    }
}

#[component]
pub fn HeardNearbyTray() -> impl IntoView {
    let state = use_context::<AppState>().expect("AppState");
    let (birds, enabled) = (state.bird_entities, state.bird_entities_enabled);
    let open = RwSignal::new(true);
    let now_ms = ticking_now_ms();
    let drawn = birds_on_map(&state);
    let availability = state.feed_health.availability(PolledFeed::BirdEntities);
    let unplaced_birds = Memo::new(move |_| {
        birds.with(|birds| birds.iter().filter(|bird| !bird_can_be_drawn(bird)).cloned().collect::<Vec<_>>())
    });
    let unplaced_count = Signal::derive(move || unplaced_birds.with(Vec::len));
    let status = section_status_memo(Some(PolledFeed::BirdEntities), unplaced_count);
    let is_known_empty = move || status.with(|status| *status == SectionStatus::Empty);
    let badge = move || {
        let count = unplaced_count.get();
        match status.with(|status| status.heading_text(count)) {
            Some(text) if !is_known_empty() => text.to_string(),
            _ => count.to_string(),
        }
    };
    // The answer says whether Field Mode is on. Without any answer that is not known, and
    // an absent tray would read as "none".
    let is_shown = Memo::new(move |_| {
        enabled.get() || matches!(availability.get(), FeedAvailability::Failed { .. })
    });
    let on_map = move || {
        let drawable_count = birds.with(|birds| birds.iter().filter(|bird| bird_can_be_drawn(bird)).count());
        let is_known = drawable_count > 0 || !matches!(availability.get(), FeedAvailability::Failed { .. } | FeedAvailability::Loading);
        is_known.then(|| on_map_text(drawn.with(|drawn| drawn.count()), drawable_count))
    };

    view! {
        <Show when=move || is_shown.get()>
            <aside class="heard-nearby-tray" aria-label="Heard nearby">
                <button
                    type="button"
                    class="heard-nearby-header"
                    aria-expanded=move || open.get().to_string()
                    on:click=move |_| open.update(|value| *value = !*value)
                >
                    <span class="material-symbols-rounded" aria-hidden="true">"hearing"</span>
                    <span class="heard-nearby-title">"Heard nearby"</span>
                    <span class="heard-nearby-badge">{badge}</span>
                    <span class="heard-nearby-spatial">{on_map}</span>
                    <span class="material-symbols-rounded" aria-hidden="true">
                        {move || if open.get() { "expand_less" } else { "expand_more" }}
                    </span>
                </button>
                // Also while the list is closed: the count above it is then old.
                <FeedNotice feed=PolledFeed::BirdEntities status />
                <UnreadableRecordsNotice feed=PolledFeed::BirdEntities />
                <Show when=move || open.get()>
                    {move || is_known_empty().then(|| view! {
                        <p class="heard-nearby-empty">"Nothing is waiting for a place on the map."</p>
                    })}
                    <Show when=move || { unplaced_count.get() > 0 }>
                        <ul class="heard-nearby-list">
                            <For
                                each=move || {
                                    keep_focus_while_rows_move();
                                    unplaced_birds.get()
                                }
                                key=|bird| bird.id.clone()
                                children=move |bird| view! { <TrayRow bird now_ms /> }
                            />
                        </ul>
                    </Show>
                </Show>
            </aside>
        </Show>
    }
}

#[cfg(test)]
mod tests {
    use super::on_map_text;

    #[test]
    fn a_hidden_bird_layer_is_not_reported_as_on_the_map() {
        assert_eq!(on_map_text(2, 2), "2 on map");
        assert_eq!(on_map_text(0, 2), "2 hidden: source layer is off");
    }
}
